#!/usr/bin/env bash
# Install everything hipep-server needs into one folder (HIPEP_HOME, default ~/hipep). Safe to re-run: each step is
# skipped when its result is already there.
#
#   scripts/setup.sh                     # everything, about 50 GB of downloads
#   HIPEP_HOME=/data/hipep scripts/setup.sh
#
# Settings (environment):
#   HIPEP_HOME       install folder                                   default ~/hipep
#   THEROCK_FAMILY   TheRock runtime build for your GPU               default gfx110X-all (RDNA3: 780M, 7900, ...)
#                    see https://stable.repo.amd.com/rocm/core/tarball/ for other families, e.g. gfx1151 (Strix Halo)
#   CTX              context window in tokens                         default 524288 (needs ~42 GiB of GPU memory)
#   PYTHON           Python 3.14 interpreter (hip-ep's wheels are cp314)  default python3.14
set -euo pipefail

HIPEP_HOME=${HIPEP_HOME:-$HOME/hipep}
THEROCK_FAMILY=${THEROCK_FAMILY:-gfx110X-all}
THEROCK_VERSION=10.1.0
HIPEP_VERSION=0.5.5
CTX=${CTX:-524288}
PYTHON=${PYTHON:-python3.14}
TARGET_REPO=amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32
MTP_REPO=amd/Qwen4-35B-A3B-MTP-Quark-hip-ep
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)

say() { printf '\n== %s\n' "$*"; }
need() { command -v "$1" >/dev/null || { echo "missing command: $1"; exit 1; }; }
need curl; need unzip; need tar; need "$PYTHON"
mkdir -p "$HIPEP_HOME"/{models,dl}
cd "$HIPEP_HOME"

say "1/6 hip-ep $HIPEP_VERSION (ONNX Runtime + GenAI with AMD's HIP execution provider)"
if [ ! -f hipep/lib/libhipgpu.so ]; then
  curl -fL --retry 5 -C - -o dl/hipep_${HIPEP_VERSION}_linux.zip \
    https://github.com/ROCm/hip-ep/releases/download/v${HIPEP_VERSION}/hipep_${HIPEP_VERSION}_linux.zip
  mkdir -p hipep && unzip -q -o dl/hipep_${HIPEP_VERSION}_linux.zip -d hipep && rm dl/hipep_${HIPEP_VERSION}_linux.zip
else echo "already there"; fi

say "2/6 TheRock ROCm runtime $THEROCK_VERSION ($THEROCK_FAMILY, about 2.7 GB download)"
if [ ! -d therock/lib ]; then
  T=therock-dist-linux-${THEROCK_FAMILY}-${THEROCK_VERSION}.tar.gz
  curl -fL --retry 5 -C - -o dl/$T https://stable.repo.amd.com/rocm/core/tarball/$T
  mkdir -p therock && tar xzf dl/$T -C therock --exclude='./include' --exclude='./share/doc' --exclude='*.a' \
    --exclude='./lib/llvm/include' && rm dl/$T
else echo "already there"; fi

say "3/6 Python venv"
if [ ! -x venv/bin/python ]; then
  "$PYTHON" -m venv venv
  venv/bin/pip install -q hipep/wheels/onnxruntime-*.whl hipep/wheels/onnxruntime_genai-*.whl \
    numpy jinja2 tokenizers onnx huggingface_hub
else echo "already there"; fi
venv/bin/python -c "import onnxruntime as o, onnxruntime_genai as g; print('onnxruntime', o.__version__, '| genai', g.__version__)"

export HF_HUB_DISABLE_TELEMETRY=1
say "4/6 model: $TARGET_REPO (about 42 GB)"
venv/bin/hf download "$TARGET_REPO" --local-dir models/qwen4

say "5/6 MTP drafter + spec target graph: $MTP_REPO (about 1.5 GB)"
venv/bin/hf download "$MTP_REPO" mtp_35b_v64k.onnx mtp_35b_v64k.onnx.data mtp_35b_v64k.onnx.json \
  mtp_35b_v64k.onnx.lm_head.data target/text_spec_eng_np.onnx LICENSE NOTICE.txt --local-dir models/mtp

say "6/6 serve folder: ${CTX}-token window, last-row prefill graph"
M=models/qwen4
cp -f models/mtp/target/text_spec_eng_np.onnx $M/       # its weights are the model's own text.onnx.data
[ -f $M/genai_config.orig.json ] || cp $M/genai_config.json $M/genai_config.orig.json
venv/bin/python - "$M" "$CTX" <<'EOF'
import json, os, sys
d, ctx = sys.argv[1], int(sys.argv[2])
c = json.load(open(os.path.join(d, "genai_config.orig.json")))
c["search"]["max_length"] = ctx
c["search"]["chunk_size"] = 16384          # fastest prefill chunk for the plain engine (32768 needs ~42 GiB+)
json.dump(c, open(os.path.join(d, "genai_config.json"), "w"), indent=4)
print("genai_config.json: max_length", ctx, "chunk_size 16384")
EOF
HIPEP_MODEL=$M venv/bin/python "$REPO_DIR/make_last_row_graph.py" "$M/text_spec_eng_np.onnx"

say "done. Start the server with:  HIPEP_HOME=$HIPEP_HOME $REPO_DIR/scripts/run.sh"
