"""Does the last-row graph change anything but the skipped lm_head rows?

One session of text_spec_eng_np_last.onnx; the same prompt is prefilled twice, once with logits_from=0 (all rows, the
original graph's behaviour) and once with logits_from=s-1. Compares hc_last features of every row, the last row's
next id, and then 64 greedy decode tokens (plain target-only decode, one row per call) from each state.
Also repeats the all-rows run to see whether the engine is deterministic at all within one process.

Usage (after `source scripts/env.sh`): python tools/check_last_row.py <text file of 4k+ tokens>
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "amd_spec"))
import spec_bench_35b as sb
from hipep_session import Gpu, setup_ep

M = os.environ["HIPEP_MODEL"]
ort, devs = setup_ep(os.environ["HIPEP_EP_LIB"], os.path.join(os.environ["THEROCK_DIST"], "bin"))  # run under scripts/env.sh
gpu = Gpu(ort)
tg = sb.Target(sb.make_session(ort, devs, os.path.join(M, "text_spec_eng_np_last.onnx")), gpu, 16384, M)
tg.need = "hc_last"
text = open(sys.argv[1]).read()   # any text file of 4k+ tokens
from tokenizers import Tokenizer
ids = Tokenizer.from_file(os.path.join(M, "tokenizer.json")).encode(text).ids[:4096]


def run(last_only):
    tg.reset()
    tg.last_only = last_only
    y, f = tg.run(ids, 0, ids)
    tg.adopt()
    tg.last_only = False
    feats = np.asarray(f.numpy() if hasattr(f, "numpy") else f, np.float32)
    seq, out = list(ids), []
    nxt = y[-1]
    for _ in range(64):
        out.append(nxt)
        seq.append(nxt)
        yy, _ = tg.run([nxt], len(seq) - 1, seq)
        tg.adopt()
        nxt = yy[-1]
    return y[-1], feats, out


a = run(False)
b = run(True)
c = run(False)
for name, (x, y) in (("all-rows vs last-row", (a, b)), ("all-rows vs all-rows (repeat)", (a, c))):
    d = np.abs(x[1] - y[1])
    same = next((i for i, (p, q) in enumerate(zip(x[2], y[2])) if p != q), None)
    print(f"{name}: last-row next id {x[0]} vs {y[0]} | hc_last max|diff| {d.max():.4g} mean {d.mean():.3g} "
          f"| 64-token decode {'identical' if same is None else f'diverges at token {same}'}", flush=True)
print("CHECK_DONE", flush=True)
