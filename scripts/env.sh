# Source this to get the environment the server and tools need:   source scripts/env.sh
# Uses HIPEP_HOME (default ~/hipep), the folder scripts/setup.sh installed into.
HIPEP_HOME=${HIPEP_HOME:-$HOME/hipep}
export HIPEP_HOME
export THEROCK_DIST=${THEROCK_DIST:-$HIPEP_HOME/therock}
export HIPEP_EP_LIB=${HIPEP_EP_LIB:-$HIPEP_HOME/hipep/lib}
export AMDGPU_EP_PATH=$HIPEP_EP_LIB/libamdgpu-ep.so
export LD_LIBRARY_PATH=$HIPEP_EP_LIB:$THEROCK_DIST/lib:$THEROCK_DIST/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$HIPEP_HOME/venv/bin:$HIPEP_HOME/hipep/bin:$THEROCK_DIST/bin:$PATH
export HIPEP_MODEL=${HIPEP_MODEL:-$HIPEP_HOME/models/qwen4}
export HIPEP_DRAFTER=${HIPEP_DRAFTER:-$HIPEP_HOME/models/mtp/mtp_35b_v64k.onnx}
