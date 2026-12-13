"""Which prefill chunk sizes does the MTP spec target graph accept, and how fast is each (cold, then warm)?"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "amd_spec"))
import spec_bench_35b as sb
from hipep_session import Gpu, setup_ep

M = os.environ["HIPEP_MODEL"]
ort, devs = setup_ep(os.environ["HIPEP_EP_LIB"], os.path.join(os.environ["THEROCK_DIST"], "bin"))  # run under scripts/env.sh
gpu = Gpu(ort)
GRAPH = os.environ.get("GRAPH", "text_spec_eng_np.onnx")
tg = sb.Target(sb.make_session(ort, devs, os.path.join(M, GRAPH)), gpu, 65536, M)
tg.last_only = tg.has_from
print("graph", GRAPH, "last_only", tg.last_only, flush=True)
tg.need = "hc_last"
rng = np.random.default_rng(0)
for s in [int(x) for x in sys.argv[1:]]:
    for rep in ("cold", "warm"):
        tg.reset()
        ids = [int(x) for x in rng.integers(1000, 100000, s)]
        t = time.time()
        try:
            y, f = tg.run(ids, 0, ids)
            tg.adopt()
            dt = time.time() - t
            print(f"chunk {s:6d} {rep}: {dt:7.2f}s = {s / dt:7.1f} tok/s  features {np.shape(f)}", flush=True)
        except Exception as e:
            print(f"chunk {s:6d} {rep}: FAILED {str(e)[:160]}", flush=True)
            break
print("PROBE_DONE", flush=True)
