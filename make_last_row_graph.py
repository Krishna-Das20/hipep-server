"""Make text_spec_eng_np_last.onnx: AMD's MTP spec target graph with a new int64 input `logits_from` [1].

The lm_head and the GPU argmax then run only on rows [logits_from:] of the chunk. Prefill passes s-1 (only the last
row's next token is needed), decode passes 0 (every row is verified). Everything else - weights (same external data
file), K/V, states, the hc_last features the MTP drafter needs for every row - is unchanged.
"""
import os, sys
import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["HIPEP_MODEL"], "text_spec_eng_np.onnx")
dst = src.replace(".onnx", "_last.onnx")
m = onnx.load(src, load_external_data=False)
g = m.graph
lm = next(n for n in g.node if n.name == "/lm_head/MatMul_Q4")
x = lm.input[0]
g.input.append(helper.make_tensor_value_info("logits_from", TensorProto.INT64, [1]))
g.initializer.extend([numpy_helper.from_array(np.array([np.iinfo(np.int64).max], np.int64), "/spec/logits_to"),
                      numpy_helper.from_array(np.array([1], np.int64), "/spec/logits_axis")])
sl = helper.make_node("Slice", [x, "logits_from", "/spec/logits_to", "/spec/logits_axis"], ["/spec/lm_rows"],
                      name="/spec/lm_rows_slice")
idx = list(g.node).index(lm)
g.node.insert(idx, sl)
lm.input[0] = "/spec/lm_rows"
onnx.save(m, dst)
print("wrote", dst, os.path.getsize(dst) // 1024, "KiB; lm_head input", x, "-> sliced by logits_from")
