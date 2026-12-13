# Modified by Krishna Das (2026-12): Linux support and changes for the server.
# Original: https://huggingface.co/amd/Qwen4-35B-A3B-MTP-Quark-hip-ep (scripts/), Apache License 2.0,
# Modifications copyright (c) 2026 Advanced Micro Devices, Inc. See LICENSE, NOTICE.txt and CHANGES.md here.
"""hip-ep session helpers shared by the Flash-Next scripts: EP registration (strict mode), sessions without CPU
fallback, GPU OrtValues, the chat template, the Spec-Bench prompt selection and the fp8 e4m3 decode table."""
import json
import os
import time

import numpy as np

AMD_VENDOR_ID = 0x1002


def setup_ep(ep_dir, therock_bin):
    ep_dir, therock_bin = os.path.abspath(ep_dir), os.path.abspath(therock_bin)
    for d in (ep_dir, therock_bin):
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        if os.name == "nt":
            os.add_dll_directory(d)
    os.environ["HIPDNN_EP_STRICT"] = "1"
    # 8-row calls (DFlash2 blocks, width-8 verifies) leave the int4 dp4a kernel at hip-ep's default of 7
    # (DFlash2 call 6.1 -> 8.4 ms)
    os.environ.setdefault("HIPDNN_EP_MATMUL_DP4A_MAX_M", "8")
    import onnxruntime as ort
    ort.register_execution_provider_library("hipgpu", os.path.join(ep_dir, "hipgpu.dll" if os.name == "nt" else "libhipgpu.so"))
    devs = [d for d in ort.get_ep_devices() if d.ep_name == "hipgpu"]
    assert devs, "no hipgpu device"
    return ort, devs


def make_session(ort, devs, path):
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.add_provider_for_devices(devs, {})
    so.log_severity_level = 3
    t = time.perf_counter()
    s = ort.InferenceSession(path, sess_options=so)
    print(f"[session] {os.path.basename(path)} providers={s.get_providers()} "
          f"load {time.perf_counter() - t:.1f}s", flush=True)
    return s


class Gpu:
    def __init__(self, ort):
        self.ort = ort

    def zeros(self, shape, dtype):
        return self.ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, dtype), "gpu", 0, AMD_VENDOR_ID)

    def put(self, arr):
        return self.ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr), "gpu", 0, AMD_VENDOR_ID)

    def empty(self, shape, dtype):
        return self.ort.OrtValue.ortvalue_from_shape_and_type(shape, dtype, "gpu", 0, AMD_VENDOR_ID)

    def bind_prefix(self, io, name, value, shape, dtype):
        """Bind the first prod(shape) elements of the GPU OrtValue `value` as input `name` (no copy); the caller
        keeps `value` alive until the run is over."""
        dev = self.ort.OrtDevice.make("gpu", 0, AMD_VENDOR_ID)._get_c_device()
        io._iobinding.bind_input(name, dev, dtype, shape, value.data_ptr())


def load_template(path):
    import jinja2

    def raise_exception(msg):
        raise ValueError(msg)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(open(path, encoding="utf-8").read())


TASKS = ["mt_bench", "translation", "summarization", "qa", "math_reasoning", "rag"]


def spec_bench_prompts(path, per_task, limit, tasks=None):
    """The first per_task questions of every Spec-Bench subtask (or of `tasks`), interleaved by subtask."""
    q = [json.loads(line) for line in open(path, encoding="utf-8")]
    tasks = tasks or TASKS
    by = {t: [] for t in tasks}
    for x in q:
        t = x["category"] if x["category"] in TASKS or x["category"] in by else "mt_bench"
        if t in by:
            by[t].append(x)
    sel = []
    for i in range(per_task):
        for t in tasks:
            if i < len(by[t]):
                sel.append((t, by[t][i]))
    return sel[:limit]


def e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        sgn = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 0x7
        if e == 0xF and m == 0x7:
            t[b] = np.nan
        elif e == 0:
            t[b] = sgn * (m / 8.0) * 2.0 ** -6
        else:
            t[b] = sgn * (1 + m / 8.0) * 2.0 ** (e - 7)
    return t
