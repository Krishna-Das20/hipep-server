# Modified by Krishna Das (2026-12): Linux support and changes for the server.
# Original: https://huggingface.co/amd/Qwen4-35B-A3B-MTP-Quark-hip-ep (scripts/), Apache License 2.0,
# Modifications copyright (c) 2026 Advanced Micro Devices, Inc. See LICENSE, NOTICE.txt and CHANGES.md here.
"""Spec-Bench / single-prompt harness for Qwen4-35B-A3B on hip-ep (Strix Halo iGPU): plain greedy decode vs MTP
speculative decoding with the official MTP head (build_mtp_35b.py). Port of pipeline/flashnext/spec_bench_fn.py
(Flash-Next: same family - hyper-connections, QSA attention, GatedDeltaNet, QMoE, hashed n-gram engram) with the
35B-A3B dimensions (hidden 2048, engram table [160003584, 128] fp8) and only the plain / MTP-chain arms.

  * embeddings (fp16 embed_tokens) and the engram features (fp8 table) are gathered on the host from memory-mapped
    embedding.onnx.data / engram.onnx.data; the engram n-gram context is derived from the committed token history
  * QSA attention: KV [1,2,C,256] and indexer keys [1,C,128] are fixed-capacity buffers bound as past and present
    (in-place append, rewinding is free); position_ids [3,1,s], rotary_position_ids = arange(total)
  * GatedDeltaNet conv / recurrent and engram conv states: two GPU copies (ping-pong); a verify call's state is
    adopted only if every row is kept; otherwise the accepted prefix is re-fed (:b = state rollback instead)
  * prompts: the model's chat_template.jinja (its `{% generation %}` tags are dropped; default = thinking on,
    reasoning effort high; --no-thinking = enable_thinking=False, effort off)

Arms (comma separated, --arms):
  none                       plain greedy decode, 1 row per target call
  NAME:<k>[:t<tau>][:m<n>]   MTP drafter NAME (--drafter NAME=PATH) chained up to k drafts; t<tau>: stop when the
                             draft prob < tau, applied once n drafts are in the chain (m<n>, default 0)
  [:c[<w>]]                  width cap: re-fed rows + drafts <= w (default k+1)
  [:b]                       state rollback (target text_spec_rb.onnx + text_advance.onnx, build_target_rollback_35b.py)
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "flashnext"))
from hipep_session import Gpu, e4m3_table, setup_ep, spec_bench_prompts  # noqa: E402
from hipep_session import make_session as _make_session  # noqa: E402
from spec_bench_fn import prefetch_rows  # noqa: E402


def make_session(ort, devs, path):
    """hip-ep looks for a graph's external data next to the model path as given; a bare file name has no directory
    part ("Failed to open file-ref source: x.onnx\\x.onnx.data"), so sessions always get an absolute path."""
    return _make_session(ort, devs, os.path.abspath(path))

EOS = {248046, 248044}
V = 248320
PREFETCH = os.name == "nt"  # Linux: page cache handles it


def ext_info(onnx_path, name):
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    t = next(i for i in m.graph.initializer if i.name == name)
    kv = {e.key: e.value for e in t.external_data}
    return int(kv.get("offset", 0)), list(t.dims), os.path.join(os.path.dirname(onnx_path), kv["location"])


class Embed:
    def __init__(self, model_dir):
        off, dims, path = ext_info(os.path.join(model_dir, "embedding.onnx"), "model.embed_tokens.weight")
        self.t = np.memmap(path, np.float16, "r", off, tuple(dims))
        self.prefetch = PREFETCH

    def __call__(self, ids):
        ids = np.asarray(ids, np.int64)
        if self.prefetch:
            prefetch_rows(self.t, ids)
        return np.asarray(self.t[ids])


class Engram:
    """Host copy of engram.onnx: NGramHashMapping (2- and 3-gram hashes, 8 heads each, reset at EOS 248044) +
    GatherBlockQuantized of the fp8 e4m3 table (per-tensor scale)."""

    def __init__(self, model_dir):
        p = os.path.join(model_dir, "engram.onnx")
        rd = {}
        for n in ("model.ple.ngram_embedding.weight_scale", "model.ple.eos_token_id", "model.ple.layer_multipliers",
                  "model.ple.head_vocab_sizes", "model.ple.head_offsets", "model.ple.ngram_embedding.weight"):
            rd[n] = ext_info(p, n)
        off, dims, path = rd["model.ple.ngram_embedding.weight"]
        with open(path, "rb") as f:
            def arr(n, dt, cnt):
                f.seek(rd[n][0])
                return np.frombuffer(f.read(cnt * np.dtype(dt).itemsize), dt).copy()
            self.scale = float(arr("model.ple.ngram_embedding.weight_scale", np.float32, 1)[0])
            self.eos = int(arr("model.ple.eos_token_id", np.int64, 1)[0])
            self.mult = arr("model.ple.layer_multipliers", np.int64, 3)
            self.sizes = arr("model.ple.head_vocab_sizes", np.int64, 16)
            self.offs = arr("model.ple.head_offsets", np.int64, 16)
        self.t = np.memmap(path, np.uint8, "r", off, tuple(dims))
        self.d = dims[1]
        self.lut = (e4m3_table() * self.scale).astype(np.float32)
        self.lut16 = self.lut.astype(np.float16)   # lut[rows].astype(fp16) == lut16[rows], element by element
        self.prefetch = PREFETCH

    def ids(self, ctx, ids):
        """ctx: the 2 tokens before ids (pad = eos); returns [s, 16] table rows."""
        hist = np.asarray(list(ctx) + list(ids), np.int64)
        n = len(hist)
        pos = np.arange(n)
        eos_pos = np.where(hist == self.eos, pos, -1)
        prev = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
        seg = pos - (prev + 1)
        sh = []
        for k in range(3):
            src = np.clip(pos - k, 0, None)
            ok = (seg >= k) & (pos - k >= 0)
            sh.append(np.where(ok, hist[src], self.eos))
        with np.errstate(over="ignore"):
            m2 = (sh[0] * self.mult[0]) ^ (sh[1] * self.mult[1])
            m3 = m2 ^ (sh[2] * self.mult[2])
        r2 = np.remainder(m2[:, None], self.sizes[None, :8]) + self.offs[None, :8]
        r3 = np.remainder(m3[:, None], self.sizes[None, 8:]) + self.offs[None, 8:]
        return np.concatenate([r2, r3], 1)[len(ctx):]

    def __call__(self, ctx, ids):
        r = self.ids(ctx, ids).reshape(-1)
        if self.prefetch:
            prefetch_rows(self.t, r)
        rows = np.asarray(self.t[r])
        return self.lut16[rows].reshape(len(ids), 16 * self.d)


# --------------------------------------------------------------------------- fast path helpers
AMD_VENDOR_ID = 0x1002
NPTYPE = {"tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(float16)": np.float16,
          "tensor(float)": np.float32}


class DevRows:
    """Rows [row0, row0 + n) of a GPU tensor [1, R, width] fp16: a feature handle that never leaves the device.
    Slicing returns a view (a pointer offset)."""

    def __init__(self, value, n, width, row0=0):
        self.value, self.n, self.width, self.row0 = value, n, width, row0

    @property
    def ptr(self):
        return self.value.data_ptr() + self.row0 * self.width * 2

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        a, b, step = key.indices(self.n)
        assert step == 1 and b > a, key
        return DevRows(self.value, b - a, self.width, self.row0 + a)


class PosTables:
    """Inputs that depend on positions only, as GPU tables built once; a call binds a view (pointer + shape), no copy.
      ones   int64 [slots]                      attention_mask [1, total]
      i32    int32 arange(slots + 2)            past_sequence_length / seqlens_k / total_seq_len [1]
      rot    int64, for every total the block arange(total) x 3     rotary_position_ids [3, 1, total]
      pos(s) int64 [slots, 3, s], value p + i   position_ids [3, 1, s] of rows at positions p .. p + s - 1"""

    def __init__(self, gpu, slots):
        self.gpu, self.slots = gpu, slots
        self.cdev = gpu.ort.OrtDevice.make("gpu", 0, AMD_VENDOR_ID)._get_c_device()
        self.ones = gpu.put(np.ones(slots, np.int64))
        self.i32 = gpu.put(np.arange(slots + 2, dtype=np.int32))
        self._keep = {}   # Linux/512k patch: per-call uploads, kept alive until the next bind of the same name

    def bind(self, io, name, kind, a, s=None):
        b = io._iobinding.bind_input
        if kind == "ones":
            b(name, self.cdev, np.int64, [1, a], self.ones.data_ptr())
        elif kind == "i32":
            b(name, self.cdev, np.int32, [1], self.i32.data_ptr() + 4 * a)
        elif kind == "rot":
            v = self.gpu.put(np.tile(np.arange(a, dtype=np.int64), 3))
            self._keep[(id(io), name)] = v
            b(name, self.cdev, np.int64, [3, 1, a], v.data_ptr())
        else:
            v = self.gpu.put(np.tile(np.arange(a, a + s, dtype=np.int64), 3))
            self._keep[(id(io), name)] = v
            b(name, self.cdev, np.int64, [3, 1, s], v.data_ptr())


# --------------------------------------------------------------------------- target
FEATS = ("hc_last", "dflash_taps")


class Target:
    def __init__(self, sess, gpu, slots, model_dir, adv=None):
        self.sess, self.gpu, self.slots = sess, gpu, slots
        self.tables, self._fastctx, self.host_log, self.eng_sess = None, {}, [], None
        self.zero_kv = False
        self.adv = adv
        self.rb_buf, self.rb_out, self.rb_last = {}, {}, None
        self.adv_calls, self.adv_ms = 0, 0.0
        self.rb_shape = {o.name: o.shape for o in sess.get_outputs()
                         if not (o.name in FEATS or o.name in ("next_ids", "next_logit", "logits")
                                 or o.name.startswith("present") or o.name.endswith(".ple_tokens"))}
        self.rb_names = list(self.rb_shape)
        if adv is not None:
            self.adv_in = [i.name for i in adv.get_inputs() if i.name in self.rb_shape]
            assert self.adv_in, "target graph has none of the advance graph's inputs (build_target_rollback_35b.py)"
            self.adv_extra = [(o.name, o.shape) for o in adv.get_outputs() if not o.name.startswith("present.")]
        self.emb, self.engram = Embed(model_dir), Engram(model_dir)
        self.out_names = [o.name for o in sess.get_outputs()]
        self.width = {o.name: o.shape[2] for o in sess.get_outputs() if o.name in FEATS}
        self.need = None
        self.shared, self.st = {}, [{}, {}]
        for i in sess.get_inputs():
            n, shp = i.name, i.shape
            if n.startswith("past_key_values."):
                self.shared[n] = (gpu.zeros([1, shp[1], slots, 256], np.float16), "present." + n[16:])
            elif n.endswith(".indexer_key"):
                self.shared[n] = (gpu.zeros([1, slots, shp[2]], np.float16), "present." + n[5:])
            elif n.endswith((".conv", ".recurrent", ".ple_conv")):
                dt = np.float32 if n.endswith(".recurrent") else np.float16
                for b in range(2):
                    self.st[b][n] = gpu.zeros([1] + list(shp[1:]), dt)
        # graphs of build_target_engram_inline_35b.py do the engram lookup themselves (no engram_embeddings input)
        self.eng_inline = "engram_embeddings" not in [i.name for i in sess.get_inputs()]
        self.ple_tok = next(i.name for i in sess.get_inputs() if i.name.endswith(".ple_tokens"))
        # the export names the ple_tokens output like the input (genai_config present_ple_token_names = past.%d...)
        self.ple_out = next((n for n in ("present" + self.ple_tok[4:], self.ple_tok) if n in self.out_names), None)
        self.cur = 0
        self.calls = self.rows = 0
        self.t_host = self.t_run = 0.0
        # last-row graphs (make_last_row_graph.py): lm_head/argmax only on rows [logits_from:]; decode binds 0
        self.has_from = "logits_from" in [i.name for i in sess.get_inputs()]
        self.from0 = gpu.put(np.zeros(1, np.int64)) if self.has_from else None
        self.last_only = False    # set by the caller around prefill calls: only the last row's next id is needed

    def reset(self):
        for b in range(2):
            for n, v in self.st[b].items():
                self.st[b][n] = self.gpu.zeros(v.shape(), np.float32 if n.endswith(".recurrent") else np.float16)
        self.cur = 0
        for f in self._fastctx.values():   # the kept bindings name the old state buffers
            f["io"] = None
        if self.zero_kv:   # --zero-kv: no rows of an earlier run beyond the current length (K/V, indexer keys)
            for v, _ in self.shared.values():
                v.update_inplace(np.zeros(v.shape(), np.float16))

    # ---- fast path (--fast): what changes between two calls of the same row count is four small token-dependent
    # inputs and four position-only inputs. The token-dependent ones live in one kept GPU buffer per row count
    # (64-byte aligned segments, bound as views), filled with a single upload per call; the position-only ones are
    # views of PosTables. Everything else (K/V, indexer keys, states, outputs) stays bound in one kept IOBinding per
    # (row count, state parity); features stay on the GPU (DevRows). Same graph, same kernels and same data as run():
    # the outputs are identical.
    # --engram-gpu: the engram features come from the model's own engram.onnx on the GPU (the table in device memory,
    # as in the onnxruntime-genai pipeline) instead of the host gather from the memory-mapped table, whose rows page
    # in from disk when the OS file cache does not hold them (stalls of up to 10 ms per call). The session reads the
    # token ids / n-gram context from the kept input buffer and writes a kept device buffer the target reads.
    def enable_fast(self, tables, eng_sess=None):
        self.tables, self.eng_sess = tables, eng_sess

    def _fast(self, s):
        g = self.gpu
        f = self._fastctx.get(s)
        if f is None:
            h, e = self.emb.t.shape[1], 16 * self.engram.d
            segs, off = {}, 0
            for name, dt, shape in (("input_ids", np.int64, [1, s]), (self.ple_tok, np.int64, [1, 2]),
                                    ("inputs_embeds", np.float16, [1, s, h]),
                                    ("engram_embeddings", np.float16, [1, s, e])):
                if name == "engram_embeddings" and (self.eng_sess is not None or self.eng_inline):
                    continue
                nb = int(np.prod(shape)) * np.dtype(dt).itemsize
                segs[name] = (dt, shape, off, nb)
                off += -(-nb // 64) * 64
            host = np.zeros(off, np.uint8)
            f = dict(host=host, pack=g.put(host), segs=segs,
                     view={n: host[o:o + nb].view(dt).reshape(shape) for n, (dt, shape, o, nb) in segs.items()},
                     out_ids=g.empty([1, s], np.int64), outs={}, io=None,
                     rb={n: g.empty([1, s] + list(self.rb_shape[n][2:]), np.float16) for n in self.rb_names})
            if self.eng_sess is not None and not self.eng_inline:
                f["eng"] = g.zeros([1, s, e], np.float16)
                eio = self.eng_sess.io_binding()
                for i in self.eng_sess.get_inputs():
                    dt, shape, o, _ = segs[i.name]
                    eio._iobinding.bind_input(i.name, self.tables.cdev, dt, shape, f["pack"].data_ptr() + o)
                f["eng_extra"] = []
                for o in self.eng_sess.get_outputs():
                    if o.name == "engram_embeddings":
                        eio.bind_ortvalue_output(o.name, f["eng"])
                    else:   # the n-gram context for the next call; the harness derives it from the token history
                        f["eng_extra"].append(g.empty([1, 2], np.int64))
                        eio.bind_ortvalue_output(o.name, f["eng_extra"][-1])
                f["eio"] = eio
            for n in self.out_names:
                if n in FEATS:
                    f["outs"][n] = g.empty([1, s, self.width[n]], np.float16)
                elif n == "next_logit":
                    f["outs"][n] = g.empty([1, s], np.float16)
                elif n == "logits":
                    f["outs"][n] = g.empty([1, s, V], np.float16)
            if self.ple_out:
                f["outs"][self.ple_out] = g.empty([1, 2], np.int64)
            self._fastctx[s] = f
        if f["io"] is None:
            f["io"] = []
            for cur in (0, 1):
                io = self.sess.io_binding()
                for n, (dt, shape, o, _) in f["segs"].items():
                    io._iobinding.bind_input(n, self.tables.cdev, dt, shape, f["pack"].data_ptr() + o)
                if self.has_from:
                    io.bind_ortvalue_input("logits_from", self.from0)
                if "eng" in f:
                    io.bind_ortvalue_input("engram_embeddings", f["eng"])
                io.bind_ortvalue_output("next_ids", f["out_ids"])
                for n, v in list(f["outs"].items()) + list(f["rb"].items()):
                    io.bind_ortvalue_output(n, v)
                for n, (v, pn) in self.shared.items():
                    io.bind_ortvalue_input(n, v)
                    io.bind_ortvalue_output(pn, v)
                for n in self.st[0]:
                    io.bind_ortvalue_input(n, self.st[cur][n])
                    io.bind_ortvalue_output("present." + n[5:], self.st[1 - cur][n])
                f["io"].append(io)
        return f

    def _run_fast(self, ids, pos0, seq, t0):
        s, total = len(ids), pos0 + len(ids)
        f = self._fast(s)
        ctx = ([self.engram.eos] * 2 + list(seq[max(0, pos0 - 2):pos0]))[-2:]
        v = f["view"]
        v["input_ids"][0] = ids
        v[self.ple_tok][0] = ctx
        ta = time.perf_counter()
        v["inputs_embeds"][0] = self.emb(ids)
        tb_ = time.perf_counter()
        if self.eng_inline:   # the lookup is part of the target graph
            tc = tb_
            f["pack"].update_inplace(f["host"])
        elif self.eng_sess is None:
            v["engram_embeddings"][0] = self.engram(ctx, ids)
            tc = time.perf_counter()
            f["pack"].update_inplace(f["host"])
        else:   # "engram_gather" is then the engram session's call, "upload" the ids / context / embedding upload
            f["pack"].update_inplace(f["host"])
            tc0 = time.perf_counter()
            self.eng_sess.run_with_iobinding(f["eio"])
            f["eio"].synchronize_outputs()   # another session reads the buffer next
            tc = tb_ + (time.perf_counter() - tc0)
        td = time.perf_counter()
        io, tb = f["io"][self.cur], self.tables
        tb.bind(io, "attention_mask", "ones", total)
        tb.bind(io, "position_ids", "pos", pos0, s)
        tb.bind(io, "rotary_position_ids", "rot", total)
        tb.bind(io, "past_sequence_length", "i32", pos0)
        t1 = time.perf_counter()
        # host steps of this call in seconds: setup, embedding gather, engram gather, upload, binds
        self.host_log.append((ta - t0, tb_ - ta, tc - tb_, td - tc, t1 - td))
        self.sess.run_with_iobinding(io)
        y = [int(t) for t in f["out_ids"].numpy().reshape(-1)]
        self.rb_last = f["rb"]
        self.t_host += t1 - t0
        self.t_run += time.perf_counter() - t1
        self.calls += 1
        self.rows += s
        return y, (DevRows(f["outs"][self.need], s, self.width[self.need]) if self.need else None)

    def run(self, ids, pos0, seq):
        """Feed rows `ids` at positions pos0.. (seq[p] = token at position p for p < pos0). Returns next-token ids per
        row and the active drafter's feature rows. State is NOT adopted yet."""
        t0 = time.perf_counter()
        s, total = len(ids), pos0 + len(ids)
        assert total <= self.slots, (total, self.slots)
        if self.tables is not None and s <= 16:
            return self._run_fast(ids, pos0, seq, t0)
        g = self.gpu
        ctx = ([self.engram.eos] * 2 + list(seq[max(0, pos0 - 2):pos0]))[-2:]
        io = self.sess.io_binding()
        io.bind_ortvalue_input("input_ids", g.put(np.asarray([ids], np.int64)))
        io.bind_ortvalue_input("inputs_embeds", g.put(self.emb(ids)[None]))
        if not self.eng_inline:
            io.bind_ortvalue_input("engram_embeddings", g.put(self.engram(ctx, ids)[None]))
        io.bind_ortvalue_input("attention_mask", g.put(np.ones([1, total], np.int64)))
        pos = np.arange(pos0, total, dtype=np.int64)
        io.bind_ortvalue_input("position_ids", g.put(np.broadcast_to(pos, (3, 1, s)).copy()))
        io.bind_ortvalue_input("rotary_position_ids",
                               g.put(np.broadcast_to(np.arange(total, dtype=np.int64), (3, 1, total)).copy()))
        io.bind_ortvalue_input("past_sequence_length", g.put(np.array([pos0], np.int32)))
        if self.has_from:
            io.bind_ortvalue_input("logits_from", g.put(np.array([s - 1 if self.last_only else 0], np.int64)))
        names = ["next_ids"] + ([self.need] if self.need else [])
        for n in names:  # first: get_outputs() follows the binding order
            io.bind_output(n, "cpu")
        io.bind_ortvalue_input(self.ple_tok, g.put(np.asarray([ctx], np.int64)))
        if self.ple_out:
            io.bind_ortvalue_output(self.ple_out, g.empty([1, 2], np.int64))
        for n in self.out_names:
            if n in names:
                continue
            if n in FEATS or n == "next_logit":
                rows = 1 if (n == "next_logit" and self.has_from and self.last_only) else s
                shape = [1, rows] if n == "next_logit" else [1, s, self.width[n]]
                io.bind_ortvalue_output(n, g.empty(shape, np.float16))
            elif n == "logits":
                io.bind_ortvalue_output(n, g.empty([1, s, V], np.float16))
        for n, (v, pn) in self.shared.items():
            io.bind_ortvalue_input(n, v)
            io.bind_ortvalue_output(pn, v)
        nxt = 1 - self.cur
        for n in self.st[0]:
            io.bind_ortvalue_input(n, self.st[self.cur][n])
            io.bind_ortvalue_output("present." + n[5:], self.st[nxt][n])
        if self.rb_names:  # per-row inputs of the state ops, kept on the GPU for advance()
            buf = self.rb_buf.get(s) or {n: g.empty([1, s] + list(self.rb_shape[n][2:]), np.float16)
                                         for n in self.rb_names}
            if s <= 16:
                self.rb_buf[s] = buf
            for n, v in buf.items():
                io.bind_ortvalue_output(n, v)
            self.rb_last = buf
        t1 = time.perf_counter()
        self.sess.run_with_iobinding(io)
        vals = io.get_outputs()
        res = {n: vals[i].numpy() for i, n in enumerate(names)}
        self.t_host += t1 - t0
        self.t_run += time.perf_counter() - t1
        self.calls += 1
        self.rows += s
        y = [int(t) for t in res["next_ids"].reshape(-1)]
        return y, (res[self.need][0] if self.need else None)

    def adopt(self):
        self.cur = 1 - self.cur

    def advance(self, keep):
        """After run() (state not adopted): make the states those after the first `keep` rows of that call."""
        t = time.perf_counter()
        g, io = self.gpu, self.adv.io_binding()
        for n in self.adv_in:
            g.bind_prefix(io, n, self.rb_last[n], [1, keep] + list(self.rb_shape[n][2:]), np.float16)
        nxt = 1 - self.cur
        for n in self.st[0]:
            io.bind_ortvalue_input(n, self.st[self.cur][n])
            io.bind_ortvalue_output("present." + n[5:], self.st[nxt][n])
        if keep not in self.rb_out:
            self.rb_out[keep] = [(n, g.empty([1, keep] + list(shp[2:]), np.float16)) for n, shp in self.adv_extra]
        for n, v in self.rb_out[keep]:
            io.bind_ortvalue_output(n, v)
        self.adv.run_with_iobinding(io)
        io.synchronize_outputs()
        self.cur = nxt
        self.adv_calls += 1
        self.adv_ms += (time.perf_counter() - t) * 1e3

    def prefill(self, ids, chunk):
        ys, fs = [], []
        tables, self.tables = self.tables, None   # prefill on the host path: its features go to the drafter's prefill
        try:
            for s in range(0, len(ids), chunk):
                y, f = self.run(ids[s:s + chunk], s, ids)
                self.adopt()
                ys += y
                if f is not None:
                    fs.append(f)
        finally:
            self.tables = tables
        return ys, (np.concatenate(fs) if fs else None)


# --------------------------------------------------------------------------- MTP chain
class Chain:
    def __init__(self, sess, gpu, slots, emb):
        self.sess, self.gpu, self.slots, self.emb = sess, gpu, slots, emb
        self.need = "hc_last"
        self.base = 0   # windowed drafter: K/V of position p lives at cache index p - base (0 = whole context)
        ins = {i.name: i for i in sess.get_inputs()}
        nkv, hd = ins["past_key"].shape[1], ins["past_key"].shape[3]
        self.k = gpu.zeros([1, nkv, slots, hd], np.float16)
        self.v = gpu.zeros([1, nkv, slots, hd], np.float16)
        self.calls, self.ms = 0, 0.0
        self.tables, self._fastctx, self.slot = None, {}, 0
        self.zero_kv = False
        self.hc, self.h = ins["hidden_hc"].shape[2], ins["input_embeds"].shape[2]
        self.outs = {o.name: (NPTYPE[o.type], list(o.shape[2:])) for o in sess.get_outputs()
                     if o.name in ("draft_ids", "draft_prob")}

    # ---- fast path (--fast), as for the target: one kept IOBinding per (row count, output buffer); the feature rows
    # are bound by device pointer when they are a DevRows view (the target's hc_last or this head's previous
    # hidden_hc_out); hidden_hc_out goes to two alternated kept buffers, so a chained step never writes the buffer it
    # reads; only draft ids / probabilities come back to the host.
    def enable_fast(self, tables):
        self.tables = tables

    def _run_fast(self, ids, hidden, pos0, t):
        m, total = len(ids), pos0 + len(ids) - self.base
        g, tb = self.gpu, self.tables
        f = self._fastctx.get(m)
        if f is None:
            f = dict(emb=g.zeros([1, m, self.h], np.float16), io=[],
                     hid=[g.empty([1, m, self.hc], np.float16) for _ in range(2)],
                     **{n: g.empty([1, m] + tail, dt) for n, (dt, tail) in self.outs.items()})
            for b in range(2):
                io = self.sess.io_binding()
                io.bind_ortvalue_input("input_embeds", f["emb"])
                for n in self.outs:
                    io.bind_ortvalue_output(n, f[n])
                io.bind_ortvalue_output("hidden_hc_out", f["hid"][b])
                io.bind_ortvalue_input("past_key", self.k)
                io.bind_ortvalue_input("past_value", self.v)
                io.bind_ortvalue_output("present_key", self.k)
                io.bind_ortvalue_output("present_value", self.v)
                f["io"].append(io)
            self._fastctx[m] = f
        self.slot ^= 1
        io = f["io"][self.slot]
        f["emb"].update_inplace(np.ascontiguousarray(self.emb(ids)[None]))
        if isinstance(hidden, DevRows):
            assert hidden.n == m and hidden.width == self.hc, (hidden.n, m, hidden.width, self.hc)
            io._iobinding.bind_input("hidden_hc", tb.cdev, np.float16, [1, m, self.hc], hidden.ptr)
        else:
            io.bind_ortvalue_input("hidden_hc", g.put(np.asarray(hidden, np.float16).reshape(1, m, -1)))
        tb.bind(io, "position_ids", "pos", pos0, m)          # true positions (RoPE); cache index is pos - base
        tb.bind(io, "seqlens_k", "i32", total - 1)
        tb.bind(io, "total_seq_len", "i32", total)
        self.sess.run_with_iobinding(io)
        ids_o, prob_o = f["draft_ids"].numpy(), f["draft_prob"].numpy()
        self.calls += 1
        self.ms += (time.perf_counter() - t) * 1e3
        return ids_o[0], prob_o[0], DevRows(f["hid"][self.slot], m, self.hc)

    def run(self, ids, hidden, pos0):
        """rows: (token ids [m] = the token after each hidden row, hidden [m, 4H]) at positions pos0..;
        returns per-row draft id, prob and the HC stream out."""
        t = time.perf_counter()
        m, total = len(ids), pos0 + len(ids)
        assert total - self.base <= self.slots and pos0 >= self.base, (pos0, m, self.base)
        if self.tables is not None and m <= 16:
            return self._run_fast(ids, hidden, pos0, t)
        g = self.gpu
        io = self.sess.io_binding()
        io.bind_ortvalue_input("input_embeds", g.put(self.emb(ids)[None]))
        io.bind_ortvalue_input("hidden_hc", g.put(hidden.reshape(1, m, -1).astype(np.float16)))
        pos = np.arange(pos0, total, dtype=np.int64)
        io.bind_ortvalue_input("position_ids", g.put(np.broadcast_to(pos, (3, 1, m)).copy()))
        io.bind_ortvalue_input("seqlens_k", g.put(np.array([total - self.base - 1], np.int32)))
        io.bind_ortvalue_input("total_seq_len", g.put(np.array([total - self.base], np.int32)))
        for n in ("draft_ids", "draft_prob", "hidden_hc_out"):
            io.bind_output(n, "cpu")
        io.bind_ortvalue_input("past_key", self.k)
        io.bind_ortvalue_input("past_value", self.v)
        io.bind_ortvalue_output("present_key", self.k)
        io.bind_ortvalue_output("present_value", self.v)
        self.sess.run_with_iobinding(io)
        ids_o, prob_o, hid_o = [v.numpy() for v in io.get_outputs()[:3]]
        self.calls += 1
        self.ms += (time.perf_counter() - t) * 1e3
        return ids_o[0], prob_o[0], hid_o[0]

    def prefill(self, ids, hidden, chunk):
        if self.zero_kv:   # --zero-kv: no rows of an earlier run beyond the current length
            for v in (self.k, self.v):
                v.update_inplace(np.zeros(v.shape(), np.float16))
        for s in range(0, len(ids), chunk):
            r = self.run(ids[s:s + chunk], hidden[s:s + chunk], s)
        return r


# --------------------------------------------------------------------------- DFlash2 block drafter
class Block:
    """DFlash2 block graph (build_dflash2_35b.py). One call drafts the tokens at anchor_pos + 1 .. anchor_pos + S on
    top of the accumulated context K/V, which holds exactly the positions before the anchor: the call appends the
    target's feature rows `ctx` (positions ctx_pos0 ..) and runs the block [anchor, mask x (B - 1)]; the greedy lattice
    walk runs in the graph. Port of pipeline/flashnext/spec_bench_fn.py Block.
    Fast path (--fast): ctx rows bound by device pointer when they are a DevRows view of the target's feature output;
    the context K/V in two ping-pong buffers per layer at full capacity, bound as views of the current length (the
    graph concatenates past and new rows, so present never aliases past); positions as views of a GPU arange table;
    block embeddings and the anchor id in kept buffers; outputs to kept buffers, only draft ids / gates fetched."""

    def __init__(self, sess, gpu, emb, slots, window=2048):
        import onnx
        self.sess, self.gpu, self.emb, self.slots, self.window = sess, gpu, emb, slots, window
        meta = {p.key: p.value for p in onnx.load(sess._model_path, load_external_data=False).metadata_props}
        self.B, self.S, self.mask_id = int(meta["block"]), int(meta["slots"]), int(meta["mask_token_id"])
        self.need = "dflash_taps"
        self.mask_row = self.emb([self.mask_id])
        ins = {i.name: i for i in sess.get_inputs()}
        self.kv = [n[len("past_"):] for n in ins if n.startswith("past_")]
        self.kvshape = {n: list(ins["past_" + n].shape) for n in self.kv}
        self.width = ins["ctx_taps"].shape[2]
        self.heads = [o.name for o in sess.get_outputs() if not o.name.startswith("present_")]
        self.calls, self.ms = 0, 0.0
        self.tables, self.zero_kv = None, False

    def enable_fast(self, tables):
        self.tables = tables
        g = self.gpu
        self.ar = g.put(np.arange(self.slots + 2 * self.B, dtype=np.int64))
        self.kvbuf = {n: [g.zeros(self._shape(n, self.slots), np.float16) for _ in range(2)] for n in self.kv}
        self.blk_host = np.zeros((1, self.B, self.emb.t.shape[1]), np.float16)
        self.blk = g.put(self.blk_host)
        self.anchor = g.zeros([1, 1], np.int64)
        self.outs = {"draft_ids": g.empty([1, self.S], np.int64), "draft_scores": g.empty([1, self.S], np.float32),
                     "conf": g.empty([1, self.S], np.float32)}

    def reset(self):
        self.P, self.cur, self.base = 0, 0, 0
        if self.tables is None:
            self.past = {n: self.gpu.zeros(self._shape(n, 0), np.float16) for n in self.kv}

    def _shape(self, n, P):
        s = list(self.kvshape[n])
        s[2] = P
        return s

    def run(self, ctx, ctx_pos0, anchor, anchor_pos):
        t = time.perf_counter()
        c = len(ctx)
        # Long-context patch: the drafter was trained with a 2048-token sliding window. On the first call of a long
        # prompt keep only the most recent rows (room left for DRAFT_RESERVE new tokens) and rebase positions to the
        # kept window; RoPE attention depends only on relative positions, so this is the windowed context exactly.
        if self.P == 0 and self.base == 0 and c + self.B + DRAFT_RESERVE > self.window:
            keep = self.window - self.B - DRAFT_RESERVE
            drop = c - keep
            ctx, c, self.base = ctx[drop:], keep, drop
            ctx_pos0 += drop   # the kept rows start `drop` positions later
        ctx_pos0, anchor_pos = ctx_pos0 - self.base, anchor_pos - self.base
        assert ctx_pos0 == self.P and anchor_pos == self.P + c, (ctx_pos0, self.P, c, anchor_pos)
        assert self.P + c + self.B <= min(self.window, self.slots), "context beyond the drafter's sliding window"
        if self.tables is not None:
            return self._run_fast(ctx, ctx_pos0, anchor, anchor_pos, t)
        g = self.gpu
        io = self.sess.io_binding()
        io.bind_ortvalue_input("ctx_taps", g.put(np.asarray(ctx, np.float16)[None]))
        io.bind_ortvalue_input("ctx_pos", g.put(np.arange(ctx_pos0, ctx_pos0 + c, dtype=np.int64)[None]))
        blk = np.concatenate([self.emb([anchor]), np.repeat(self.mask_row, self.B - 1, 0)])
        io.bind_ortvalue_input("block_embeds", g.put(blk[None]))
        io.bind_ortvalue_input("block_pos", g.put(np.arange(anchor_pos, anchor_pos + self.B, dtype=np.int64)[None]))
        io.bind_ortvalue_input("anchor_id", g.put(np.array([[anchor]], np.int64)))
        for n in self.heads:
            io.bind_output(n, "cpu")
        new = {}
        for n in self.kv:
            io.bind_ortvalue_input("past_" + n, self.past[n])
            v = g.empty(self._shape(n, self.P + c), np.float16)
            io.bind_ortvalue_output("present_" + n, v)
            new[n] = v
        self.sess.run_with_iobinding(io)
        o = io.get_outputs()
        r = {n: o[j].numpy() for j, n in enumerate(self.heads)}
        self.past = new
        return self._done(r["draft_ids"], r["conf"], c, t)

    def _run_fast(self, ctx, ctx_pos0, anchor, anchor_pos, t):
        g, tb = self.gpu, self.tables
        c = len(ctx)
        io = self.sess.io_binding()
        bi = io._iobinding.bind_input
        bo = io._iobinding.bind_output
        if isinstance(ctx, DevRows):
            assert ctx.width == self.width, (ctx.width, self.width)
            bi("ctx_taps", tb.cdev, np.float16, [1, c, self.width], ctx.ptr)
        else:
            io.bind_ortvalue_input("ctx_taps", g.put(np.asarray(ctx, np.float16)[None]))
        bi("ctx_pos", tb.cdev, np.int64, [1, c], self.ar.data_ptr() + 8 * ctx_pos0)
        bi("block_pos", tb.cdev, np.int64, [1, self.B], self.ar.data_ptr() + 8 * anchor_pos)
        self.blk_host[0, 0] = self.emb([anchor])[0]
        self.blk_host[0, 1:] = self.mask_row[0]
        self.blk.update_inplace(self.blk_host)
        self.anchor.update_inplace(np.array([[anchor]], np.int64))
        io.bind_ortvalue_input("block_embeds", self.blk)
        io.bind_ortvalue_input("anchor_id", self.anchor)
        for n, v in self.outs.items():
            io.bind_ortvalue_output(n, v)
        src, dst = self.cur, 1 - self.cur
        for n in self.kv:
            bi("past_" + n, tb.cdev, np.float16, self._shape(n, self.P), self.kvbuf[n][src].data_ptr())
            bo("present_" + n, tb.cdev, np.float16, self._shape(n, self.P + c), self.kvbuf[n][dst].data_ptr())
        self.sess.run_with_iobinding(io)
        self.cur = dst
        return self._done(self.outs["draft_ids"].numpy(), self.outs["conf"].numpy(), c, t)

    def _done(self, ids, conf, c, t):
        self.P += c
        self.calls += 1
        self.ms += (time.perf_counter() - t) * 1e3
        return [int(x) for x in ids[0]], [float(x) for x in conf[0]]


PREFILL_CHUNK = 256
DRAFT_RESERVE = 300   # long-context patch: new tokens the windowed drafter context must still fit
DRAFT_LOG = os.environ.get("SPEC_BENCH_DRAFT_LOG") == "1"   # stats["draft_log"]: the drafter's output per step


# --------------------------------------------------------------------------- decode loops
def decode_plain(tg, prompt, max_new):
    tg.reset()
    tp = time.perf_counter()
    y, _ = tg.prefill(prompt, PREFILL_CHUNK)
    prefill_s = time.perf_counter() - tp
    out = [y[-1]]
    seq = list(prompt) + out
    pos = len(prompt)
    tg.host_log = []
    t0 = time.perf_counter()
    calls0 = tg.calls
    while len(out) < max_new and out[-1] not in EOS:
        y, _ = tg.run([out[-1]], pos, seq)
        tg.adopt()
        pos += 1
        out.append(y[0])
        seq.append(y[0])
    dt = time.perf_counter() - t0
    return out, dict(prefill_s=prefill_s, decode_s=dt, target_calls=tg.calls - calls0, iters=tg.calls - calls0,
                     new_tokens=len(out) - 1)


def decode_chain(tg, dr, prompt, max_new, k, tau, cap=None, kmin=0, rollback=False):
    tg.reset()
    n = len(prompt)
    tp = time.perf_counter()
    y, eh = tg.prefill(prompt, PREFILL_CHUNK)
    prefill_s = time.perf_counter() - tp
    out = [y[-1]]
    # draft prefill: row j = (token j+1, HC stream after token j), position j
    d_ids, d_prob, d_hid = dr.prefill(prompt[1:] + [out[0]], eh, PREFILL_CHUNK)
    t0 = time.perf_counter()
    calls0, rows0, dcalls0, dms0, ams0 = tg.calls, tg.rows, dr.calls, dr.ms, tg.adv_ms
    th0, tr0 = tg.t_host, tg.t_run
    tg.host_log = []
    C = n
    seq = list(prompt)        # tokens at positions [0, C) (in the target state)
    pending = [out[0]]
    last_draft = (int(d_ids[-1]), float(d_prob[-1]), d_hid[-1:])
    last_pos = n - 1
    stats = dict(iters=0, accepted=0, drafted=0, refed=0, rolled=0, acc_hist=[0] * (k + 1), width_hist={},
                 offered=[0] * (k + 1), accepted_at=[0] * (k + 1))
    def fhash(x):   # fingerprint of the feature rows given to the drafter (host path only)
        import hashlib
        return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()[:8] if isinstance(x, np.ndarray) else None

    # (position, draft id, prob, hash of the feature rows of that drafter call)
    dlog = [(n - 1, int(d_ids[-1]), float(d_prob[-1]), fhash(eh))] if DRAFT_LOG else None
    while len(out) < max_new and out[-1] not in EOS:
        drafts = []
        did, dp, dh = last_draft
        pos = last_pos
        kk = k if cap is None else max(0, min(k, cap - len(pending)))
        while len(drafts) < kk:
            if tau is not None and len(drafts) >= kmin and dp < tau:
                break
            drafts.append(did)
            if len(drafts) == kk:
                break
            ii, pp, hh = dr.run([did], dh, pos + 1)
            pos += 1
            did, dp, dh = int(ii[0]), float(pp[0]), hh[-1:]
        rows = pending + drafts
        np_ = len(pending)
        stats["refed"] += np_ - 1
        stats["width_hist"][len(rows)] = stats["width_hist"].get(len(rows), 0) + 1
        y, eh = tg.run(rows, C, seq)
        a = 0
        while a < len(drafts) and drafts[a] == y[np_ - 1 + a]:
            a += 1
        new = drafts[:a] + [y[np_ - 1 + a]]
        stats["iters"] += 1
        stats["accepted"] += a
        stats["drafted"] += len(drafts)
        stats["acc_hist"][a] += 1
        for j in range(len(drafts)):
            stats["offered"][j + 1] += 1
            stats["accepted_at"][j + 1] += int(j < a)
        C_old = C
        if a == len(drafts):
            tg.adopt()
            C += len(rows)
            seq += rows
            pending = [new[-1]]
        elif rollback:
            tg.advance(np_ + a)
            seq += rows[:np_ + a]
            C += np_ + a
            stats["rolled"] += 1
            pending = [new[-1]]
        else:
            pending = pending + new
        out.extend(new)
        if len(out) >= max_new or any(t in EOS for t in new):
            break
        r0, r1 = np_ - 1, np_ + a
        d_ids, d_prob, d_hid = dr.run([y[r] for r in range(r0, r1)], eh[r0:r1], C_old + r0)
        last_draft = (int(d_ids[-1]), float(d_prob[-1]), d_hid[-1:])
        last_pos = C_old + r1 - 1
        if dlog is not None:
            dlog.append((last_pos, last_draft[0], last_draft[1], fhash(eh[r0:r1])))
    dt = time.perf_counter() - t0
    for i, t in enumerate(out):
        if t in EOS:
            out = out[:i + 1]
            break
    out = out[:max_new]
    stats.update(prefill_s=prefill_s, decode_s=dt, target_calls=tg.calls - calls0, target_rows=tg.rows - rows0,
                 draft_calls=dr.calls - dcalls0, draft_ms=dr.ms - dms0, advance_ms=tg.adv_ms - ams0,
                 target_host_ms=(tg.t_host - th0) * 1e3, target_run_ms=(tg.t_run - tr0) * 1e3,
                 new_tokens=len(out) - 1)
    if dlog is not None:
        stats["draft_log"] = dlog
    if tg.host_log:   # fast path: host steps per call (setup, embedding gather, engram gather, upload, binds)
        h = np.asarray(tg.host_log) * 1e3
        stats["host_steps"] = dict(names=["setup", "emb_gather", "engram_gather", "upload", "binds"],
                                   sum_ms=h.sum(0).round(3).tolist(), median_ms=np.median(h, 0).round(4).tolist(),
                                   max_ms=h.max(0).round(3).tolist(),
                                   calls_over_1ms=(h > 1.0).sum(0).tolist())
    return out, stats


def decode_block(tg, dr, prompt, max_new, k, tau, cap=None, kmin=0, rollback=False):
    """DFlash2: each verify takes up to k of the block's drafts (cut at the first draft whose gate < tau, once kmin
    drafts are in; width capped at cap rows), and the next block is drafted from the rows the verify kept."""
    tg.reset()
    dr.reset()
    n = len(prompt)
    tp = time.perf_counter()
    y, fh = tg.prefill(prompt, PREFILL_CHUNK)
    prefill_s = time.perf_counter() - tp
    out = [y[-1]]
    d_ids, d_gate = dr.run(fh, 0, out[0], n)
    t0 = time.perf_counter()
    calls0, rows0, dcalls0, dms0, ams0 = tg.calls, tg.rows, dr.calls, dr.ms, tg.adv_ms
    th0, tr0 = tg.t_host, tg.t_run
    tg.host_log = []
    C = n
    seq = list(prompt)
    pending = [out[0]]
    stats = dict(iters=0, accepted=0, drafted=0, refed=0, rolled=0, acc_hist=[0] * (k + 1), width_hist={},
                 offered=[0] * (k + 1), accepted_at=[0] * (k + 1), gate_log=[])
    while len(out) < max_new and out[-1] not in EOS:
        kk = k if cap is None else max(0, min(k, cap - len(pending)))
        drafts = []
        for j, (d, p) in enumerate(zip(d_ids[:kk], d_gate[:kk])):
            if tau is not None and j >= kmin and p < tau:
                break
            drafts.append(d)
        rows = pending + drafts
        np_ = len(pending)
        stats["refed"] += np_ - 1
        stats["width_hist"][len(rows)] = stats["width_hist"].get(len(rows), 0) + 1
        y, fh = tg.run(rows, C, seq)
        a = 0
        while a < len(drafts) and drafts[a] == y[np_ - 1 + a]:
            a += 1
        new = drafts[:a] + [y[np_ - 1 + a]]
        stats["iters"] += 1
        stats["accepted"] += a
        stats["drafted"] += len(drafts)
        stats["acc_hist"][a] += 1
        for j in range(len(drafts)):
            stats["offered"][j + 1] += 1
            stats["accepted_at"][j + 1] += int(j < a)
        # (slot, gate, accepted) of each offered draft up to and including the first rejected one: calibrates tau
        for j in range(min(a + 1, len(drafts))):
            stats["gate_log"].append([j, round(d_gate[j], 4), int(j < a)])
        C_old = C
        if a == len(drafts):
            tg.adopt()
            C += len(rows)
            seq += rows
            pending = [new[-1]]
        elif rollback:
            tg.advance(np_ + a)
            seq += rows[:np_ + a]
            C += np_ + a
            stats["rolled"] += 1
            pending = [new[-1]]
        else:
            pending = pending + new
        out.extend(new)
        if len(out) >= max_new or any(t in EOS for t in new):
            break
        r0, r1 = np_ - 1, np_ + a
        d_ids, d_gate = dr.run(fh[r0:r1], C_old + r0, new[-1], C_old + r1)
    dt = time.perf_counter() - t0
    for i, t in enumerate(out):
        if t in EOS:
            out = out[:i + 1]
            break
    out = out[:max_new]
    stats.update(prefill_s=prefill_s, decode_s=dt, target_calls=tg.calls - calls0, target_rows=tg.rows - rows0,
                 draft_calls=dr.calls - dcalls0, draft_ms=dr.ms - dms0, advance_ms=tg.adv_ms - ams0,
                 target_host_ms=(tg.t_host - th0) * 1e3, target_run_ms=(tg.t_run - tr0) * 1e3,
                 new_tokens=len(out) - 1)
    return out, stats


# --------------------------------------------------------------------------- prompts
def load_template(path):
    import jinja2

    def raise_exception(msg):
        raise ValueError(msg)

    src = open(path, encoding="utf-8").read()
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)  # HF assistant-mask tags, not jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(src)


def render(tok, tmpl, text, thinking):
    kw = {} if thinking else {"enable_thinking": False}
    s = tmpl.render(messages=[{"role": "user", "content": text}], add_generation_prompt=True, **kw)
    return tok.encode(s, add_special_tokens=False).ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True)
    ap.add_argument("--therock-bin", required=True)
    ap.add_argument("--target", required=True, help="target spec graph (build_target_spec_35b.py)")
    ap.add_argument("--drafter", action="append", default=[], help="NAME=PATH of an MTP step graph (build_mtp_35b.py)")
    ap.add_argument("--block-drafter", action="append", default=[],
                    help="NAME=PATH of a DFlash2 block graph (build_dflash2_35b.py); the target needs dflash_taps")
    ap.add_argument("--advance", default=None, help="state advance graph for :b arms (default text_advance.onnx)")
    ap.add_argument("--arms", default="none")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--no-thinking", action="store_true", help="enable_thinking=False (reasoning effort off)")
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("-n", "--max-new", type=int, default=128)
    ap.add_argument("--slots", type=int, default=2048)
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="timed runs per arm (after the warm-up run)")
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--print-text", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="decode calls on kept bindings / device-resident inputs and features (same graphs and data)")
    ap.add_argument("--engram-gpu", nargs="?", const="engram.onnx", default=None,
                    help="with --fast: engram features from engram.onnx on the GPU (optional path; default: the "
                         "engram.onnx next to the target) instead of the host gather")
    ap.add_argument("--zero-kv", choices=["target", "drafter", "both"], default=None,
                    help="zero the fixed-capacity K/V (and indexer key) buffers at the start of every run")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    global PREFILL_CHUNK
    PREFILL_CHUNK = a.prefill_chunk
    from tokenizers import Tokenizer
    mdir = os.path.dirname(os.path.abspath(a.target))
    tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer.json"))
    tmpl = load_template(os.path.join(mdir, "chat_template.jinja"))
    ort, devs = setup_ep(a.ep_dir, a.therock_bin)
    gpu = Gpu(ort)
    arms = a.arms.split(",")
    dsess = {}
    for spec in a.drafter:
        name, path = spec.split("=", 1)
        dsess[name] = make_session(ort, devs, path)
    adv = None
    if any("b" in arm.split(":")[2:] for arm in arms):
        adv_path = a.advance or os.path.join(mdir, "text_advance.onnx")
        adv = make_session(ort, devs, adv_path)
    t = time.perf_counter()
    tg = Target(make_session(ort, devs, a.target), gpu, a.slots, mdir, adv)
    target_load_s = time.perf_counter() - t
    drafters = {name: Chain(s, gpu, a.slots, tg.emb) for name, s in dsess.items()}
    for spec in a.block_drafter:
        name, path = spec.split("=", 1)
        drafters[name] = Block(make_session(ort, devs, path), gpu, tg.emb, a.slots)
    for name, d in drafters.items():
        assert d.need in tg.out_names, f"target graph has no `{d.need}` output needed by {name}"
        d.zero_kv = a.zero_kv in ("drafter", "both")
    tg.zero_kv = a.zero_kv in ("target", "both")
    if a.fast:
        tables = PosTables(gpu, a.slots)
        eng = None
        if a.engram_gpu and not tg.eng_inline:
            eng = make_session(ort, devs, a.engram_gpu if os.path.isfile(a.engram_gpu)
                               else os.path.join(mdir, "engram.onnx"))
        tg.enable_fast(tables, eng)
        for d in drafters.values():
            d.enable_fast(tables)

    if a.prompt and a.prompt.startswith("@"):
        a.prompt = open(a.prompt[1:], encoding="utf-8").read()
    prompts = ([("prompt", {"question_id": 0, "turns": [a.prompt]})] if a.prompt
               else spec_bench_prompts(a.questions, a.per_task, a.limit))
    results = dict(config=vars(a), target_load_s=target_load_s,
                   env={k: v for k, v in os.environ.items() if k.startswith("HIPDNN")}, prompts=[])

    def run_arm(arm, ids):
        if arm == "none":
            tg.need = None
            return decode_plain(tg, ids, a.max_new)
        name, k, *rest = arm.split(":")
        tau = cap = None
        kmin = 0
        rollback = False
        for r in rest:
            if r == "b":
                assert tg.adv is not None, f"arm {arm}: no advance graph"
                rollback = True
            elif r.startswith("t"):
                tau = float(r[1:])
            elif r.startswith("c"):
                cap = int(r[1:]) if len(r) > 1 else int(k) + 1
            elif r.startswith("m"):
                kmin = int(r[1:])
            else:
                raise ValueError(f"arm {arm}: unknown option {r}")
        d = drafters[name]
        tg.need = d.need
        if isinstance(d, Block):
            return decode_block(tg, d, ids, a.max_new, int(k), tau, cap, kmin, rollback)
        return decode_chain(tg, d, ids, a.max_new, int(k), tau, cap, kmin, rollback)

    for pi, (task, q) in enumerate(prompts):
        ids = render(tok, tmpl, q["turns"][0], not a.no_thinking)
        rec = dict(idx=pi, task=task, question_id=q["question_id"], prompt_len=len(ids), arms={})
        if len(ids) + a.max_new + 16 > a.slots:
            rec["skipped"] = f"prompt_len {len(ids)} + max_new exceeds slots {a.slots}"
            print(f"[{pi}] {task:15s} SKIP prompt_len={len(ids)}", flush=True)
            results["prompts"].append(rec)
            continue
        if not a.no_warm:
            for arm in arms:
                run_arm(arm, ids)
        base = None
        for rep in range(a.repeat):
            for arm in arms:
                toks, st = run_arm(arm, ids)
                st["tok_s"] = st["new_tokens"] / st["decode_s"] if st["decode_s"] > 0 else float("nan")
                if arm == "none" and base is None:
                    base = toks
                st["identical_to_none"] = (toks == base) if base is not None else None
                st["text_head"] = tok.decode(toks[:24])
                st["tokens"] = [int(t) for t in toks]
                rec["arms"].setdefault(arm, []).append(st)
                extra = ""
                if arm != "none":
                    extra = (f" E={st['new_tokens'] / max(1, st['iters']):.2f} acc={st['accepted']}/{st['drafted']}"
                             f" refed={st['refed']} draft_ms/call={st['draft_ms'] / max(1, st['draft_calls']):.2f}")
                    if st["rolled"]:
                        extra += f" rolled={st['rolled']} adv_ms={st['advance_ms'] / st['rolled']:.2f}"
                print(f"[{pi}] r{rep} {task:10s} len={len(ids):4d} {arm:18s} {st['tok_s']:6.2f} tok/s  "
                      f"n={st['new_tokens']} ttft={st['prefill_s'] * 1e3:.0f}ms same={st['identical_to_none']}{extra}",
                      flush=True)
                if a.print_text and rep == 0:
                    print(tok.decode(toks), flush=True)
        results["prompts"].append(rec)
        json.dump(results, open(a.json, "w"), indent=1)

    print("\n== summary (pooled over prompts and repeats: total new tokens / total decode time) ==")
    done = [p for p in results["prompts"] if "skipped" not in p]
    summ = {}
    for arm in arms:
        runs = [r for p in done for r in p["arms"][arm]]
        T = sum(r["decode_s"] for r in runs)
        N = sum(r["new_tokens"] for r in runs)
        summ[arm] = dict(tok_s=N / T, tokens=N, seconds=T, runs=[round(r["tok_s"], 2) for r in runs],
                         mean_ttft_ms=1e3 * sum(r["prefill_s"] for r in runs) / len(runs))
        if arm != "none":
            it = sum(r["iters"] for r in runs)
            summ[arm]["E"] = N / it
            summ[arm]["same"] = sum(bool(r["identical_to_none"]) for r in runs)
            summ[arm]["accepted"] = sum(r["accepted"] for r in runs)
            summ[arm]["drafted"] = sum(r["drafted"] for r in runs)
    for arm in arms:
        sp = summ[arm]["tok_s"] / summ["none"]["tok_s"] if "none" in summ else float("nan")
        summ[arm]["speedup"] = sp
        print(f"{arm:18s} {summ[arm]['tok_s']:6.2f} tok/s  {sp:5.2f}x  runs {summ[arm]['runs']}  "
              f"TTFT {summ[arm]['mean_ttft_ms']:.0f} ms  "
              + (f"E={summ[arm]['E']:.2f} acc={summ[arm]['accepted']}/{summ[arm]['drafted']} "
                 f"same={summ[arm]['same']}/{len(runs)}" if arm != "none" else ""))
    results["summary"] = summ
    json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
