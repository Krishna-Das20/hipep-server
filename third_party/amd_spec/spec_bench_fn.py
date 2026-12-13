"""Spec-Bench harness for Qwen3.8-Flash-Next on hip-ep (Strix Halo iGPU): plain greedy decode vs speculative decoding
with the built-in MTP head, DSpark and DFlash2 (W4A16 drafter graphs from pipeline/flashnext). Target and drafters
run end to end in one process (the target's ~66 GiB of constants plus the drafters fit the 88 GiB GPU budget).

Adapted from pipeline/scripts/spec_bench.py (Nemotron). Flash-Next specifics:
  * embeddings (fp16 embed_tokens) and the hashed n-gram engram features (51 GB fp8 table) are gathered on the host
    from memory-mapped copies of embedding.onnx.data / engram.onnx.data; the engram n-gram state is derived from the
    committed token history
  * QSA attention: KV [1,2,C,256] and indexer keys [1,C,128] are fixed-capacity buffers bound as past and present
    (in-place append, rewinding is free); position_ids [3,1,s], rotary_position_ids = arange(total)
  * GatedDeltaNet conv / recurrent and engram conv states: two GPU copies (ping-pong); a verify call's state is
    adopted only if every row is kept, otherwise the accepted prefix is re-fed in the next call (counted as refed)

Arms (comma separated with --arms):
  none                      plain greedy decode, 1 row per target call
  mtp:<k>[:t<tau>]          MTP head chained up to k drafts; t<tau>: stop when draft prob < tau. tau may be one
                            value or one per draft position, t<tau1>/<tau2>/... (the last one repeats): the first
                            draft is worth verifying at a lower confidence than the later ones, e.g. t0.65/0.85
  dspark:<k>[:t<tau>]       DSpark block drafter, first k slots of one block call; gate = confidence head
  dsparkalt:...             DSpark fed the alternative taps (HC-mean after layers 1, 12, 23, 34, 45)
  dflash2:<k>               DFlash2 block drafter, first k slots
  [:c[<w>]]                 width cap: re-fed rows + drafts <= w (default k+1)
  [:r]                      replay: after a partial accept, run the kept rows at once (an extra target call, not a
                            verify step) so every verify gets k drafts; the acceptance setting of SGLang's rollback
  [:b]                      state rollback (needs the target graph and the advance graph of
                            build_target_rollback.py; --advance, default text_advance.onnx next to the target): after
                            a partial accept the recurrent states are advanced over the kept rows only, by a graph of
                            just the state ops fed the verify call's own per-row inputs; nothing is fed twice, so no
                            width cap is needed (k drafts + 1 row per verify)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hipep_session import Gpu, e4m3_table, load_template, make_session, setup_ep, spec_bench_prompts  # noqa: E402

EOS = {248046, 248044}
H, HC = 2560, 4


# --------------------------------------------------------------------------- host tables
PREFETCH = os.name == "nt"  # --no-engram-prefetch turns it off
_k32 = None


def prefetch_rows(table, rows):
    """Ask Windows to page in all the rows of a memory-mapped table that one target call gathers, at once. A row the
    OS file cache does not hold is a page fault = a disk read, and the 16 engram rows of a target row otherwise fault
    one after another: 4.3 ms per new target row and 33 ms for 7, against 0.6 and 2.7 ms with the prefetch. The
    47.7 GB engram table does not fit the file cache when 96 GB of the 128 GB are dedicated to the GPU, so text that
    was not decoded before pays this (first pass over new prompts: DFlash2 -19% and plain -11% without the prefetch,
    -3% and -2% with it). Rows already cached cost about 0.05 ms per call."""
    global _k32
    if _k32 is None:
        import ctypes
        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _k32.GetCurrentProcess.restype = ctypes.c_void_p
        _k32.PrefetchVirtualMemory.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong]
    nb = np.uint64(table.strides[0])
    a = np.uint64(table.ctypes.data) + np.asarray(rows).astype(np.uint64) * nb
    ent = np.empty((len(a), 2), np.uint64)  # WIN32_MEMORY_RANGE_ENTRY {VirtualAddress, NumberOfBytes}
    ent[:, 0] = a & ~np.uint64(0xFFF)
    ent[:, 1] = ((a + nb + np.uint64(0xFFF)) & ~np.uint64(0xFFF)) - ent[:, 0]
    _k32.PrefetchVirtualMemory(_k32.GetCurrentProcess(), len(a), ent.ctypes.data, 0)  # best effort


class Embed:
    def __init__(self, model_dir):
        self.t = np.memmap(os.path.join(model_dir, "embedding.onnx.data"), np.float16, "r", 65536, (248320, H))
        self.prefetch = PREFETCH

    def __call__(self, ids):
        ids = np.asarray(ids, np.int64)
        if self.prefetch:
            prefetch_rows(self.t, ids)
        return np.asarray(self.t[ids])


class Engram:
    """Host copy of engram.onnx: NGramHashMapping (HF Qwen4ExpTextNGramEmbedding: 2- and 3-gram hashes, 8 heads each,
    reset at EOS 248044) + GatherBlockQuantized of the fp8 e4m3 table [320001536, 160] (per-tensor scale)."""

    def __init__(self, model_dir):
        p = os.path.join(model_dir, "engram.onnx.data")
        b = open(p, "rb").read(292)
        self.scale = float(np.frombuffer(b[0:4], np.float32)[0])
        self.eos = int(np.frombuffer(b[4:12], np.int64)[0])
        self.mult = np.frombuffer(b[12:36], np.int64).copy()
        self.sizes = np.frombuffer(b[36:164], np.int64).copy()
        self.offs = np.frombuffer(b[164:292], np.int64).copy()
        self.t = np.memmap(p, np.uint8, "r", 65536, (320001536, 160))
        self.lut = (e4m3_table() * self.scale).astype(np.float32)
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
        return self.lut[rows].astype(np.float16).reshape(len(ids), 16 * 160)


# --------------------------------------------------------------------------- target
FEATS = ("dspark_taps", "dspark_taps_alt", "dflash_taps", "hc_last")


class Target:
    def __init__(self, ort, sess, gpu, slots, model_dir, adv=None):
        self.sess, self.gpu, self.slots = sess, gpu, slots
        # state rollback: adv = session of text_advance.onnx; its non-state inputs are extra outputs of the target
        self.adv = adv
        self.rb_buf, self.rb_out, self.rb_last = {}, {}, None
        self.adv_calls, self.adv_ms = 0, 0.0
        # per-row inputs of the state ops (extra outputs of a build_target_rollback.py graph): always bound, hip-ep
        # needs a buffer for every output; advance() reads them
        self.rb_shape = {o.name: o.shape for o in sess.get_outputs()
                         if not (o.name in FEATS or o.name in ("next_ids", "next_logit", "logits")
                                 or o.name.startswith("present"))}
        self.rb_names = list(self.rb_shape)
        if adv is not None:
            self.adv_in = [i.name for i in adv.get_inputs() if i.name in self.rb_shape]
            assert self.adv_in, "target graph has none of the advance graph's inputs (build_target_rollback.py)"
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
        self.ple_tok = next(i.name for i in sess.get_inputs() if i.name.endswith(".ple_tokens"))
        self.cur = 0
        self.calls = self.rows = 0

    def reset(self):
        for b in range(2):
            for n, v in self.st[b].items():
                self.st[b][n] = self.gpu.zeros(v.shape(), np.float32 if n.endswith(".recurrent") else np.float16)
        self.cur = 0

    def run(self, ids, pos0, seq):
        """Feed rows `ids` at positions pos0.. (seq: the token sequence, seq[p] = token at position p for p < pos0).
        Returns next-token ids per row and the active drafter's feature rows. State is NOT adopted yet."""
        s, total = len(ids), pos0 + len(ids)
        assert total <= self.slots, (total, self.slots)
        g = self.gpu
        ctx = ([self.engram.eos] * 2 + list(seq[max(0, pos0 - 2):pos0]))[-2:]
        io = self.sess.io_binding()
        io.bind_ortvalue_input("input_ids", g.put(np.asarray([ids], np.int64)))
        io.bind_ortvalue_input("inputs_embeds", g.put(self.emb(ids)[None]))
        io.bind_ortvalue_input("engram_embeddings", g.put(self.engram(ctx, ids)[None]))
        io.bind_ortvalue_input("attention_mask", g.put(np.ones([1, total], np.int64)))
        pos = np.arange(pos0, total, dtype=np.int64)
        io.bind_ortvalue_input("position_ids", g.put(np.broadcast_to(pos, (3, 1, s)).copy()))
        io.bind_ortvalue_input("rotary_position_ids",
                               g.put(np.broadcast_to(np.arange(total, dtype=np.int64), (3, 1, total)).copy()))
        io.bind_ortvalue_input("past_sequence_length", g.put(np.array([pos0], np.int32)))
        needs = [] if not self.need else [self.need] if isinstance(self.need, str) else list(self.need)
        stock = "next_ids" not in self.out_names
        names = ["logits" if stock else "next_ids"] + needs
        for n in names:  # first: get_outputs() follows the binding order
            io.bind_output(n, "cpu")
        io.bind_ortvalue_input(self.ple_tok, g.put(np.asarray([ctx], np.int64)))
        io.bind_ortvalue_output("present" + self.ple_tok[4:], g.empty([1, 2], np.int64))
        for n in self.out_names:
            if n not in names and (n in FEATS or n == "next_logit"):
                shape = [1, s] if n == "next_logit" else [1, s, self.width[n]]
                io.bind_ortvalue_output(n, g.empty(shape, np.float16))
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
            if s <= 16:  # verify widths; prefill chunks are not kept
                self.rb_buf[s] = buf
            for n, v in buf.items():
                io.bind_ortvalue_output(n, v)
            self.rb_last = buf
        self.sess.run_with_iobinding(io)
        vals = io.get_outputs()
        res = {n: vals[i].numpy() for i, n in enumerate(names)}
        self.calls += 1
        self.rows += s
        if os.environ.get("FN_DEBUG_SHAPES"):
            print({n: res[n].shape for n in names})
        y = [int(t) for t in (res["logits"].reshape(-1, 248320).argmax(-1) if stock else res["next_ids"].reshape(-1))]
        if not needs:
            return y, None
        return y, res[self.need][0] if isinstance(self.need, str) else {n: res[n][0] for n in needs}

    def adopt(self):
        self.cur = 1 - self.cur

    def advance(self, keep):
        """After run() (state not adopted): make the states those after the first `keep` rows of that call."""
        t = time.perf_counter()
        g, io = self.gpu, self.adv.io_binding()
        for n in self.adv_in:  # the kept rows are a prefix of the verify call's buffers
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
        for s in range(0, len(ids), chunk):
            y, f = self.run(ids[s:s + chunk], s, ids)
            self.adopt()
            ys += y
            if f is not None:
                fs.append(f)
        return ys, (np.concatenate(fs) if fs else None)


# --------------------------------------------------------------------------- MTP chain
class Chain:
    def __init__(self, sess, gpu, slots, emb):
        self.sess, self.gpu, self.slots, self.emb = sess, gpu, slots, emb
        self.need = "hc_last"
        self.k = gpu.zeros([1, 2, slots, 256], np.float16)
        self.v = gpu.zeros([1, 2, slots, 256], np.float16)
        self.calls, self.ms = 0, 0.0

    def run(self, ids, hidden, pos0):
        """rows: (token ids [m] = the token after each hidden row, hidden [m,10240]) at positions pos0..;
        returns per-row draft id, prob and the HC stream out."""
        t = time.perf_counter()
        m, total = len(ids), pos0 + len(ids)
        assert total <= self.slots
        g = self.gpu
        io = self.sess.io_binding()
        io.bind_ortvalue_input("input_embeds", g.put(self.emb(ids)[None]))
        io.bind_ortvalue_input("hidden_hc", g.put(hidden.reshape(1, m, -1).astype(np.float16)))
        pos = np.arange(pos0, total, dtype=np.int64)
        io.bind_ortvalue_input("position_ids", g.put(np.broadcast_to(pos, (3, 1, m)).copy()))
        io.bind_ortvalue_input("seqlens_k", g.put(np.array([total - 1], np.int32)))
        io.bind_ortvalue_input("total_seq_len", g.put(np.array([total], np.int32)))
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
        for s in range(0, len(ids), chunk):
            r = self.run(ids[s:s + chunk], hidden[s:s + chunk], s)
        return r


# --------------------------------------------------------------------------- DSpark / DFlash2 block drafters
class Block:
    """One call drafts the tokens at anchor_pos + 1 .. anchor_pos + S on top of the accumulated context K/V (which
    holds exactly the positions before the anchor); the greedy lattice walk runs in the graph."""

    def __init__(self, sess, gpu, emb, feat, window=2048):
        import onnx
        self.sess, self.gpu, self.emb, self.need, self.window = sess, gpu, emb, feat, window
        meta = {p.key: p.value for p in onnx.load(sess._model_path, load_external_data=False).metadata_props}
        self.kind, self.B, self.S = meta["kind"], int(meta["block"]), int(meta["slots"])
        self.mask_id = int(meta["mask_token_id"])
        self.mask_row = self.emb([self.mask_id])
        ins = {i.name: i for i in sess.get_inputs()}
        self.kv = [n[len("past_"):] for n in ins if n.startswith("past_")]
        self.kvshape = {n: list(ins["past_" + n].shape) for n in self.kv}
        self.heads = [o.name for o in sess.get_outputs() if not o.name.startswith("present_")]
        self.calls, self.ms = 0, 0.0

    def reset(self):
        self.past = {n: self.gpu.zeros(self._shape(n, 0), np.float16) for n in self.kv}
        self.P = 0

    def _shape(self, n, P):
        s = list(self.kvshape[n])
        s[2] = P
        return s

    def run(self, ctx, ctx_pos0, anchor, anchor_pos):
        t = time.perf_counter()
        g = self.gpu
        c = ctx.shape[0]
        assert ctx_pos0 == self.P and anchor_pos == self.P + c, (ctx_pos0, self.P, c, anchor_pos)
        assert self.P + c + self.B <= self.window, "context beyond the drafter's sliding window"
        io = self.sess.io_binding()
        io.bind_ortvalue_input("ctx_taps", g.put(ctx[None].astype(np.float16)))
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
        self.P += c
        self.calls += 1
        self.ms += (time.perf_counter() - t) * 1e3
        ids = [int(x) for x in r["draft_ids"][0]]
        gate = [float(x) for x in r["conf"][0]] if "conf" in r else [1.0] * len(ids)
        return ids, gate


PREFILL_CHUNK = 256


# --------------------------------------------------------------------------- decode loops
def decode_plain(tg, prompt, max_new):
    tg.reset()
    y, _ = tg.prefill(prompt, PREFILL_CHUNK)
    out = [y[-1]]
    seq = list(prompt) + out
    pos = len(prompt)
    t0 = time.perf_counter()
    calls0 = tg.calls
    while len(out) < max_new and out[-1] not in EOS:
        y, _ = tg.run([out[-1]], pos, seq)
        tg.adopt()
        pos += 1
        out.append(y[0])
        seq.append(y[0])
    dt = time.perf_counter() - t0
    return out, dict(decode_s=dt, target_calls=tg.calls - calls0, iters=tg.calls - calls0, new_tokens=len(out) - 1)


def _accept(stats, drafts, y, np_):
    a = 0
    while a < len(drafts) and drafts[a] == y[np_ - 1 + a]:
        a += 1
    stats["iters"] += 1
    stats["accepted"] += a
    stats["drafted"] += len(drafts)
    stats["acc_hist"][a] += 1
    return a, drafts[:a] + [y[np_ - 1 + a]]


def _finish(out, max_new):
    for i, t in enumerate(out):
        if t in EOS:
            out = out[:i + 1]
            break
    return out[:max_new]


def _stats(k):
    return dict(iters=0, accepted=0, drafted=0, refed=0, replayed=0, rolled=0, acc_hist=[0] * (k + 1), width_hist={})


def _rollback(tg, stats, rows, kept, C, seq):
    """Keep the first `kept` rows of a partially accepted verify: advance the recurrent states over them."""
    tg.advance(kept)
    seq += rows[:kept]
    stats["rolled"] += 1
    return C + kept


def _replay(tg, stats, rows, kept, C, seq):
    """Run the kept rows of a partially accepted verify and adopt the state; returns (C, their features)."""
    _, f = tg.run(rows[:kept], C, seq)
    tg.adopt()
    seq += rows[:kept]
    stats["replayed"] += kept
    return C + kept, f


def decode_chain(tg, dr, prompt, max_new, k, tau, cap=None, replay=False, rollback=False):
    tau = [tau] if isinstance(tau, (int, float)) else tau  # one threshold, or one per draft position
    tg.reset()
    n = len(prompt)
    y, eh = tg.prefill(prompt, PREFILL_CHUNK)
    out = [y[-1]]
    # draft prefill: row j = (token j+1, HC stream after token j), position j
    d_ids, d_prob, d_hid = dr.prefill(prompt[1:] + [out[0]], eh, PREFILL_CHUNK)
    t0 = time.perf_counter()
    calls0, rows0, dcalls0, dms0, ams0 = tg.calls, tg.rows, dr.calls, dr.ms, tg.adv_ms
    C = n
    seq = list(prompt)        # tokens at positions [0, C) (in the target state)
    pending = [out[0]]
    last_draft = (int(d_ids[-1]), float(d_prob[-1]), d_hid[-1:])
    last_pos = n - 1
    stats = _stats(k)
    while len(out) < max_new and out[-1] not in EOS:
        drafts = []
        did, dp, dh = last_draft
        pos = last_pos
        kk = k if cap is None else max(0, min(k, cap - len(pending)))
        while len(drafts) < kk:
            if tau is not None and dp < tau[min(len(drafts), len(tau) - 1)]:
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
        a, new = _accept(stats, drafts, y, np_)
        C_old = C
        if a == len(drafts):
            tg.adopt()
            C += len(rows)
            seq += rows
            pending = [new[-1]]
        elif rollback:
            C = _rollback(tg, stats, rows, np_ + a, C, seq)
            pending = [new[-1]]
        elif replay:
            C, eh = _replay(tg, stats, rows, np_ + a, C, seq)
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
    dt = time.perf_counter() - t0
    out = _finish(out, max_new)
    stats.update(decode_s=dt, target_calls=tg.calls - calls0, target_rows=tg.rows - rows0,
                 draft_calls=dr.calls - dcalls0, draft_ms=dr.ms - dms0, advance_ms=tg.adv_ms - ams0,
                 new_tokens=len(out) - 1)
    return out, stats


def decode_block(tg, dr, prompt, max_new, k, tau, cap=None, replay=False, rollback=False):
    tau = [tau] if isinstance(tau, (int, float)) else tau  # one threshold, or one per draft position
    tg.reset()
    dr.reset()
    n = len(prompt)
    y, fh = tg.prefill(prompt, PREFILL_CHUNK)
    out = [y[-1]]
    d_ids, d_gate = dr.run(fh, 0, out[0], n)
    t0 = time.perf_counter()
    calls0, rows0, dcalls0, dms0, ams0 = tg.calls, tg.rows, dr.calls, dr.ms, tg.adv_ms
    C = n
    seq = list(prompt)
    pending = [out[0]]
    stats = _stats(k)
    while len(out) < max_new and out[-1] not in EOS:
        kk = k if cap is None else max(0, min(k, cap - len(pending)))
        drafts = []
        for j, (d, p) in enumerate(zip(d_ids[:kk], d_gate[:kk])):
            if tau is not None and p < tau[min(j, len(tau) - 1)]:
                break
            drafts.append(d)
        rows = pending + drafts
        np_ = len(pending)
        stats["refed"] += np_ - 1
        stats["width_hist"][len(rows)] = stats["width_hist"].get(len(rows), 0) + 1
        y, fh = tg.run(rows, C, seq)
        a, new = _accept(stats, drafts, y, np_)
        # (gate value, accepted) of each draft up to the first rejection: calibrates tau offline
        stats.setdefault("gate_log", []).extend([round(d_gate[j], 4), int(j < a)] for j in range(min(a + 1, len(drafts))))
        C_old = C
        if a == len(drafts):
            tg.adopt()
            C += len(rows)
            seq += rows
            pending = [new[-1]]
        elif rollback:
            C = _rollback(tg, stats, rows, np_ + a, C, seq)
            pending = [new[-1]]
        elif replay:
            C, fh = _replay(tg, stats, rows, np_ + a, C, seq)
            pending = [new[-1]]
        else:
            pending = pending + new
        out.extend(new)
        if len(out) >= max_new or any(t in EOS for t in new):
            break
        r0, r1 = np_ - 1, np_ + a
        d_ids, d_gate = dr.run(fh[r0:r1], C_old + r0, new[-1], C_old + r1)
    dt = time.perf_counter() - t0
    out = _finish(out, max_new)
    stats.update(decode_s=dt, target_calls=tg.calls - calls0, target_rows=tg.rows - rows0,
                 draft_calls=dr.calls - dcalls0, draft_ms=dr.ms - dms0, advance_ms=tg.adv_ms - ams0,
                 new_tokens=len(out) - 1)
    return out, stats


def render(tok, tmpl, text, thinking):
    s = tmpl.render(messages=[{"role": "user", "content": text}], add_generation_prompt=True,
                    enable_thinking=thinking)
    return tok.encode(s, add_special_tokens=False).ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", required=True)
    ap.add_argument("--therock-bin", required=True)
    ap.add_argument("--target", required=True, help="target spec graph (build_target_spec.py)")
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--dspark", default=None)
    ap.add_argument("--dspark-feat", default="dspark_taps_alt",
                    help="target output feeding DSpark (dspark_taps_alt: layers 1, 12, 23, 34, 45 = the checkpoint's "
                         "target_layer_ids)")
    ap.add_argument("--dflash2", default=None)
    ap.add_argument("--advance", default=None, help="state advance graph (build_target_rollback.py) for the :b arms "
                                                    "(default: text_advance.onnx next to --target)")
    ap.add_argument("--arms", default="none")
    ap.add_argument("--questions", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--thinking", action="store_true", help="chat template enable_thinking=True")
    ap.add_argument("--tasks", default=None, help="comma-separated categories to sample (default: Spec-Bench's)")
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("-n", "--max-new", type=int, default=128)
    ap.add_argument("--slots", type=int, default=2048)
    ap.add_argument("--no-warm", action="store_true")
    ap.add_argument("--target-first", action="store_true", help="create the target session before the drafters' "
                                                                 "(the old order; slows the drafters when the GPU has "
                                                                 "64 GB of dedicated memory)")
    ap.add_argument("--prefill-chunk", type=int, default=256)
    ap.add_argument("--no-engram-prefetch", action="store_true",
                    help="do not page in the engram / embedding rows of a call with one PrefetchVirtualMemory "
                         "(Windows); only changes the speed on text whose rows are not in the file cache, i.e. with "
                         "--no-warm")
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
    used = {arm.split(":")[0] for arm in arms}
    # Drafter sessions first: with 64 GB of dedicated GPU memory the target's ~66 GiB of constants fill it, and a
    # drafter created after them lands in shared memory, where its memory-bound kernels run about 2x slower (DFlash2
    # call 6.1 -> 13 ms, MTP step 3.3 -> 4.0 ms). With 96 GB dedicated the order does not matter.
    sess = {}
    if not a.target_first:
        for kind, path in (("mtp", a.mtp), ("dspark", a.dspark), ("dflash2", a.dflash2)):
            if used & ({kind, "dsparkalt"} if kind == "dspark" else {kind}):
                sess[kind] = make_session(ort, devs, path)
    adv = None
    if any("b" in arm.split(":")[2:] for arm in arms):
        adv_path = a.advance or os.path.join(mdir, "text_advance.onnx")
        assert os.path.exists(adv_path), f"the :b arms need the state advance graph ({adv_path} not found)"
        adv = make_session(ort, devs, adv_path)
    tg = Target(ort, make_session(ort, devs, a.target), gpu, a.slots, mdir, adv)
    if a.no_engram_prefetch:
        tg.emb.prefetch = tg.engram.prefetch = False
    sess = {k: sess.get(k) or make_session(ort, devs, p) for k, p in (("mtp", a.mtp), ("dspark", a.dspark),
                                                                       ("dflash2", a.dflash2))
            if used & ({k, "dsparkalt"} if k == "dspark" else {k})}
    drafters = {}
    if "mtp" in sess:
        drafters["mtp"] = Chain(sess["mtp"], gpu, a.slots, tg.emb)
    if "dspark" in sess:
        drafters["dspark"] = Block(sess["dspark"], gpu, tg.emb, a.dspark_feat)
        drafters["dsparkalt"] = Block(sess["dspark"], gpu, tg.emb, "dspark_taps_alt")
    if "dflash2" in sess:
        drafters["dflash2"] = Block(sess["dflash2"], gpu, tg.emb, "dflash_taps")
    for name, d in drafters.items():
        assert d.need in tg.out_names, f"target graph has no `{d.need}` output needed by {name}"

    prompts = ([("prompt", {"question_id": 0, "turns": [a.prompt]})] if a.prompt
               else spec_bench_prompts(a.questions, a.per_task, a.limit, a.tasks.split(",") if a.tasks else None))
    results = dict(config=vars(a), env={k: v for k, v in os.environ.items() if k.startswith("HIPDNN")}, prompts=[])

    def run_arm(arm, ids):
        if arm == "none":
            tg.need = None
            return decode_plain(tg, ids, a.max_new)
        kind, k, *rest = arm.split(":")
        tau = cap = None
        replay = rollback = False
        for r in rest:
            if r.startswith("t"):
                tau = [float(x) for x in r[1:].split("/")]
            elif r.startswith("c"):
                cap = int(r[1:]) if len(r) > 1 else int(k) + 1
            elif r == "r":
                replay = True
            elif r == "b":
                assert tg.adv is not None, f"arm {arm}: --advance not given"
                rollback = True
            else:
                raise ValueError(f"arm {arm}: unknown option {r}")
        d = drafters[kind]
        tg.need = d.need
        if kind == "mtp":
            return decode_chain(tg, d, ids, a.max_new, int(k), tau, cap, replay, rollback)
        return decode_block(tg, d, ids, a.max_new, int(k), tau, cap, replay, rollback)

    for pi, (task, q) in enumerate(prompts):
        if pi < a.skip:
            continue
        ids = render(tok, tmpl, q["turns"][0], a.thinking)
        rec = dict(task=task, question_id=q["question_id"], prompt_len=len(ids), arms={})
        if len(ids) + a.max_new + 16 > a.slots:
            rec["skipped"] = f"prompt_len {len(ids)} + max_new exceeds slots {a.slots}"
            print(f"[{pi}] {task:15s} SKIP prompt_len={len(ids)}", flush=True)
            results["prompts"].append(rec)
            continue
        if not a.no_warm:
            for arm in arms:
                run_arm(arm, ids)
        base = None
        for arm in arms:
            toks, st = run_arm(arm, ids)
            st["tok_s"] = st["new_tokens"] / st["decode_s"]
            if arm == "none":
                base = toks
            st["identical_to_none"] = (toks == base) if base is not None else None
            st["text_head"] = tok.decode(toks[:24])
            st["tokens"] = [int(t) for t in toks]
            rec["arms"][arm] = st
            extra = ""
            if arm != "none":
                extra = (f" E={st['new_tokens'] / max(1, st['iters']):.2f} acc={st['accepted']}/{st['drafted']}"
                         f" refed={st['refed']} draft_ms/call={st['draft_ms'] / max(1, st['draft_calls']):.2f}")
                if st["rolled"]:
                    extra += f" rolled={st['rolled']} adv_ms={st['advance_ms'] / st['rolled']:.2f}"
            print(f"[{pi}] {task:15s} len={len(ids):4d} {arm:18s} {st['tok_s']:6.2f} tok/s  n={st['new_tokens']}"
                  f" same={st['identical_to_none']}{extra}", flush=True)
            if a.prompt:
                print(tok.decode(toks), flush=True)
        results["prompts"].append(rec)
        json.dump(results, open(a.json, "w"), indent=1)

    print("\n== summary (pooled over prompts) ==")
    done = [p for p in results["prompts"] if "skipped" not in p]
    summ = {}
    for arm in arms:
        T = sum(p["arms"][arm]["decode_s"] for p in done)
        N = sum(p["arms"][arm]["new_tokens"] for p in done)
        summ[arm] = dict(tok_s=N / T, tokens=N, seconds=T)
        if arm != "none":
            it = sum(p["arms"][arm]["iters"] for p in done)
            summ[arm]["E"] = N / it
            summ[arm]["same"] = sum(bool(p["arms"][arm]["identical_to_none"]) for p in done)
    for arm in arms:
        sp = summ[arm]["tok_s"] / summ["none"]["tok_s"] if "none" in summ else float("nan")
        summ[arm]["speedup"] = sp
        print(f"{arm:18s} {summ[arm]['tok_s']:6.2f} tok/s  {sp:5.2f}x  "
              + (f"E={summ[arm]['E']:.2f} same={summ[arm]['same']}/{len(done)}" if arm != "none" else ""))
    results["summary"] = summ
    json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
