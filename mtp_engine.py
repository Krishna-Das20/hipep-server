"""MTP speculative-decoding engine for the HIP EP server: AMD's Qwen4-35B-A3B spec target graph + MTP drafter
(the harness classes in third_party/amd_spec/spec_bench_35b.py, Linux-patched), kept alive between requests.

Greedy only: the spec target graph returns the argmax token of each row, not logits.

State between requests
  target: K/V and indexer keys are position-addressed (rewinding is free); the GatedDeltaNet / conv states are
  ping-pong buffers. `seq` = the C tokens the target state holds. A snapshot (host copy of the states) is taken one
  token before the end of every prompt, so a retry / edited last reply rewinds there instead of re-reading everything.
  drafter: position-addressed K/V only. Its rows are recomputed for every token fed; a stale row can only lower
  the acceptance rate, never change the output (every draft is verified by the target).
Prompts are fed in power-of-two chunks (16384, 8192, ..., 1): hip-ep tunes its kernels per row count, so a fixed set
of sizes (tuned once by warmup()) avoids a 2-16 s tuning stall on every new prompt length.
"""
import os
import sys
import time

import numpy as np

SPEC_DIR = os.environ.get("HIPEP_SPEC_DIR",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "amd_spec"))


def pow2_split(n, max_chunk=16384):
    out = [max_chunk] * (n // max_chunk)
    r = n % max_chunk
    b = max_chunk // 2
    while r:
        if r >= b:
            out.append(b)
            r -= b
        b //= 2
    return out


class MtpEngine:
    name = "mtp"

    def __init__(self, model_dir, slots, drafter, k=1, tau=0.5, target="text_spec_eng_np_last.onnx", log=print,
                 max_chunk=4096, deep_chunk=16384, deep_from=32768, draft_window=8192, draft_full_upto=65536):
        sys.path.insert(0, SPEC_DIR)
        import spec_bench_35b as sb
        from hipep_session import Gpu, setup_ep
        self.sb, self.log = sb, log
        ep = os.environ["HIPEP_EP_LIB"]          # hip-ep's lib/ (libhipgpu.so); set by scripts/run.sh
        rock = os.environ["THEROCK_DIST"]        # TheRock ROCm runtime; set by scripts/run.sh
        ort, devs = setup_ep(ep, os.path.join(rock, "bin"))
        gpu = Gpu(ort)
        t = time.time()
        self.tg = sb.Target(sb.make_session(ort, devs, os.path.join(model_dir, target)), gpu, slots, model_dir)
        self.dr = sb.Chain(sb.make_session(ort, devs, drafter), gpu, slots, self.tg.emb)
        tables = sb.PosTables(gpu, slots)
        self.tg.enable_fast(tables)
        self.dr.enable_fast(tables)
        self.tg.need = self.dr.need
        self.slots, self.k, self.tau = slots, k, tau
        self.max_chunk = max_chunk     # 4096: fastest rows/s near the start of the context
        self.deep_chunk, self.deep_from = deep_chunk, deep_from
        self.draft_chunk = 4096
        self.draft_window = draft_window  # drafter sees about the last N prompt rows + all later ones (0 = all) ...
        self.draft_full_upto = draft_full_upto  # ... but only for prompts longer than this (shorter: full context)
        self.prefill_split = [0.0, 0.0]   # seconds in the target and in the drafter during prefill (cumulative)
        self.EOS = set(sb.EOS)
        log(f"mtp engine: target {target} + drafter {os.path.basename(drafter)} loaded in {time.time() - t:.1f}s "
            f"(k={k}, tau={tau}, slots={slots})")
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self):
        self.tg.reset()
        self.dr.base = 0
        self.seq, self.snap = [], None
        self.first = None              # (y0, last_draft, last_pos) after the most recent prefill

    def _snapshot(self):
        st = self.tg.st[self.tg.cur]
        self.snap = (len(self.seq), {n: v.numpy().copy() for n, v in st.items()})

    def _restore(self):
        S, saved = self.snap
        st = self.tg.st[self.tg.cur]
        for n, a in saved.items():
            st[n].update_inplace(a)
        self.seq = self.seq[:S]

    def key_matches(self, key):
        return True                    # greedy only: sampling settings never invalidate the state

    # ------------------------------------------------------------------ prompt
    def _sizes(self, a, b):
        """Power-of-two chunk sizes for ids[a:b]: up to max_chunk rows while shallow (fastest per row), up to
        deep_chunk rows once past deep_from (every chunk re-reads the whole KV, so fewer, larger chunks win)."""
        pos, out = a, []
        while pos < b:
            cap = self.deep_chunk if pos >= self.deep_from else self.max_chunk
            r = min(cap, b - pos)
            s = 1 << (r.bit_length() - 1)
            out.append(s)
            pos += s
        return out

    def _feed(self, ids, a, b, sizes=None):
        """Feed tokens ids[a:b] at positions a.. in power-of-two chunks; drafter rows a..b-1 (row j = token j+1,
        feature j; after row b-1 that is ids[b], or the target's prediction when b is the end of the prompt).
        Returns (y of the last row, last draft tuple)."""
        tg, dr = self.tg, self.dr
        pos, y_last, draft = a, None, None
        for s in (sizes or self._sizes(a, b)):
            chunk = ids[pos:pos + s]
            tg.last_only = s > 16          # host-path prefill chunk: lm_head on its last row only (last-row graph)
            t0 = time.perf_counter()
            y, f = tg.run(chunk, pos, ids)
            tg.last_only = False
            tg.adopt()
            t1 = time.perf_counter()
            nxt = ids[pos + 1:pos + s + 1] if pos + s < len(ids) else ids[pos + 1:pos + s] + [y[-1]]
            if pos + s <= dr.base:         # before the drafter's window: target only
                y_last = y[-1]
                self.prefill_split[0] += t1 - t0
                pos += s
                continue
            for off in range(0, s, self.draft_chunk):   # the drafter's own argmax fails at 8192+ rows per call
                e = min(s, off + self.draft_chunk)
                d_ids, d_prob, d_hid = dr.run(nxt[off:e], f if s <= self.draft_chunk else f[off:e], pos + off)
            draft = (int(d_ids[-1]), float(d_prob[-1]), d_hid[-1:])
            self.prefill_split[0] += t1 - t0
            self.prefill_split[1] += time.perf_counter() - t1
            y_last = y[-1]
            pos += s
        self.seq = ids[:b]
        return y_last, draft

    def prefill(self, ids, key=None):
        """Bring the target state to ids[:-1] (+ snapshot), feed the last token, prepare the first draft.
        Returns (tokens processed, how)."""
        n, C = len(ids), len(self.seq)
        L = 0
        m = min(C, n)
        while L < m and self.seq[L] == ids[L]:
            L += 1
        if L == C and n > C:
            how, start = ("extend" if C else "new"), C
        elif self.snap is not None and L >= self.snap[0] and n > self.snap[0]:
            self._restore()
            how, start = "rewind", self.snap[0]
        else:
            self._reset_state()
            how, start = "reset", 0
        if start == 0 and self.draft_window and n - 1 > self.draft_full_upto:   # fresh state: window at a chunk boundary
            edge, b = n - 1 - self.draft_window, 0
            for sz in self._sizes(0, n - 1):
                if b + sz > edge:
                    break
                b += sz
            self.dr.base = max(0, b) if edge > 0 else 0
        sp0 = list(self.prefill_split)
        if n - 1 > start:
            self._feed(ids, start, n - 1)
        if n - start >= 4096:
            self.log(f"mtp prefill split: target {self.prefill_split[0] - sp0[0]:.1f}s, "
                     f"drafter {self.prefill_split[1] - sp0[1]:.1f}s for {n - 1 - start} tokens")
        if self.snap is None or self.snap[0] != n - 1:
            self._snapshot()                       # the state holds ids[:n-1] here
        y0, draft = self._feed(ids, n - 1, n)
        self.first = (y0, draft, n - 1)
        return n - start, how

    # ------------------------------------------------------------------ decode (port of decode_chain, k drafts, tau)
    def stream(self, max_new, stats):
        """Yields lists of new tokens. State stays consistent whenever the consumer stops."""
        tg, dr, k, tau = self.tg, self.dr, self.k, self.tau
        y0, last_draft, last_pos = self.first
        out = [y0]
        yield [y0]
        if y0 in self.EOS:
            return
        C = len(self.seq)
        pending = [y0]
        while len(out) < max_new:
            drafts = []
            did, dp, dh = last_draft
            pos = last_pos
            while len(drafts) < k:
                if tau is not None and dp < tau:
                    break
                drafts.append(did)
                if len(drafts) == k:
                    break
                ii, pp, hh = dr.run([did], dh, pos + 1)
                pos += 1
                did, dp, dh = int(ii[0]), float(pp[0]), hh[-1:]
            rows = pending + drafts
            np_ = len(pending)
            y, eh = tg.run(rows, C, self.seq)
            a = 0
            while a < len(drafts) and drafts[a] == y[np_ - 1 + a]:
                a += 1
            new = drafts[:a] + [y[np_ - 1 + a]]
            stats["iters"] += 1
            stats["accepted"] += a
            stats["drafted"] += len(drafts)
            C_old = C
            if a == len(drafts):
                tg.adopt()
                C += len(rows)
                self.seq = self.seq + rows
                pending = [new[-1]]
            else:
                pending = pending + new
            out.extend(new)
            yield new
            if len(out) >= max_new or any(t in self.EOS for t in new):
                return
            r0, r1 = np_ - 1, np_ + a
            d_ids, d_prob, d_hid = dr.run([y[r] for r in range(r0, r1)], eh[r0:r1], C_old + r0)
            last_draft = (int(d_ids[-1]), float(d_prob[-1]), d_hid[-1:])
            last_pos = C_old + r1 - 1

    # ------------------------------------------------------------------ warmup
    def warmup(self, ids):
        """Tune every power-of-two chunk size once (16384, 8192, ..., 1 at position 0), then decode a little."""
        t = time.time()
        top = max(self.max_chunk, self.deep_chunk)
        n = min(len(ids), 2 * top)
        sizes = [1 << i for i in range(top.bit_length() - 1, -1, -1)]
        sizes = [x for x in sizes if x <= n - 1]
        self._reset_state()
        self._feed(ids, 0, sum(sizes), sizes)
        self.prefill(ids[:sum(sizes) + 1])
        st = dict(iters=0, accepted=0, drafted=0)
        for _ in self.stream(24, st):
            pass
        self._reset_state()
        self.log(f"mtp warmup: {n} tokens + 24 decoded in {time.time() - t:.1f}s")
