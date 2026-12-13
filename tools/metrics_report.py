#!/usr/bin/env python3
"""Prompt processing and generation speed by context depth, from the server's per-request log.

  metrics_report.py [metrics/requests.jsonl] [--engine genai|mtp] [--since "YYYY-MM-DD HH:MM"]

PP: requests that processed >= 512 prompt tokens, pooled (tokens / seconds), bucketed by prompt length.
TG: generation measured in 64-token windows, bucketed by the context depth at the end of each window.
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("file", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "metrics", "requests.jsonl"))
ap.add_argument("--engine")
ap.add_argument("--since")
a = ap.parse_args()
recs = [json.loads(l) for l in open(a.file) if l.strip()]
if a.engine:
    recs = [r for r in recs if r.get("engine") == a.engine]
if a.since:
    recs = [r for r in recs if r["ts"] >= a.since]
edges = [0, 4096, 16384, 32768, 65536, 131072, 262144, 393216, 524289]
print(f"{len(recs)} requests" + (f", engine {a.engine}" if a.engine else ""))
print(f"{'depth':>13} | {'PP tok/s':>9} {'(reqs)':>6} | {'TG tok/s':>9} {'min':>6} {'max':>6} {'(windows)':>9}")
for lo, hi in zip(edges, edges[1:]):
    pp = [(r["processed"], r["prefill_s"]) for r in recs if lo <= r["prompt_tokens"] < hi and r["processed"] >= 512]
    tg = [w[1] for r in recs for w in r.get("tg_windows", []) if lo <= w[0] < hi]
    if not pp and not tg:
        continue
    pps = f"{sum(n for n, _ in pp) / sum(s for _, s in pp):9.1f} {len(pp):6d}" if pp else f"{'-':>9} {0:6d}"
    tgs = f"{sum(tg) / len(tg):9.2f} {min(tg):6.1f} {max(tg):6.1f} {len(tg):9d}" if tg else f"{'-':>9}"
    print(f"{lo // 1024:>5}k-{hi // 1024:>4}k | {pps} | {tgs}")
mtp = [r["mtp"] for r in recs if r.get("mtp")]
if mtp:
    acc, dr = sum(m["accepted"] for m in mtp), sum(m["drafted"] for m in mtp)
    print(f"MTP drafts accepted: {acc}/{dr} ({100 * acc / max(1, dr):.0f}%)")
