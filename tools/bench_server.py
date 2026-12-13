"""Benchmark the running server at several context depths, as a client sees it.

For each prompt file: one request (cold for that document: full prefill), max 512 new tokens, temperature 0,
thinking on. Then a follow-up turn on the same conversation (extend: only the new message is processed).
Prints prompt processing / generation speed per depth; the server also logs every request to its metrics file.

Usage: bench_server.py <label> <prompt files...>
"""
import hashlib, json, os, sys, time, urllib.request

URL = os.environ.get("HIPEP_URL", "http://127.0.0.1:8091")
label, files = sys.argv[1], sys.argv[2:]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "metrics", f"bench_{label}.jsonl")
os.makedirs(os.path.dirname(out), exist_ok=True)


def post(body):
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                                                 {"Content-Type": "application/json"}), timeout=7200).read())
    r["_wall"] = time.time() - t
    return r


print(f"== {label}", flush=True)
for f in files:
    doc = open(os.path.expanduser(f)).read()
    msgs = [{"role": "user", "content": doc}]
    for turn in ("doc", "follow-up"):
        r = post({"messages": msgs, "temperature": 0, "max_tokens": 512})
        tm = r["timings"]
        rec = dict(label=label, file=os.path.basename(f), turn=turn, prompt_tokens=r["usage"]["prompt_tokens"],
                   cache=tm["cache_mode"], processed=tm["prompt_n"], prefill_s=round(tm["prompt_ms"] / 1e3, 2),
                   pp=tm["prompt_per_second"], gen=tm["predicted_n"], tg=tm["predicted_per_second"],
                   draft=f"{tm.get('draft_n_accepted', '-')}/{tm.get('draft_n', '-')}", wall=round(r["_wall"], 1),
                   text_sha=hashlib.sha1((r["choices"][0]["message"].get("content") or "").encode()).hexdigest()[:12])
        print(f"  {rec['file']:14s} {turn:9s} prompt {rec['prompt_tokens']:7d} ({rec['cache']:6s} processed {rec['processed']:7d} "
              f"in {rec['prefill_s']:7.1f}s = {rec['pp']:7.1f} tok/s) | gen {rec['gen']:4d} at {rec['tg']:6.2f} tok/s | "
              f"drafts {rec['draft']}", flush=True)
        open(out, "a").write(json.dumps(rec) + "\n")
        m = r["choices"][0]["message"]
        msgs = msgs + [m, {"role": "user", "content": "Thanks. Now list the three most important points as short bullets."}]
print(f"== {label} done", flush=True)
