"""Extract the POST /v1/messages bodies from a `socat -v` capture and show where consecutive requests diverge,
both in the raw request JSON and in the prompt the server renders from it."""
import json, os, re, sys

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
# socat -v: each transfer starts with a header line "> 2026/.. length=N from=.. to=.." (">" = client to server)
parts = re.split(r"\n?([<>]) \d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d+  length=\d+ from=\d+ to=\d+\n", raw)
stream, cur = [], None
for i in range(1, len(parts), 2):
    d, data = parts[i], parts[i + 1]
    data = data.replace("\\r\n", "\n").replace("\\\\", "\\")   # socat -v writes CR as \\r and doubles backslashes
    if d == ">":
        if data.startswith("POST "):
            cur = [data]
            stream.append(cur)
        elif cur is not None:
            cur.append(data)
bodies = []
for req in stream:
    txt = "".join(req)
    body = txt.split("\n\n", 1)[1] if "\n\n" in txt else ""
    try:
        bodies.append(json.loads(body))
    except Exception as e:
        print("unparsed request", len(body), str(e)[:80])
print(len(bodies), "requests parsed")
sys.argv = [sys.argv[0], "--model", os.environ["HIPEP_MODEL"], "--no-warmup", "--engine", "genai"]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ["HIPEP_SERVER_NO_ENGINE"] = "1"
import server  # noqa: E402  (renders only; the engine is not loaded with HIPEP_SERVER_NO_ENGINE)
prev = None
for k, b in enumerate(bodies):
    print(f"--- request {k}: {len(b.get('messages', []))} messages, keys {sorted(b)}")
    print("    thinking", b.get("thinking"), "| output_config", b.get("output_config"), "| system blocks",
          len(b["system"]) if isinstance(b.get("system"), list) else type(b.get("system")).__name__)
    text = server.render(server.anthropic_to_chat(b))
    if prev is not None:
        L = next((i for i, (x, y) in enumerate(zip(prev, text)) if x != y), min(len(prev), len(text)))
        print(f"    rendered prompt: {len(text)} chars, diverges from the previous at char {L} of {len(prev)}")
        print("    previous:", repr(prev[max(0, L - 150):L + 250]))
        print("    this    :", repr(text[max(0, L - 150):L + 250]))
    prev = text
