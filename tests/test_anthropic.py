"""Anthropic Messages API test (what Claude Code / claude-llama uses): text, streaming events, tool_use round trip,
count_tokens, errors."""
import json, sys, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091"
H = {"Content-Type": "application/json", "x-api-key": "sk-no-key-required", "anthropic-version": "2023-06-01"}


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), H)
    try:
        r = urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    if not stream:
        return r.status, json.loads(r.read())
    events, name = [], None
    for line in r:
        line = line.decode().rstrip("\n")
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[6:])))
    return r.status, events


ok = True
c, j = post("/v1/messages?beta=true", {"model": "qwen4-35b-a3b", "max_tokens": 300, "system": [{"type": "text", "text": "Be brief."}],
                                       "messages": [{"role": "user", "content": "What is 12*12? Just the number."}],
                                       "thinking": {"type": "disabled"}})
txt = "".join(b.get("text", "") for b in j.get("content", []))
print("[text]", c, j.get("stop_reason"), repr(txt), j.get("usage"))
ok &= c == 200 and "144" in txt and j["stop_reason"] == "end_turn"

c, ev = post("/v1/messages", {"model": "qwen4-35b-a3b", "max_tokens": 400, "stream": True,
                              "messages": [{"role": "user", "content": [{"type": "text", "text": "Name a primary colour. One word."}]}]},
             stream=True)
names = [n for n, _ in ev]
kinds = [d["content_block"]["type"] for n, d in ev if n == "content_block_start"]
text = "".join(d["delta"].get("text", "") for n, d in ev if n == "content_block_delta")
think = "".join(d["delta"].get("thinking", "") for n, d in ev if n == "content_block_delta")
print("[stream]", c, "events", len(ev), "blocks", kinds, "text", repr(text.strip()), "thinking chars", len(think),
      "stop", [d["delta"]["stop_reason"] for n, d in ev if n == "message_delta"])
ok &= names[0] == "message_start" and names[-1] == "message_stop" and "text" in kinds

tools = [{"name": "read_file", "description": "Read a file from disk",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}]
msgs = [{"role": "user", "content": "Read the file /etc/hostname using the tool, then tell me what it says."}]
c, j = post("/v1/messages", {"model": "x", "max_tokens": 800, "tools": tools, "messages": msgs})
tu = [b for b in j.get("content", []) if b["type"] == "tool_use"]
print("[tool_use]", c, j.get("stop_reason"), [(b["name"], b["input"]) for b in tu], j.get("usage"))
ok &= j.get("stop_reason") == "tool_use" and tu and tu[0]["input"].get("path") == "/etc/hostname"
if tu:
    msgs += [{"role": "assistant", "content": j["content"]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0]["id"], "content": "devbox-42\n"}]}]
    c, j = post("/v1/messages", {"model": "x", "max_tokens": 800, "tools": tools, "messages": msgs})
    txt = "".join(b.get("text", "") for b in j.get("content", []))
    print("[tool_result]", c, j.get("stop_reason"), repr(txt[:120]), "cache_read", j["usage"].get("cache_read_input_tokens"))
    ok &= "devbox-42" in txt

c, j = post("/v1/messages/count_tokens", {"model": "x", "messages": msgs, "tools": tools})
print("[count_tokens]", c, j); ok &= c == 200 and j.get("input_tokens", 0) > 50
c, j = post("/v1/messages", {"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": [
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]})
print("[image]", c, j.get("error", {}).get("message")); ok &= c == 400
print("ALL_OK" if ok else "SOME_FAILED")
