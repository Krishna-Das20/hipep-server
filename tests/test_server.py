"""Functional test of the HIP EP server: chat, thinking on/off, streaming, tools round trip, cache modes, errors."""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:8091/v1/chat/completions"


def post(body, stream=False):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    if not stream:
        return r.status, json.loads(r.read())
    chunks = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks.append(json.loads(line[6:]))
    return r.status, chunks


def show(tag, code, j):
    m = j["choices"][0]["message"]
    t = j["timings"]
    print(f"[{tag}] {code} finish={j['choices'][0]['finish_reason']} content={m.get('content')!r:.120} "
          f"reasoning={len(m.get('reasoning_content') or '')}ch tools={[c['function'] for c in m.get('tool_calls') or []]} "
          f"| cache={t['cache_mode']} reused={t['cache_n']} pp={t['prompt_per_second']} tg={t['predicted_per_second']}")
    return m


ok = True
# 1. thinking off, greedy
c, j = post({"messages": [{"role": "user", "content": "What is 17*23? Reply with just the number."}], "temperature": 0,
             "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 20})
m = show("no-think", c, j); ok &= "391" in (m["content"] or "")

# 2. thinking on (default), low effort
c, j = post({"messages": [{"role": "user", "content": "Name the capital of Australia in one word."}], "temperature": 0,
             "reasoning_effort": "low", "max_tokens": 400})
m = show("think", c, j); ok &= "Canberra" in (m["content"] or "") and bool(m.get("reasoning_content"))

# 3. streaming
c, ch = post({"messages": [{"role": "user", "content": "Count from 1 to 5, comma separated."}], "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}, "stream": True, "max_tokens": 30}, stream=True)
ch = [x for x in ch if x.get("choices")] + [x for x in ch if not x.get("choices")]
text = "".join((x["choices"][0]["delta"].get("content") or "") for x in ch if x.get("choices"))
print(f"[stream] {c} chunks={len(ch)} text={text!r} finish={[x["choices"][0]["finish_reason"] for x in ch if x.get("choices")][-1]} timings={ch[-1].get('timings')}")
ok &= "1, 2, 3, 4, 5" in text

# 4. tools round trip + cache extension
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}},
                         "required": ["city"]}}}]
msgs = [{"role": "user", "content": "What's the weather in Paris right now, in C? Use the tool."}]
c, j = post({"messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 600})
m = show("tool-1", c, j)
calls = m.get("tool_calls") or []
ok &= j["choices"][0]["finish_reason"] == "tool_calls" and calls and calls[0]["function"]["name"] == "get_weather"
if calls:
    msgs += [m, {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"temp_c": 14, "sky": "overcast"})}]
    c, j = post({"messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 600})
    m2 = show("tool-2", c, j)
    ok &= "14" in (m2["content"] or "")
    print("   tool-2 cache mode:", j["timings"]["cache_mode"], "(extend or rewind = prompt reuse working)")

# 5. same prompt again (retry): should rewind to the snapshot, not reprocess
c, j = post({"messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 600})
show("retry", c, j); ok &= j["timings"]["cache_mode"] == "rewind"

# 6. bad request
c, j = post({"messages": "nope"})
print("[bad]", c, j.get("error", {}).get("message")); ok &= c == 400
c, j = post({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
print("[image]", c, j.get("error", {}).get("message")); ok &= c == 400
print("ALL_OK" if ok else "SOME_FAILED")
