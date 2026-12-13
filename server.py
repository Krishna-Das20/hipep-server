#!/usr/bin/env python3
"""OpenAI-compatible chat server for Qwen4-35B-A3B on AMD HIP EP (ONNX Runtime GenAI), Linux.

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming or not; tools; reasoning_content).
One request runs at a time (others wait). Text only (the vision encoder is not wired up).

Prompt cache: the generator keeps its state between requests.
  - extend: the new prompt starts with every token already in the state -> only the new tokens are processed;
  - rewind: otherwise, if the prompt shares at least the previous prompt minus its last token, rewind to a snapshot
    taken there (HIP EP's hybrid cache can only rewind to 0 or to its one saved snapshot);
  - reset: otherwise process the whole prompt.
The snapshot is taken one token before the end of each prompt, because a rewind does not restore the pending logits.
"""
import argparse, json, os, re, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.nodes
import onnxruntime_genai as og
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as HFTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("HIPEP_MODEL"), help="serve dir made by scripts/setup.sh")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8091)
ap.add_argument("--alias", default="qwen4-35b-a3b")
ap.add_argument("--ctx", type=int, default=0, help="max total tokens (default: genai_config search.max_length)")
ap.add_argument("--no-snapshot", action="store_true", help="skip the per-request snapshot (~0.6 s); no rewind reuse")
ap.add_argument("--engine", default="mtp", choices=["genai", "mtp"],
                help="genai: ORT GenAI generator (sampling, fastest prefill); mtp: AMD MTP speculative decoding (greedy)")
ap.add_argument("--mtp-drafter", default=os.environ.get("HIPEP_DRAFTER"), help="AMD MTP drafter mtp_35b_v64k.onnx")
ap.add_argument("--mtp-k", type=int, default=1, help="drafts per step (1 was fastest on the 780M)")
ap.add_argument("--mtp-tau", type=float, default=0.5, help="draft only when the drafter's probability >= tau")
ap.add_argument("--mtp-target", default="text_spec_eng_np_last.onnx", help="spec target graph in the model dir")
ap.add_argument("--mtp-deep-chunk", type=int, default=16384, help="largest MTP prefill chunk past --mtp-deep-from")
ap.add_argument("--mtp-deep-from", type=int, default=32768, help="context position where MTP prefill switches chunk size")
ap.add_argument("--mtp-draft-window", type=int, default=8192, help="drafter attends to ~the last N prompt tokens (0 = all)")
ap.add_argument("--mtp-draft-full-upto", type=int, default=65536, help="prompts up to this length keep the full-context drafter")
ap.add_argument("--mtp-chunk", type=int, default=4096, help="largest prefill chunk for the MTP engine (power of two)")
ap.add_argument("--no-warmup", action="store_true", help="skip tuning the power-of-two chunk sizes at startup (~2-4 min)")
ap.add_argument("--metrics", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics", "requests.jsonl"),
                help="per-request speed log")
ap.add_argument("--reasoning-effort", default=None, choices=["off", "low", "high", "xhigh"],
                help="default thinking effort when a request sets none (template default: high)")
args = ap.parse_args()
if not args.model:
    ap.error("--model (or HIPEP_MODEL) is required; scripts/run.sh sets it")
if args.engine == "mtp" and not args.mtp_drafter:
    ap.error("--mtp-drafter (or HIPEP_DRAFTER) is required for --engine mtp; scripts/run.sh sets it")

MD = args.model
START = time.time()
CFG = json.load(open(os.path.join(MD, "genai_config.json")))
CTX = args.ctx or CFG["search"]["max_length"]
DEF = {k: CFG["search"].get(k) for k in ("temperature", "top_k", "top_p", "do_sample")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ tokenizer + chat template
hf = HFTokenizer.from_file(os.path.join(MD, "tokenizer.json"))
tcfg = json.load(open(os.path.join(MD, "tokenizer_config.json")))
SPECIAL = {t: hf.token_to_id(t) for t in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|endoftext|>")}


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


class GenerationTag(jinja2.ext.Extension):
    """HF's {% generation %}...{% endgeneration %} (marks assistant tokens for training masks): render the body as is."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(lineno)


jenv = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", GenerationTag])
jenv.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
    x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
jenv.globals["raise_exception"] = _raise
jenv.globals["strftime_now"] = lambda f: time.strftime(f)
TEMPLATE_SRC = open(os.path.join(MD, "chat_template.jinja")).read()
TEMPLATE = jenv.from_string(TEMPLATE_SRC)


def norm_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        c = m.get("content")
        if isinstance(c, list):          # OpenAI content parts: keep the text, refuse images
            parts = []
            for p in c:
                if p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif p.get("type") in ("image_url", "input_image", "image"):
                    raise ValueError("this server is text-only (images are not supported)")
            m["content"] = "".join(parts)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        fn["arguments"] = {"arguments": fn["arguments"]}
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("role") == "assistant" and m.get("reasoning_content") and not m.get("reasoning"):
            m["reasoning"] = m["reasoning_content"]
        out.append(m)
    return out


def render(body):
    kw = dict(body.get("chat_template_kwargs") or {})
    for k in ("enable_thinking", "reasoning_effort", "preserve_thinking"):
        if k in body and k not in kw:
            kw[k] = body[k]
    if "reasoning_effort" not in kw and "enable_thinking" not in kw and args.reasoning_effort:
        kw["reasoning_effort"] = args.reasoning_effort
    if kw.get("reasoning_effort") is not None:   # map OpenAI / pi / Claude names onto the template's off|low|high|xhigh
        kw["reasoning_effort"] = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}.get(
            kw["reasoning_effort"], kw["reasoning_effort"])
        if kw["reasoning_effort"] == "off" and kw.get("enable_thinking"):
            kw.pop("reasoning_effort")
        elif kw["reasoning_effort"] != "off" and kw.get("enable_thinking") is False:
            kw.pop("reasoning_effort")
    return TEMPLATE.render(messages=norm_messages(body["messages"]), tools=body.get("tools") or None,
                           add_generation_prompt=True, bos_token="", eos_token="<|im_end|>", **kw)


def encode(text):
    return hf.encode(text, add_special_tokens=False).ids


class Detok:
    """Incremental detokenizer (special tokens kept as text), waits on partial UTF-8."""

    def __init__(self):
        self.ids, self.prefix, self.read = [], 0, 0

    def add(self, t):
        self.ids.append(t)
        prev = hf.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        new = hf.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if new.endswith("�"):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return new[len(prev):]


# ------------------------------------------------------------------ output parser: reasoning / content / tool calls
TC_RE = re.compile(r"<function=(.*?)>(.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=(.*?)>\r?\n?(.*?)\r?\n?</parameter>", re.S)


def parse_tool_call(text, tools):
    m = TC_RE.search(text)
    if not m:
        return None
    name, inner = m.group(1).strip(), m.group(2)
    schema = {}
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name:
            schema = (f.get("parameters") or {}).get("properties") or {}
    a = {}
    for k, v in PARAM_RE.findall(inner):
        k = k.strip()
        typ = (schema.get(k) or {}).get("type")
        if typ == "string" or (isinstance(typ, list) and typ == ["string"]):
            a[k] = v
            continue
        try:
            a[k] = json.loads(v)
            if typ is None and isinstance(a[k], (int, float)) and not v.strip()[0].isdigit() and v.strip()[0] != "-":
                a[k] = v
        except (json.JSONDecodeError, IndexError):
            a[k] = v
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": json.dumps(a, ensure_ascii=False)}}


class Parser:
    MARK = ("</think>", "<tool_call>", "</tool_call>", "<think>")

    def __init__(self, thinking, tools, stops):
        self.mode = "reasoning" if thinking else "content"
        self.buf, self.tool_buf, self.tools, self.stops = "", "", tools, [s for s in stops if s]
        self.calls, self.content, self.stopped = [], "", False

    def feed(self, text, final=False):
        """Returns a list of ('reasoning'|'content'|'tool', value) events."""
        self.buf += text
        ev = []
        while self.buf and not self.stopped:
            if self.mode == "tool":
                self.tool_buf += self.buf
                self.buf = ""
                i = self.tool_buf.find("</tool_call>")
                if i < 0:
                    if final:            # unterminated call at the end of output: parse what there is
                        tc = parse_tool_call(self.tool_buf + "</function>" * ("</function>" not in self.tool_buf), self.tools)
                        if tc:
                            self.calls.append(tc)
                            ev.append(("tool", tc))
                    break
                self.buf = self.tool_buf[i + len("</tool_call>"):]
                self.tool_buf = self.tool_buf[:i]
                tc = parse_tool_call(self.tool_buf, self.tools)
                if tc:
                    self.calls.append(tc)
                    ev.append(("tool", tc))
                self.tool_buf, self.mode = "", "content"
                continue
            marks = ("</think>", "<think>") if self.mode == "reasoning" else ("<tool_call>", "<think>", "</think>")
            hits = [(self.buf.find(mk), mk) for mk in marks if self.buf.find(mk) >= 0]
            if hits:
                i, mk = min(hits)
                self._emit(ev, self.buf[:i])
                self.buf = self.buf[i + len(mk):]
                if mk == "</think>":
                    self.mode = "content"
                elif mk == "<tool_call>":
                    self.mode = "tool"
                elif mk == "<think>":
                    self.mode = "reasoning"
                continue
            hold = 0 if final else max((len(p) for mk in marks + tuple(self.stops) for p in
                                        (mk[:j] for j in range(1, len(mk))) if self.buf.endswith(p)), default=0)
            self._emit(ev, self.buf[:len(self.buf) - hold])
            self.buf = self.buf[len(self.buf) - hold:]
            break
        return ev

    def _emit(self, ev, s):
        if not s:
            return
        if self.mode == "content":
            if not self.content:
                s = s.lstrip()           # drop the blank lines after </think>
            if not s or (self.calls and not s.strip()):
                return
            for st in self.stops:
                j = (self.content + s).find(st)
                if j >= 0:
                    s = (self.content + s)[len(self.content):j]
                    self.stopped = True
                    break
            self.content += s
            if s:
                ev.append(("content", s))
        else:
            ev.append(("reasoning", s))


# ------------------------------------------------------------------ engines
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_engine import MtpEngine, pow2_split  # noqa: E402

LOCK = threading.Lock()
EOS = {248046, 248044, SPECIAL["<|im_end|>"]}


class GenaiEngine:
    """ONNX Runtime GenAI generator (sampling, the fastest prefill). Prompt cache: extend / rewind to the one snapshot
    hip-ep's hybrid cache allows / reset. Prompts are fed in power-of-two pieces so hip-ep's per-row-count kernel
    tuning happens once per size (warmup) instead of on every new prompt length."""
    name = "genai"

    def __init__(self):
        t = time.time()
        self.model = og.Model(MD)
        log(f"genai engine: model loaded in {time.time() - t:.1f}s")
        self.g, self.key, self.snap = None, None, None

    def key_matches(self, key):
        return self.g is not None and key == self.key

    def _new(self, key):
        self.g = None                                  # free the old state before allocating a new one
        p = og.GeneratorParams(self.model)
        do_sample, temperature, top_k, top_p = key
        o = dict(max_length=CTX, do_sample=do_sample)
        if do_sample:
            o.update(temperature=temperature, top_k=top_k, top_p=top_p)
        p.set_search_options(**o)
        self.g, self.key, self.snap = og.Generator(self.model, p), key, None

    def _append(self, ids):
        for s, n in self._pieces(len(ids)):
            self.g.append_tokens(ids[s:s + n])

    @staticmethod
    def _pieces(n):
        out, s = [], 0
        for k in pow2_split(n):
            out.append((s, k))
            s += k
        return out

    def prefill(self, ids, key):
        how, start = "new", 0
        if not self.key_matches(key):
            self._new(key)
        else:
            seq = [int(x) for x in self.g.get_sequence(0)]
            L, m = 0, min(len(seq), len(ids))
            while L < m and seq[L] == ids[L]:
                L += 1
            if L == len(seq) and len(ids) > L:
                how, start = "extend", L
            elif self.snap is not None and L >= self.snap and len(ids) > self.snap:
                try:
                    self.g.rewind_to(self.snap)
                    how, start = "rewind", self.snap
                except Exception as e:
                    log(f"rewind to {self.snap} failed ({e}); full prefill")
                    how = "reset"
            else:
                how = "reset"
            if how == "reset":
                self.g.rewind_to(0)
                self.snap = None
            if self.g.token_count() != start:
                log(f"state at {self.g.token_count()} tokens, expected {start}; full prefill")
                self._new(key)
                how, start = "new", 0
        new = ids[start:]
        if len(new) >= 2 and not args.no_snapshot:
            self._append(new[:-1])
            self.g.snapshot_state()
            self.snap = self.g.token_count()
            self.g.append_tokens(new[-1:])
        else:
            self._append(new)
        return len(new), how

    def stream(self, max_new, stats):
        for _ in range(max_new):
            self.g.generate_next_token()
            t = int(self.g.get_next_tokens()[0])
            yield [t]
            if t in EOS or self.g.is_done():
                return

    def warmup(self, ids):
        t = time.time()
        n = min(len(ids), 2 * 16384)
        self.prefill(ids[:n], (False, 0.0, 1, 1.0))
        for _ in self.stream(8, {}):
            pass
        self.g.rewind_to(0)
        self.snap = None
        log(f"genai warmup: {n} tokens + 8 decoded in {time.time() - t:.1f}s")


log("loading", MD, "engine", args.engine)
if os.environ.get("HIPEP_SERVER_NO_ENGINE"):      # import for offline tools (prompt rendering only)
    ENGINE = None
elif args.engine == "mtp":
    ENGINE = MtpEngine(MD, CTX, os.path.expanduser(args.mtp_drafter), k=args.mtp_k, tau=args.mtp_tau, log=log,
                       max_chunk=args.mtp_chunk, target=args.mtp_target,
                       deep_chunk=args.mtp_deep_chunk, deep_from=args.mtp_deep_from,
                       draft_window=args.mtp_draft_window, draft_full_upto=args.mtp_draft_full_upto)
else:
    ENGINE = GenaiEngine()


def sampling_key(body):
    temp = body.get("temperature", DEF["temperature"])
    do_sample = bool(DEF["do_sample"]) and temp is not None and float(temp) > 0
    if not do_sample:
        return (False, 0.0, 1, 1.0)
    return (True, float(temp), int(body.get("top_k") or DEF["top_k"] or 0), float(body.get("top_p") or DEF["top_p"] or 1.0))


# ------------------------------------------------------------------ speed tracking (prompt processing and generation vs depth)
METRICS = os.path.expanduser(args.metrics)
os.makedirs(os.path.dirname(METRICS), exist_ok=True)
WINDOW = 64


def record(rec):
    with open(METRICS, "a") as f:
        f.write(json.dumps(rec) + "\n")


def loop_detect(toks, min_span=128, max_period=64, min_reps=4):
    """True when the last tokens are one block repeated (a greedy-decoding loop)."""
    if len(toks) < min_span:
        return False
    for p in range(1, max_period + 1):
        span = max(min_span, p * min_reps)
        if len(toks) < span:
            break
        tail = toks[-span:]
        if all(tail[i] == tail[i - p] for i in range(p, span)):
            return True
    return False


def generate(body, emit):
    """Run one chat request; emit(kind, value) streams events. Returns the final summary dict."""
    prompt = render(body)
    ids = encode(prompt)
    if len(ids) + 1 > CTX:
        raise ValueError(f"prompt is {len(ids)} tokens; the context is {CTX}")
    max_new = body.get("max_completion_tokens") or body.get("max_tokens") or (CTX - len(ids))
    max_new = min(int(max_new), CTX - len(ids) - 1)
    stops = body.get("stop") or []
    stops = [stops] if isinstance(stops, str) else stops
    thinking = prompt.rstrip("\n").endswith("<think>")
    parser = Parser(thinking, body.get("tools"), stops)
    stats = dict(iters=0, accepted=0, drafted=0)
    windows = []
    with LOCK:
        t0 = time.time()
        n_proc, how = ENGINE.prefill(ids, sampling_key(body))
        t1 = time.time()
        det, gen, finish = Detok(), [], "length"
        tw, nw = t1, 0
        for new in ENGINE.stream(max_new, stats):
            stop_now = False
            for t in new:
                gen.append(t)
                if t in EOS:
                    finish, stop_now = "stop", True
                    break
                for kind, v in parser.feed(det.add(t)):
                    emit(kind, v)
                if parser.stopped:
                    finish, stop_now = "stop", True
                    break
            if len(gen) - nw >= WINDOW:
                now = time.time()
                windows.append([len(ids) + len(gen), round((len(gen) - nw) / (now - tw), 2)])
                tw, nw = now, len(gen)
            if stop_now:
                break
            if args.engine == "mtp" and loop_detect(gen):
                log("repetition loop detected; stopping")
                finish = "length"
                break
        for kind, v in parser.feed("", final=True):
            emit(kind, v)
        t2 = time.time()
    if parser.calls:
        finish = "tool_calls"
    n_gen = len(gen)
    pp = n_proc / max(t1 - t0, 1e-9)
    tg = n_gen / max(t2 - t1, 1e-9)
    acc = (f" | mtp accepted {stats['accepted']}/{stats['drafted']} ({n_gen / max(1, stats['iters']):.2f} tok/step)"
           if args.engine == "mtp" else "")
    log(f"prompt {len(ids)} tok ({how}, processed {n_proc} in {t1 - t0:.1f}s = {pp:.1f} tok/s) | "
        f"gen {n_gen} tok in {t2 - t1:.1f}s = {tg:.1f} tok/s | {finish}{acc}")
    record(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), engine=args.engine, prompt_tokens=len(ids), cache=how,
                reused=len(ids) - n_proc, processed=n_proc, prefill_s=round(t1 - t0, 3), pp=round(pp, 2),
                gen_tokens=n_gen, decode_s=round(t2 - t1, 3), tg=round(tg, 2), depth_end=len(ids) + n_gen,
                tg_windows=windows, finish=finish, **({"mtp": stats} if args.engine == "mtp" else {})))
    return dict(finish=finish, calls=parser.calls, prompt_tokens=len(ids), completion_tokens=n_gen,
                timings=dict(cache_mode=how, cache_n=len(ids) - n_proc, prompt_n=n_proc, prompt_ms=round((t1 - t0) * 1e3, 1),
                             prompt_per_second=round(pp, 2), predicted_n=n_gen, predicted_ms=round((t2 - t1) * 1e3, 1),
                             predicted_per_second=round(tg, 2),
                             **({"draft_n": stats["drafted"], "draft_n_accepted": stats["accepted"]}
                                if args.engine == "mtp" else {})))


def depth_summary():
    """Prompt processing and generation speed by context depth, from the metrics log."""
    edges = [0, 4096, 16384, 32768, 65536, 131072, 262144, 393216, 524288]
    rows = []
    try:
        recs = [json.loads(l) for l in open(METRICS) if l.strip()]
    except FileNotFoundError:
        recs = []
    for lo, hi in zip(edges, edges[1:]):
        pp = [(r["processed"], r["prefill_s"]) for r in recs if lo <= r["prompt_tokens"] < hi and r["processed"] >= 512]
        tg = [w[1] for r in recs for w in r.get("tg_windows", []) if lo <= w[0] < hi]
        rows.append({"depth": f"{lo // 1024}k-{hi // 1024}k",
                     "pp_tok_s": round(sum(n for n, _ in pp) / sum(s for _, s in pp), 1) if pp else None, "pp_requests": len(pp),
                     "tg_tok_s": round(sum(tg) / len(tg), 2) if tg else None, "tg_windows": len(tg)})
    return {"engine": args.engine, "metrics_file": METRICS, "by_depth": rows}


# ------------------------------------------------------------------ Anthropic Messages API -> internal chat request
def _text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") in ("image", "document"):
            raise ValueError("this server is text-only (images/documents are not supported)")
    return "\n\n".join(out)


def anthropic_to_chat(body):
    msgs = []
    sysp = body.get("system")
    if sysp:
        msgs.append({"role": "system", "content": _text_of(sysp)})
    for m in body.get("messages") or []:
        role, c = m.get("role"), m.get("content")
        if isinstance(c, str):
            msgs.append({"role": role, "content": c})
            continue
        if role == "system":   # Claude Code sends mid-conversation system messages, as blocks while newest, then as a string
            msgs.append({"role": "system", "content": _text_of(c)})
            continue
        if role == "assistant":
            reasoning, text, calls = [], [], []
            for b in c or []:
                t = b.get("type")
                if t == "thinking":
                    reasoning.append(b.get("thinking", ""))
                elif t == "redacted_thinking":
                    pass
                elif t == "text":
                    text.append(b.get("text", ""))
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
            am = {"role": "assistant", "content": "\n\n".join(text)}
            if reasoning:
                am["reasoning_content"] = "\n\n".join(reasoning)
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)
        else:
            text = []
            for b in c or []:
                t = b.get("type")
                if t == "tool_result":
                    rc = _text_of(b.get("content"))
                    if b.get("is_error"):
                        rc = "Error: " + rc
                    msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": rc})
                elif t == "text":
                    text.append(b.get("text", ""))
                elif t in ("image", "document"):
                    raise ValueError("this server is text-only (images/documents are not supported)")
            if text:
                msgs.append({"role": "user", "content": "\n\n".join(text)})
    out = {"messages": msgs, "max_tokens": body.get("max_tokens")}
    tc = body.get("tool_choice") or {}
    if body.get("tools") and tc.get("type") != "none":
        out["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                          "parameters": t.get("input_schema") or {"type": "object"}}}
                        for t in body["tools"] if t.get("name")]
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is not None:
            out[k] = body[k]
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"]
    th = body.get("thinking") or {}
    if th.get("type") == "disabled":
        out["chat_template_kwargs"] = {"enable_thinking": False}
    elif th.get("type") in ("enabled", "adaptive"):
        out["chat_template_kwargs"] = {"enable_thinking": True}
    eff = (body.get("output_config") or {}).get("effort")
    if eff and th.get("type") != "disabled":
        out["reasoning_effort"] = eff
    return out


STOP_REASON = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


# ------------------------------------------------------------------ HTTP
def usage(res):
    return {"prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
            "total_tokens": res["prompt_tokens"] + res["completion_tokens"]}


def props():
    """llama-server style /props, enough for clients that probe it (pi-llama-cpp's single-server mode)."""
    return {"default_generation_settings": {"n_ctx": CTX, "params": {"temperature": DEF["temperature"], "top_k": DEF["top_k"],
                                                                     "top_p": DEF["top_p"]}},
            "total_slots": 1, "model_alias": args.alias, "model_path": MD, "model_ftype": "int4 RTN g32 (hip-ep)",
            "modalities": {"vision": False, "video": False, "audio": False}, "media_marker": "",
            "endpoint_slots": False, "endpoint_props": True, "endpoint_metrics": False, "ui": False, "ui_settings": {},
            "chat_template": TEMPLATE_SRC, "bos_token": "", "eos_token": "<|im_end|>", "build_info": "hip-ep-server 0.2",
            "chat_template_caps": {"supports_object_arguments": True, "supports_parallel_tool_calls": True,
                                   "supports_preserve_reasoning": True, "supports_string_content": True,
                                   "supports_system_role": True, "supports_tool_calls": True, "supports_tools": True,
                                   "supports_typed_content": False, "supports_reasoning_effort": True,
                                   "reasoning_effort_levels": ["minimal", "low", "medium", "high", "xhigh"]},
            "is_sleeping": False}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _route(self):
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        r = self._route()
        if r in ("/health", "/v1/health"):
            if WARMING.is_set():
                return self._json(503, {"error": {"code": 503, "message": "Loading model (tuning kernels)",
                                                  "type": "unavailable_error"}})
            return self._json(200, {"status": "ok"})
        if r in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [
                {"id": args.alias, "object": "model", "created": int(START), "owned_by": "hip-ep",
                 "meta": {"n_ctx": CTX, "n_ctx_train": CFG["model"].get("context_length")},
                 "architecture": {"input_modalities": ["text"]}}],
                "models": [{"name": args.alias, "model": args.alias, "capabilities": ["completion"]}]})
        if r == "/props":
            return self._json(200, props())
        if r in ("/metrics", "/v1/metrics"):
            return self._json(200, depth_summary())
        if r == "/":
            return self._json(200, {"status": "ok", "model": args.alias})
        self._json(404, {"error": {"message": "not found"}})

    def _read_body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

    def do_POST(self):
        r = self._route()
        try:
            body = self._read_body()
        except json.JSONDecodeError as e:
            return self._json(400, {"error": {"message": f"bad JSON: {e}", "type": "invalid_request_error"}})
        if r in ("/v1/chat/completions", "/chat/completions"):
            return self._openai(body)
        if r in ("/v1/messages", "/messages"):
            return self._anthropic(body)
        if r in ("/v1/messages/count_tokens", "/messages/count_tokens"):
            try:
                return self._json(200, {"input_tokens": len(encode(render(anthropic_to_chat(body))))})
            except Exception as e:
                return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
        if r in ("/tokenize",):
            return self._json(200, {"tokens": encode(body.get("content", ""))})
        self._json(404, {"error": {"message": "not found"}})

    # ---------------- OpenAI chat completions
    def _openai(self, body):
        if not isinstance(body.get("messages"), list):
            return self._json(400, {"error": {"message": "'messages' must be a list", "type": "invalid_request_error"}})
        cid, created, model = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time()), body.get("model") or args.alias
        if body.get("stream"):
            return self._openai_stream(body, cid, created, model)
        parts = {"reasoning": [], "content": []}
        try:
            res = generate(body, lambda k, v: parts[k].append(v) if k in parts else None)
        except (ValueError, jinja2.exceptions.TemplateError, KeyError, TypeError) as e:
            log("bad request:", repr(e))
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except Exception as e:
            log("error:", repr(e))
            return self._json(500, {"error": {"message": repr(e)}})
        msg = {"role": "assistant", "content": "".join(parts["content"]) or (None if res["calls"] else "")}
        if parts["reasoning"]:
            msg["reasoning_content"] = "".join(parts["reasoning"])
        if res["calls"]:
            msg["tool_calls"] = res["calls"]
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                         "choices": [{"index": 0, "message": msg, "finish_reason": res["finish"]}],
                         "usage": usage(res), "timings": res["timings"]})

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _openai_stream(self, body, cid, created, model):
        try:
            render(body)                       # report template errors as a 400 before the stream starts
        except Exception as e:
            log("bad request:", repr(e))
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        self._sse_start()
        ntool = [0]

        def chunk(delta, finish=None, extra=None, choices=True):
            o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else []}
            if extra:
                o.update(extra)
            self.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

        def emit(kind, v):
            if kind == "reasoning":
                chunk({"reasoning_content": v})
            elif kind == "content":
                chunk({"content": v})
            else:
                chunk({"tool_calls": [dict(index=ntool[0], **v)]})
                ntool[0] += 1

        try:
            chunk({"role": "assistant", "content": None})
            res = generate(body, emit)
            if (body.get("stream_options") or {}).get("include_usage"):
                chunk({}, res["finish"], {"timings": res["timings"]})
                chunk(None, extra={"usage": usage(res), "timings": res["timings"]}, choices=False)
            else:
                chunk({}, res["finish"], {"usage": usage(res), "timings": res["timings"]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            log("client disconnected; generation stopped")
        except Exception as e:
            log("error:", repr(e))
            try:
                self.wfile.write(b"data: " + json.dumps({"error": {"message": repr(e)}}).encode() + b"\n\n")
            except Exception:
                pass

    # ---------------- Anthropic messages
    def _anthropic(self, body):
        def err(code, msg, typ="invalid_request_error"):
            return self._json(code, {"type": "error", "error": {"type": typ, "message": msg}})
        try:
            if not isinstance(body.get("messages"), list):
                raise ValueError("'messages' must be a list")
            chat = anthropic_to_chat(body)
            render(chat)
        except Exception as e:
            log("bad request:", repr(e))
            return err(400, str(e))
        mid, model = "msg_" + uuid.uuid4().hex[:24], body.get("model") or args.alias

        if not body.get("stream"):
            blocks, cur = [], {}

            def emit(kind, v):
                if kind == "tool":
                    blocks.append({"type": "tool_use", "id": "toolu_" + v["id"][5:], "name": v["function"]["name"],
                                   "input": json.loads(v["function"]["arguments"])})
                    return
                typ = "thinking" if kind == "reasoning" else "text"
                if blocks and blocks[-1]["type"] == typ:
                    blocks[-1][typ] += v
                else:
                    blocks.append({"type": typ, typ: v, **({"signature": ""} if typ == "thinking" else {})})
            try:
                res = generate(chat, emit)
            except Exception as e:
                log("error:", repr(e))
                return err(500, repr(e), "api_error")
            return self._json(200, {"id": mid, "type": "message", "role": "assistant", "model": model, "content": blocks,
                                    "stop_reason": STOP_REASON.get(res["finish"], "end_turn"), "stop_sequence": None,
                                    "usage": {"input_tokens": res["prompt_tokens"], "output_tokens": res["completion_tokens"],
                                              "cache_read_input_tokens": res["timings"]["cache_n"],
                                              "cache_creation_input_tokens": 0}, "timings": res["timings"]})

        self._sse_start()

        def ev(name, data):
            self.wfile.write(f"event: {name}\ndata: ".encode() + json.dumps(data, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

        st = {"idx": -1, "open": None}

        def close():
            if st["open"] is not None:
                if st["open"] == "thinking":
                    ev("content_block_delta", {"type": "content_block_delta", "index": st["idx"],
                                               "delta": {"type": "signature_delta", "signature": ""}})
                ev("content_block_stop", {"type": "content_block_stop", "index": st["idx"]})
                st["open"] = None

        def emit(kind, v):
            if kind == "tool":
                close()
                st["idx"] += 1
                ev("content_block_start", {"type": "content_block_start", "index": st["idx"],
                                           "content_block": {"type": "tool_use", "id": "toolu_" + v["id"][5:],
                                                             "name": v["function"]["name"], "input": {}}})
                ev("content_block_delta", {"type": "content_block_delta", "index": st["idx"],
                                           "delta": {"type": "input_json_delta", "partial_json": v["function"]["arguments"]}})
                ev("content_block_stop", {"type": "content_block_stop", "index": st["idx"]})
                return
            typ = "thinking" if kind == "reasoning" else "text"
            if st["open"] != typ:
                close()
                st["idx"] += 1
                st["open"] = typ
                ev("content_block_start", {"type": "content_block_start", "index": st["idx"],
                                           "content_block": {"type": typ, typ: "", **({"signature": ""} if typ == "thinking" else {})}})
            ev("content_block_delta", {"type": "content_block_delta", "index": st["idx"],
                                       "delta": {"type": "thinking_delta", "thinking": v} if typ == "thinking"
                                       else {"type": "text_delta", "text": v}})

        try:
            ev("message_start", {"type": "message_start", "message": {
                "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
            ev("ping", {"type": "ping"})
            res = generate(chat, emit)
            close()
            ev("message_delta", {"type": "message_delta",
                                 "delta": {"stop_reason": STOP_REASON.get(res["finish"], "end_turn"), "stop_sequence": None},
                                 "usage": {"input_tokens": res["prompt_tokens"], "output_tokens": res["completion_tokens"],
                                           "cache_read_input_tokens": res["timings"]["cache_n"]}})
            ev("message_stop", {"type": "message_stop"})
        except (BrokenPipeError, ConnectionResetError):
            log("client disconnected; generation stopped")
        except Exception as e:
            log("error:", repr(e))
            try:
                ev("error", {"type": "error", "error": {"type": "api_error", "message": repr(e)}})
            except Exception:
                pass


WARMING = threading.Event()

if __name__ == "__main__":
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    if not args.no_warmup:
        WARMING.set()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        log(f"listening on http://{args.host}:{args.port} during warmup (/health = 503 until it is done)")
        words = ("The quick brown fox jumps over the lazy dog while seventeen engineers debate kernel tuning, "
                 "memory bandwidth, and the price of coffee in 2026. ").split()
        warm = encode(" ".join(words[i % len(words)] + str(i % 97) for i in range(40000)))
        with LOCK:
            ENGINE.warmup(warm)
        WARMING.clear()
    log(f"ready; listening on http://{args.host}:{args.port}  (OpenAI /v1/chat/completions, Anthropic /v1/messages; "
        f"model id '{args.alias}', ctx {CTX})")
    if args.no_warmup:
        srv.serve_forever()
    else:
        threading.Event().wait()
