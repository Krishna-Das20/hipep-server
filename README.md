# hipep-server

An OpenAI- and Anthropic-compatible API server for **Qwen4-35B-A3B on AMD's HIP execution provider** (ONNX Runtime GenAI), on Linux, with **MTP speculative decoding** and a **512k-token context**.

AMD publishes HIP EP and Qwen4 models for it, but no server for Linux. This project is that server. Coding agents and other clients written for OpenAI, Anthropic or llama-server, including Claude Code and pi, can use it without changes.

> Unofficial. Not affiliated with or endorsed by AMD or Alibaba. Tested on one machine only (Radeon 780M, see below).

## Speed

These numbers come from a Ryzen 7 8840HS laptop: Radeon 780M iGPU (gfx1103), 64 GB DDR5, a 512k window, AC power and the `performance` power profile.

| Prompt | Prefill | Generation | Follow-up turn |
|---|---|---|---|
| 4.8k tokens | 642 tok/s | **37.4 tok/s** | 0.4 s, then 36.6 tok/s |
| 35k | 635 tok/s | **36.7 tok/s** | 0.5 s, then 35.0 tok/s |
| 154k | 641 tok/s | **30.0 tok/s** | 0.5 s, then 28.7 tok/s |
| 307k | 585 tok/s | **24.5 tok/s** | 0.5 s, then 23.4 tok/s |

On the same laptop, the fastest llama.cpp setup found (Vulkan b13171 with MTP) does 273 / 28.2 tok/s at 35k and 162 / 20.7 at 307k. Strata does 220 / 22.6 at 35k. Reading a 307k-token prompt takes about 9 minutes here, against about 32 minutes with llama.cpp Vulkan. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every engine and setting that was compared.

Coding agents were tested on a small Python task with pytest, graded by hidden tests ([tests/coding_test.sh](tests/coding_test.sh)):
- **Claude Code** finished in 4 turns and 3.9 minutes, with all tests passing.
- **pi** finished in 50 s, with all tests passing.

## Requirements

- **OS:** Linux x86-64.
- **GPU:** an AMD GPU that hip-ep 0.5.5 supports. Tested only on the 780M (gfx1103), through hip-ep's `gfx11-generic` kernels.
- **GPU memory:** about 42 GiB at a 512k window. On an iGPU this is GTT, which is system RAM, so you need 64 GB of RAM and a raised GTT limit. A 48 GiB limit, for example, is the kernel parameter `ttm.pages_limit=12582912`. For less memory, use a smaller window (`CTX=131072 scripts/setup.sh`).
- **Python 3.14:** hip-ep's ONNX Runtime wheels are built for cp314.
- **Disk:** about 50 GB for the model, the drafter, the hip-ep package and AMD's TheRock runtime.

## Install

```bash
git clone https://github.com/Krishna-Das20/hipep-server && cd hipep-server
scripts/setup.sh                       # installs into ~/hipep; HIPEP_HOME=/path to change it
```

`setup.sh` does the following, and skips any step that is already done:
1. Downloads [hip-ep 0.5.5](https://github.com/ROCm/hip-ep/releases).
2. Downloads AMD's TheRock ROCm runtime 10.1. The default build is `gfx110X-all`; set `THEROCK_FAMILY` for other GPUs.
3. Creates a Python venv.
4. Downloads the model [`amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32`](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32).
5. Downloads the MTP drafter and spec graph from [`amd/Qwen4-35B-A3B-MTP-Quark-hip-ep`](https://huggingface.co/amd/Qwen4-35B-A3B-MTP-Quark-hip-ep).
6. Sets the context window and builds the last-row prefill graph (see "How it is fast").

## Run

```bash
scripts/run.sh                          # http://127.0.0.1:8091, model id "qwen4-35b-a3b", MTP engine
scripts/run.sh --port 8080              # the port llama-server clients look at by default
scripts/run.sh --engine genai           # plain decoding with sampling (temperature/top_p/top_k), no MTP
```

Startup takes 5–7 minutes. The model loads in under a minute, then the server tunes HIP EP's kernels for every prompt chunk size, so that no request has to wait for tuning. `/health` returns 503 until the server is ready.

The server listens on 127.0.0.1 and has **no authentication**. Do not expose it to a network.

### Clients

- **OpenAI-style:** base URL `http://127.0.0.1:8091/v1`, any API key.
- **Anthropic-style, e.g. Claude Code:**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8091 ANTHROPIC_AUTH_TOKEN=local claude --model qwen4-35b-a3b
  ```
- **llama-server clients, e.g. pi with `pi-llama-cpp`:** start the server with `--port 8080`. It answers `/health`, `/props` and `/v1/models` the way llama-server does.

## What it supports

- **OpenAI** `POST /v1/chat/completions`, streamed (SSE) or not. Usage arrives in a final chunk when the client sets `stream_options.include_usage`.
- **Anthropic** `POST /v1/messages`, streamed or not, with thinking, text and tool_use blocks. Also `POST /v1/messages/count_tokens`.
- **Probes:** `GET /health`, `/v1/models` (`meta.n_ctx`), `/props` (llama-server shape), `/metrics`, and `POST /tokenize`.
- **Thinking:**
  - Reasoning comes back separately, as `reasoning_content` (OpenAI) or thinking blocks (Anthropic).
  - `reasoning_effort` (OpenAI) or `output_config.effort` (Anthropic) maps to the template's off / low / high / xhigh levels.
  - Turn thinking off with `chat_template_kwargs.enable_thinking: false`, or with Anthropic's `thinking: {type: disabled}`.
- **Tool calls:** the model's XML tool calls are turned into JSON arguments, typed from each tool's schema.
- **Prompt cache:** the model state stays loaded between requests.
  - An agent's next turn processes only its new tokens: about 0.5 s at any depth.
  - A retry rewinds to a snapshot taken one token before the end of the previous prompt.
  - Any other change re-reads the prompt.
- **Speed log:** every request goes to `metrics/requests.jsonl`, with prefill speed and the generation speed of each 64-token window at its context depth. `python3 tools/metrics_report.py` and `GET /metrics` summarize it per depth bucket. Responses also carry llama-server style `timings`.

**Limits:**
- The MTP engine decodes **greedily only**, because AMD's spec graph returns the argmax rather than logits. Use `--engine genai` when you need sampling. It prefills a little faster (703 tok/s at 35k) but generates at about 27 tok/s.
- One request runs at a time, and others wait.
- Text only: image and document inputs get a 400.
- Kernel tuning happens once per process and is not saved to disk, so every start takes the 5–7 minutes of warmup.

## How it is fast

1. **The prompt is fed in power-of-two chunks, and every chunk size is tuned at startup.** HIP EP tunes its kernels once per process for each exact row count, with no persistent cache. Without this, a cold 35k prompt ran at 163 tok/s instead of 619, and every new prompt length cost about 16 s of tuning.
2. **The last-row prefill graph** ([make_last_row_graph.py](make_last_row_graph.py)).
   - **Problem:** AMD's speculative-decoding graph runs the 248k-word lm_head and argmax on every prompt row. This makes prefill slow, makes cold tuning 7× slower, and crashes at 8,192 or more rows per call.
   - **Fix:** a new `logits_from` input, so prefill computes logits for the last row only.
   - **Result:** the output is bit-identical ([tools/check_last_row.py](tools/check_last_row.py)), prefill is 18–26% faster, and larger chunks now work.
3. **Chunk sizes:** up to 4,096 rows below position 32k, which is the fastest per row, and up to 16,384 rows beyond it.
4. **MTP drafting:** AMD's 1-layer MTP head drafts 1 token per step, and the draft is kept only if its probability is at least 0.5 (`--mtp-k 1 --mtp-tau 0.5`). 82–91% of drafts are accepted.
5. **Adaptive drafter window:**
   - Prompts up to 64k tokens use the drafter's full context.
   - On longer prompts, the drafter attends only to about the last 8k prompt tokens, with true positions. This removes most of its prefill cost and stops its per-token cost from growing with depth.
   - Settings: `--mtp-draft-window`, `--mtp-draft-full-upto`.
6. **Claude Code's mid-conversation `system` messages render identically** whether they arrive as blocks or as a string. Otherwise every turn breaks the prompt cache and re-reads 20k+ tokens.

## Layout

- `server.py`: the HTTP server, chat template, tool and thinking parser, Anthropic adapter and metrics.
- `mtp_engine.py`: the MTP engine (target and drafter state, snapshots, chunked prefill, speculative decode loop).
- `make_last_row_graph.py`: builds `text_spec_eng_np_last.onnx` from AMD's spec graph.
- `scripts/`: `setup.sh`, `run.sh`, `env.sh`.
- `tests/`: OpenAI and Anthropic API tests, and the coding-agent test.
- `tools/`: depth benchmark, metrics report, chunk-size probe, last-row equivalence check, request differ.
- `third_party/amd_spec/`: AMD's speculative-decoding harness, with Linux and server changes (see its `CHANGES.md`).

## License

Apache License 2.0 ([LICENSE](LICENSE)).

`third_party/amd_spec/` contains modified files from AMD's [`amd/Qwen4-35B-A3B-MTP-Quark-hip-ep`](https://huggingface.co/amd/Qwen4-35B-A3B-MTP-Quark-hip-ep), also under Apache 2.0, with AMD's NOTICE.

The model weights are not part of this repository. `setup.sh` downloads them from their publishers under their own licenses. hip-ep is MIT-licensed.
