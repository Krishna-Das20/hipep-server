# Benchmarks: Qwen4-35B-A3B (Q4) on a Radeon 780M at a 512k context window

This is how hipep-server was chosen and tuned: a comparison of every local inference engine that could run Qwen4-35B-A3B at 4 bits on one laptop, at a 524,288-token context window.

**Machine:** Ryzen 7 8840HS, Radeon 780M (gfx1103 iGPU), 64 GB DDR5 dual channel (59 GiB usable), 48 GiB GTT (`ttm.pages_limit=12582912`), kernel 7.0.0-48, Mesa 26.2.4 RADV, on AC power.
**Model:** Qwen4-35B-A3B at Q4 only. GGUF engines used Unsloth `UD-Q4_K_M` (2 shards; shard 2 is the 11.5 GB per-layer n-gram/PLE table). Strata used its own `q4_lite` package. HIP EP used AMD's `amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32` (int4 RTN, group 32; same 4-bit class).
**Method:** every run used a **524,288-token context window**. The main comparison is one streamed request with a **35,377-token prompt** (fixed seed 777, so every config processes the same text) plus 256 generated tokens, at temperature 0 with thinking on. PP = prompt tokens/s, TG = generated tokens/s, both from the server's own timings. Winners were then re-run with 4k, 128k and 256k-token prompts actually filled.

## Summary

| Goal | Winner | PP tok/s | TG tok/s |
|---|---|---|---|
| **Fastest PP, every depth** | **HIP EP** 0.5.5, int4 RTN g32, `search.chunk_size` 16384 (32768 is +1.6% but needs 42 GiB GTT) | **633** at 35k (654 at 4.8k, 570 at 155k, 513 at 307k) | 26.1 plain |
| **Fastest TG, up to ~150k** | **HIP EP + AMD's MTP drafter**, 1 draft token, confidence ≥ 0.5 (`v64:1:t0.5`) | 465 (harness prefill)* | **34.6** at 35k (35.2 at 4.8k, 26.3 at 155k) |
| **Fastest server, every depth** | **hipep-server** (section 6): MTP, last-row prefill graph, adaptive drafter window | **635** at 35k (642 at 4.8k, 641 at 154k, 585 at 307k) | **36.7** at 35k (37.4, 30.0, **24.5** at 307k) |
| Fastest llama.cpp server | llama.cpp **Vulkan** b13171, b/ub 4096, KV q4_0, MTP n-max 3, p-min 0.5 | 273 (162 at 307k) | 28.2–28.4 (20.7 at 307k) |
| Best PP among llama.cpp builds, short prompts | Lemonade llamacpp-rocm b1405, ub 2048, KV q4_0 | 303–306 | 10.3–10.5 |
| Best Strata | Strata 0.2.28, `STRATA_Q4_PF_I8=2`, `--kv fp16`, `--chunk 2048`, MTP spec 2 | 220.4 | 22.6 |

\* These MTP numbers come from AMD's speculative-decoding harness, whose prefill computes logits for every prompt token (PP 392–489). The HIP EP server fixes that with a last-row prefill graph (section 6). The server's numbers were measured on 2026-12-13 on AC power with the `performance` power profile. The benchmark numbers above them come from the night before, when the power profile was not recorded. The plain engine in the same session as the server did 703 PP / 27.0 TG at 35k, so treat cross-session comparisons as ±10%.

## Depth ladder (512k window, prompt actually filled, seed 900)

| Prompt tokens | Vulkan winner PP | Vulkan winner TG | **HIP EP PP** (chunk 16384) | HIP EP TG plain | **HIP EP TG + MTP** | Strata best PP | Strata best TG |
|---|---|---|---|---|---|---|---|
| 4,812 | 315.1 | 29.0 | **654.3** | 27.7 | **35.2** | 235.7 | 22.6 |
| 35,377 | 273.3 | 28.2 | **632.8** | 26.1 | **34.6** | 220.4 | 22.6 |
| 154,510 | 198.5 | 22.5 | **570.1** | 21.7 | **26.3** | 169.0 | 21.6 |
| 307,256 | 162.1 | **20.7** | **512.8** | 17.8 | 19.6 | 137.6 | 19.3 |

Strata's settings in that ladder: PF_I8=2, KV fp16, MTP spec 2, chunk 1024. Its 35k row is r01, chunk 2048.
Vulkan llama.cpp beats Strata at every depth, by about 15–34% on PP and 7–28% on TG. HIP EP's PP is 2.1–3.2× Vulkan's, and the gap widens with depth: prefilling 307k tokens takes 10 min on HIP EP, 32 min on Vulkan and about 37 min on Strata.
HIP EP's MTP gain shrinks with depth, from +24% to +4%, because the MTP drafter attends over the whole context: one draft call takes 2.7 ms at 4.8k, 4.5 ms at 35k, 11.9 ms at 155k and 21.5 ms at 307k. HIP EP's "TG plain" column is from `model_benchmark`. Its MTP column is from AMD's harness, whose own plain decode was 0.5–1.5 tok/s faster (28.3 / 27.6 / 22.6 / 18.8).

### Lemonade ROCm at depth (KV f16 + MTP n3 p0.5, same prompts)

| Prompt tokens | Lemonade PP | Lemonade TG | vs Vulkan winner |
|---|---|---|---|
| 4,812 | **338.3** | 28.2 | PP +7%, TG −3% |
| 35,377 | 298.3 | 25.9 | PP +9%, TG −8% |
| 154,510 | 167.1 | 16.5 | PP −16%, TG −27% |
| 307,256 | 106.1 | 9.5 | **PP −35%, TG −54%** |

Lemonade's ROCm build wins prompt speed only for short prompts. Its attention cost grows much faster with depth. At 307k tokens, prefill takes 48 min against Vulkan's 32 min, and generation falls below 10 tok/s. **Among the llama.cpp builds, Vulkan b13171 is fastest for both PP and TG over most of the 512k window.**
Two more Lemonade runs: b/ub 4096 + KV f16 + MTP failed to start (out of compute-buffer memory), and MTP n-max 2 gave 298.7 / 24.0, lower TG than n-max 3.

## Per-engine findings

### 1. Strata 0.2.28 (`q4_lite`), tested first with its own model format
46 config runs across 3 phases, plus a 3-depth ladder. Phase 1 used random prompt slices and was noisy. Phases 2 and 3 used a fixed seed, and a repeat of the reference landed within 1%.
- **`STRATA_Q4_PF_I8=2`** (one int8 prefill slice) is the single biggest PP lever: 171 → 206.
- **`--chunk 4096`/`8192`** raises PP to ~228, but lowers TG from 22 to 19 with MTP.
- **No MTP** gives the best Strata PP, **263.6** (pf2 + fp16 + c4096), but TG falls to 18.7.
- **`--kv fp16`** gives a small TG gain. **chunk 2048** is the best balance: 220.4 / 22.6.
- **Hurt:** MOE_TC=0 and PF_I8=0 roughly halve PP. GDN_TC=0 costs 14% PP. Spec 3/4, two-stream and graphs-off all lower TG.
- **Neutral (±1%):** spec1, spec-eager, mtp-vocab 0, FUSED, PF_I8_DIR, TC_TN/DENSE_TN 64, usage-swaps 0, ATTN_EAGER.
- **`--threads` and `--ple-ram` are silently ignored** by the q4_lite engine (`ignored_flag_arity` in `q4_main.cpp`). An apparent "threads 16" gain in phase 1 was prompt noise.
- DFlash2 drafting only ships a Qwen3.8 drafter, and q4_lite has no DFlash flag, so MTP is Strata's only speculation path for this model.

### 2. llama.cpp Vulkan (b13171 prebuilt): fastest llama.cpp server
36 configs, plus a 3-depth ladder.
- **MTP is the TG lever:** 18.9 → 28.4 (+50%). The best depth is n-max 3 with p-min 0.5 (p 0.4 is about equal, and p 0 / 0.7 are a little lower). n-max 4–5 and n-max 1–2 are lower. MTP costs about 6–8% PP.
- **ubatch 2048** is the PP lever: 273 → 299. b/ub 4096 is equal for PP and wins slightly with MTP. ub 512 is slower (248).
- **KV q4_0 is best.** f16 and q8_0 give no PP gain and lower TG with MTP (26.3 / 25.0). q4_1 costs 22% PP. Flash attention on q4_0 KV is effectively disabled on Vulkan (the log warns), with no penalty.
- **Disabling coopmat costs 29% PP.** Leave it on.
- **DFlash, DFlash2 and n-gram speculation** add ≤1 tok/s, far below MTP. MTP + ngram-mod is no better than MTP alone.
- **Neutral (±1%):** PLE table on GPU, lazy off, host buffers, repack, threads 4/8/16, poll, no-mmap, fa auto.
- An older **local build** (b12993, Dec 4) matches on TG with MTP (28.3), but its PP is 25–30% lower (190–211). Upgrading to b13171 is a free PP gain.

### 3. llama.cpp ROCm (upstream b13171 prebuilt)
**About 4× slower PP** (66–73) and TG 13.8 / 21.3 (MTP). `HSA_OVERRIDE_GFX_VERSION=11.0.0` made no difference. This build is not competitive on the 780M.

### 4. Lemonade llamacpp-rocm (b1405 = llama.cpp 13190, gfx110X, Clang 24)
**Best raw PP of any llama.cpp build** (303–306 at ub 2048), so its ROCm kernels are far better than upstream's. But plain generation is slow: about 10.4 tok/s with q4_0 KV, 8.8 with q8_0 and 13.3 with f16. This points at its quantised-KV attention decode path. The gfx1100 override and moving the PLE table to the GPU change nothing. With **KV f16 + MTP** it reaches **298 PP / 25.9 TG**, the best-balanced single config, though still about 2.5 tok/s behind Vulkan on TG.
Lemonade's other backends do not apply here. HRX supports Qwen3-30B on gfx1100/1151 only. halogen, gufo, rocmfpx, ds4, nathanw and halobox are Strix Halo (gfx1151) container backends, and Docker is not installed. The Lemonade server itself is a proxy over `llama-server`, so the numbers above are Lemonade's speed.

### 5. AMD HIP EP 0.5.5 (ONNX Runtime GenAI 0.19 + ORT 1.31, TheRock 10.1 runtime): fastest engine
The Linux package from `ROCm/hip-ep` runs on the 780M (gfx1103) through its `gfx11-generic` kernels. No gfx1103 tuning tables ship, so matmuls tune themselves online on the first request (one warmup run was used everywhere). The model uses 33–38 GiB GTT at a 512k window and 5–9 GiB RAM, and takes 20 s to load.
- **Plain decoding (`model_benchmark`, 11 configs at 35k):** every setting landed at 604–643 PP and 25.3–26.1 TG. The only real lever is the prefill chunk (`search.chunk_size`): 4096 → 604, 8192 (default) → 626, 16384 → 633, 32768 → 643 (but 41.8 GiB GTT, close to the 48 GiB limit). Online GQA/matmul autotune, linear-attention parallelism (`HIPDNN_EP_LA_PARALLEL` 1 or 8), MoE grid factor 2, MoE queue `chunk4` and warm matmul tuning are all within ±0.5%. Graph capture lowered TG to 25.3.
- **Speculative decoding (AMD's `spec_bench_35b.py` harness, patched for Linux).** The drafters are AMD's `Qwen4-35B-A3B-MTP-Quark-hip-ep` and `…-DFlash2-Quark-hip-ep`. Their target weights are byte-identical to the model above, so they share it. Results at 35k:

  | Arm | TG | vs plain (27.6) | Tokens accepted |
  |---|---|---|---|
  | **MTP, 1 draft token, confidence ≥ 0.5** | **34.6** | **+25%** | 108/118 |
  | MTP, 1 draft token, state rollback | 34.0 | +23% | 113/143 |
  | MTP, 2 draft tokens, confidence ≥ 0.5 | 30.1 | +9% | 124/157 |
  | MTP, 2 draft tokens, rollback | 28.2 | +2% | 127/258 |
  | DFlash2, 7-token block, threshold 0.6 | 25.1 | −9% | 111/259 |
  | DFlash2, 3-token block | 20.9 | −24% | 110/435 |
  | DFlash2, 4-token block | 17.2 | −38% | 116/556 |

  DFlash2 is AMD's fastest decoder on Strix Halo (109.5 tok/s there), but here each 11 ms drafter call costs more than the tokens it saves. The 780M has a third of Strix Halo's compute, and this GPU is bound by kernel-launch overhead.
- **Speculative output is the same text as plain decoding:** every arm wrote the same opening. MTP's token stream first differs from plain greedy at token 27, which is the usual fp16 rounding difference when the main model verifies several tokens at once. Every arm's output stays coherent.
- **Linux patches to AMD's harness** (in `third_party/amd_spec/`; AMD ships it for Windows only):
  1. The library is loaded from a `.so` path instead of Windows DLL directories.
  2. The position tables are built per call instead of up front: the up-front tables are sized to the square of the context length and would not fit at 512k.
  3. `--prompt @file` support.
  4. DFlash2 only: its drafter was trained on a 2048-token sliding window, so on a long prompt it now gets only the last ~1.7k context rows, at matching positions. Without this patch the harness refuses any prompt longer than 2048 tokens.
- **No AMD server on Linux**, hence this repository: see section 6.

### 6. hipep-server (this repository, 2026-12-13)
A Python HTTP server around the patched harness classes (MTP engine) and `onnxruntime_genai` (plain engine).
- **APIs:** OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`, both streaming. It also answers llama-server's `/health`, `/props` and `/v1/models` probes, plus `/metrics` and `/tokenize`.
- **Client support:** thinking, `reasoning_effort` and tool calls work.
- **Prompt cache:** a follow-up turn processes only its new tokens: 26 tokens in 0.4–0.7 s at any depth, against minutes for a re-read.
- **Speed tracking:** every request is logged with prefill speed and 64-token generation windows by context depth. `metrics_report.py` and `/metrics` summarize it.

**Speed** (`bench_server.py`: a document, then a follow-up question, 512 generated tokens, greedy). Same session, AC power, `performance` profile:

| Prompt | PP | TG | Follow-up TG | Drafts accepted |
|---|---|---|---|---|
| 4.8k | 642 | 37.4 | 36.6 | 88% |
| 35k | 635 | 36.7 | 35.0 | 91% |
| 154k | 641 | 30.0 | 28.7 | 88% |
| 307k | 585 | 24.5 | 23.4 | 82% |
| 35k, `--engine genai` (plain, no MTP) | 703 | 27.0 | 26.8 | – |

**What it took to get there:**
1. **Kernel tuning is per exact chunk row count, once per process, with no persistent cache.** A cold 35k prompt ran at 163 tok/s against 619 warm, and a new prompt length cost about 16 s.
   - Fix: prompts are fed in power-of-two chunks (16,384 … 1), and startup tunes every size. That takes about 5–6.5 min; `/health` returns 503 until it is done.
   - `HIPDNN_EP_MATMUL_TIER_TUNE=1` does not help.
2. **AMD's spec graph runs the 248k-word lm_head and argmax on every prompt row.** This made prefill slow, made cold tuning 7× slower, and crashed at 8,192 or more rows per call (`top1_last_axis_kernel: invalid configuration argument`).
   - Fix: `make_last_row_graph.py` adds a `logits_from` input, so prefill computes logits for the last row only.
   - `check_last_row.py` shows the result is bit-identical. Prefill is +18–26% faster, and larger chunks work.
3. **Chunk sizes:** up to 4,096 rows below position 32k, which is fastest per row; up to 16,384 rows beyond. The drafter runs in 4,096-row pieces, because its own argmax has the same limit.
4. **Adaptive drafter window.** Timing showed the target alone running at plain-engine speed, while the MTP drafter added 17% to prefill. It also grew the per-token draft cost with depth, because it attends over the whole context.
   - For prompts over 64k, the drafter's K/V now starts about 8k rows before the end of the prompt, with true RoPE positions (`Chain.base` in the patched harness).
   - Same-session A/B, 8k vs 32k window: 33.9 vs 36.7 TG at 35k (acceptance drops from 91% to 79%); a tie at 154k; 24.5 vs 22.5 at 307k.
   - Hence full context up to 64k and the 8k window beyond (`--mtp-draft-window`, `--mtp-draft-full-upto`).
5. **Claude Code sends mid-conversation `system` messages,** as blocks while a message is the newest and as a string afterwards. Rendering them differently broke the cache, so every turn re-read 20–25k tokens (about 45 s). Both forms now render the same way.

**Coding agents** (`coding_test.sh`: build an `Inventory` class with pytest tests, graded by 4 hidden tests):
- **Claude Code via `claude-llama`:** 4 turns, 3.9 min, its own 37 tests and the 4 hidden tests pass. Before fix 5 it took 7 min.
- **pi (`pi-llama-cpp`):** 3 requests, 50 s, its own 29 tests and the 4 hidden tests pass.
- Both work unchanged with the server on port 8080.

**Limits:**
- MTP decoding is greedy only, because the spec graph returns only the argmax. Use `--engine genai` if sampling matters.
- One request runs at a time.
- The first follow-up at a new drafter cache length can stall for about 8 s while a kernel tunes. The metrics log shows this as one slow 64-token window.

### Not run, and why
- **vLLM with ROCm:** not runnable here today; re-checked 2026-12-12.
  - **What does exist:** vLLM main supports gfx1103 (PR #40037, April 2026). AMD publishes gfx1103 PyTorch wheels (ROCm 10.2). The Qwen4 n-gram table can stay in host RAM on ROCm (#57497).
  - **No Qwen4-capable build for this GPU:** AMD's newest prebuilt ROCm vLLM wheel is 0.32.1 (2026-11-19), but Qwen4 needs vLLM main from 2026-12 or later. The only Qwen4 ROCm image (`vllm/vllm-openai-rocm:qwen4`) contains gfx950 (MI350/MI355) kernels only, and Docker is not installed. That leaves a multi-hour source build of main.
  - **No fast 4-bit kernels for this GPU:** RDNA3's tuned 4-bit MoE kernels are compiled for gfx1100 only, and the MXFP4 kernel (#46676) is unmerged. gfx1103 would fall back to the generic Triton path.
  - **Does not fit at 512k:** the smallest vLLM-loadable 4-bit checkpoints (W4A16 AWQ/GPTQ with an FP8 n-gram table) are 45.5 GB, of which 25 GB sits in GPU memory (GTT, which is system RAM here) and 20.5 GB in host RAM. Add the 512k KV cache (no NVFP4 cache on AMD) and vLLM's runtime, and the total exceeds the 59 GiB of RAM. A 4-bit n-gram table for AMD is still a draft PR (#60670).
  - **Disk:** the download needs about 45 GB, against 15 GB free at the time, so the llama.cpp GGUF would have to be deleted first.
  - **Speed:** even on 2× R9700 (RDNA4), vLLM main reaches only 34–40 tok/s for one request (issue #72498), well below llama.cpp on the same cards.
- **PolyStrata:** its `strata-poly` engine is NVIDIA-only. For qwen4exp it ships the same Strata engine tested above.
- **Native llama.cpp HIP builds (hipBLAS / rocWMMA):** the TheRock ROCm 7.13 pip SDK that was installed has no hipblas/rocblas/rocwmma headers, so they could not be built. The Lemonade gfx110X build stands in for a tuned native ROCm build.
- **Ollama 0.40.22:** not run to completion. It wraps an older llama.cpp runner, so it would not beat b13171.

