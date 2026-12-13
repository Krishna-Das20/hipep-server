# AMD speculative-decoding harness: source and changes

The three Python files here come from `scripts/` of [`amd/Qwen4-35B-A3B-MTP-Quark-hip-ep`](https://huggingface.co/amd/Qwen4-35B-A3B-MTP-Quark-hip-ep). They are licensed under the Apache License 2.0 ([LICENSE](LICENSE)); AMD's attribution is in [NOTICE.txt](NOTICE.txt) and [AMD_MODIFICATION.txt](AMD_MODIFICATION.txt).

AMD ships the harness for Windows. The server uses its `Target` (the spec target graph), `Chain` (the MTP drafter) and `PosTables` classes. [linux-and-server.patch](linux-and-server.patch) is the full diff against AMD's files.

- **`spec_bench_fn.py`:** unchanged.
- **`hipep_session.py`:** loads the EP from `libhipgpu.so` on Linux and calls `os.add_dll_directory` only on Windows.
- **`spec_bench_35b.py`:**
  - **Position tables at 512k:** `PosTables` uploads position ids for each call instead of building tables sized to the square of the context length up front. Those tables do not fit in memory at 512k.
  - **Prefetch:** host prefetching of embedding rows is off on Linux, because the page cache handles it.
  - **Last-row graph support:** if the target graph has a `logits_from` input (see `make_last_row_graph.py` in the repository root), `Target` binds it.
    - When the caller sets `last_only`, the lm_head and argmax run only for the last row of a prefill chunk.
    - Decode binds 0, so every row is computed.
    - The `next_logit` output buffer is sized to match.
  - **Windowed drafter:** `Chain.base` stores the drafter's K/V for position `p` at cache index `p - base`. RoPE `position_ids` stay true, and the GQA `seqlens_k` / `total_seq_len` are offset by `base`. With `base = 0` the behavior is unchanged.
  - **Benchmark command line:**
    - `--prompt @file` reads the prompt from a file.
    - A DFlash2 block-drafter arm can run past 2,048 tokens: on long prompts it keeps only the drafter's 2,048-token training window. The server does not use DFlash2.
