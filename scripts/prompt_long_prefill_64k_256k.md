## Primary Objective: Breakthrough Long-Context Prefill Speed (`64K` → `256K`) for Muse-Glimmer-1.5-30B-NVFP4 on DGX Spark (GB10)

> **MANDATORY RAM RULE:** ALWAYS run `/home/zurih/models/Muse-Glimmer-1.5/stop.sh` and verify `free -h` (~117 GiB free) BEFORE running `zig build native` (the live server holds ~95–104 GiB of the 121 GiB unified RAM), then run `/home/zurih/models/Muse-Glimmer-1.5/start.sh` AFTER the build finishes. Never build while `tensorfold-native` is running.

You are optimizing **long-context prefill (`32K`, `64K`, `128K`, `256K`)** for **`meta-models/Muse-Glimmer-1.5-30B`** (`NVFP4` target + `W4A16_NVFP4` `DFlash-2` drafter, `CONTEXT=1048576` native 1M default, `scripts/chat_template.jinja` active) in **TensorFold** (`TensorFold/`) on a single **NVIDIA DGX Spark GB10** (`sm_121`, 48 SMs, 24 MiB L2, 121 GiB unified LPDDR5X @ ~273 GB/s), served via `./start.sh` on `0.0.0.0:8888`.

### Current Live SparkDash Prefill Baseline (Starting Point)
Measured live on `:8888` (`CONTEXT=1048576`, `v10`):
- **4K** (`4,271` tok): **`4,457.9 tok/s`** (`TTFT 1.07s`)
- **8K** (`8,360` tok): **`4,376.2 tok/s`** (`TTFT 2.02s`)
- **16K** (`16,553` tok): **`4,150.9 tok/s`** (`TTFT 4.10s`)
- **32K** (`32,939` tok): **`3,771.3 tok/s`** (`TTFT 8.84s`)
- **64K** (`65,705` tok): **`3,197.6 tok/s`** (`TTFT 20.65s`)
- **128K** (`131,247` tok): **`2,467.4 tok/s`** (`TTFT 53.28s`)
- **256K** (`262,316` tok): **`1,697.8 tok/s`** (`TTFT 154.56s`)

### Headline Goal & Regression Guards
1. **PRIMARY TARGET:** Maximize **64K, 128K, and 256K uncached prefill tok/s** (and minimize TTFT) — push 64K toward `4,000+ tok/s`, 128K toward `3,400+ tok/s`, and 256K toward `2,500–3,200+ tok/s`!
2. **SECONDARY TARGET:** Also keep/improve `4K`, `8K`, `16K`, and `32K` prefill tok/s.
3. **STRICT REGRESSION GUARDS (DO NOT REGRESS):**
   - Preserve **`T=1.0, top_k=64, top_p=0.95, thinking=on` prose decode** (`C=1 ~38 tok/s`, `C=2 ~62–70 tok/s`, `C=4 ~115–124 tok/s`).
   - Preserve **long-context needle accuracy** at **64K, 128K, and 256K** (needle placed near the beginning of the prompt so it MUST traverse the 13 global NoPE layers — verify exact retrieval, e.g. `GLIMMER-7492-ALPHA`!).
   - Preserve **exact first-token streaming** (`max_tokens=1, stream=true, enable_thinking=false` and `thinking=on`) with `scripts/chat_template.jinja`, greedy math (`25`), tool calling (`get_weather`), `CONTEXT=1048576`, and `0.0.0.0:8888` keyless LAN access.
   - Keep `zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch` clean and up to date (or document exact TensorFold changes cleanly in `handoff_v<N>.md`).

### First-Principles Analysis & Highest-Ceiling Frontiers for 64K–256K Prefill

At 256K, linear per-token work (`~0.225 ms/tok` from 4K) accounts for only `~59s`, while the remaining **`~95.5s` (62% of total 256K TTFT)** is **`O(N^2)` global NoPE prefill attention** across the **13 global layers (`i % 4 == 3`, `32Q / 2KV`, `head_dim=128`)** plus any long-context KV / prompt-cache / page-table overhead.

Profile `64K` and `128K`/`256K` first (`nsys` / per-stage CUDA events) to confirm exact time split, then attack the highest-ceiling bottlenecks:

1. **FP8 (`e4m3`) Tensor Core Global Prefill Attention (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) on `sm_121` (HIGHEST CEILING — `2×–3.5×` global attention speedup!):**
   - Current BF16 `tf_mg_swa_prefill_tc` uses `mma.f32.bf16` (`107.6 TFLOPS` GB10 peak, currently `81.7 TFLOPS` = 76% of BF16 peak — mathematically capped!).
   - GB10 (`sm_121`) FP8 E4M3 Tensor Cores (`m16n8k32`, `f32` accum, or `f16` accum where safe) deliver **`~215–430 TFLOPS`** (`2×–4×` higher compute peak) AND halve KV SMEM/DRAM footprint!
   - Explore:
     - **On-the-fly FP8 E4M3 quantization** of Q/K/V tiles (per-tile or per-head-block `amax` scale, or FP8 E4M3 KV shadow/cache for global layers or online quant during KV load/store) using hardware `cvt.rn.satfinite.e4m3x2.f32` (`sm_121`) + `mma.sync.aligned.m16n8k32` for both `QK^T` and `PV`!
     - **FP16-accum `mma.f16.f16` (`m16n8k16`)** for `PV` (or `QK^T` with per-tile rescale) if GB10 `f16`-accum Tensor Core throughput is `2×` `f32`-accum (microbenchmark `mma.f16.f16` vs `mma.f32.bf16` vs `mma.f32.e4m3` vs `mma.f16.e4m3` on GB10 first!).
     - **Strict accuracy check:** Verify max logit diff / KL and **100% exact needle retrieval at 64K, 128K, and 256K** (plus zero regression on math/code/prose coherence) before keeping any reduced-precision attention path!
2. **16:1 GQA Head-Group Packing in Global Prefill Attention (`16×` KV DRAM & L2 Reuse!):**
   - Muse-Glimmer-1.5 has **32 Q heads sharing only 2 KV heads (`16:1` GQA)**!
   - At 128K–256K, a single layer's KV (`128–256 MiB`) exceeds GB10's `24 MiB` L2 cache by `5–10×`. Launching independent CTAs per Q-head reads those `128–256 MiB` KV pages from LPDDR5X **16× redundantly per KV head**!
   - **Pack multiple/all 16 Q-heads of a KV head into the same CTA** (or CTA-cluster / L2-localized KV-tile schedule) so each paged K/V tile is loaded from DRAM **once per KV head** and reused across all 16 Q-heads (giving `16×` lower KV DRAM bandwidth and `16×` higher arithmetic intensity)!
   - Combine with **online-softmax rescaling + larger `BN` (`64` or `128`) + double-buffered async `cp.async`/TMA KV loads + causal block skipping** (`k_block > q_block_max`).
3. **Eliminating Non-Attention Long-Context Overheads (`64K`–`256K`):**
   - Check if `snapshot.save` / prompt-cache checkpointing, KV page-table indirection, `imprint` / staging, or `DFlash-2` tap absorb adds unexpected seconds at `64K–256K`.
   - Check if larger `BN` / `BM` tiles, persistent CTA scheduling across `2048`-row chunks, or tuning `prompt_rows` specifically for the global attention pass improves `64K–256K` utilization.
   - Check whether paged KV layout (`[pages, layers, 512, 2, 128]`) causes stride/TLB thrashing at 256K (`512` pages × `26 MiB` = `13.3 GiB` active KV!) and whether prefetching page pointers or vectorizing `uint4` / TMA loads eliminates stall cycles.

### Build, Deploy & Verification Sequence (ALWAYS follow exact order)
```bash
/home/zurih/models/Muse-Glimmer-1.5/stop.sh
cd /home/zurih/models/Muse-Glimmer-1.5/TensorFold
PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH" zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=fast
/home/zurih/models/Muse-Glimmer-1.5/start.sh
```
- Benchmark **all 7 SparkDash prefill points (`4K, 8K, 16K, 32K, 64K, 128K, 256K`, uncached, `stream=true, max_tokens=1, enable_thinking=false`)** PLUS **64K/128K/256K needle retrieval accuracy** AND **`scripts/bench_suite.py` decode regression guard (`C=1/C=2/C=4` `T=1.0` prose + sanity)**.
- **Clean Revert Discipline:** Only keep changes that deliver a verified, repeatable win on `64K–256K` prefill with 100% intact long-context accuracy and zero decode regression; revert anything neutral/regressive and document why.
