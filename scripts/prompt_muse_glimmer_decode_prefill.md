## Primary Objective: Maximize Decode (`T=1.0` Prose, Thinking On) AND Prefill Speed for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2

> **MANDATORY RAM RULE:** ALWAYS run `/home/zurih/models/Muse-Glimmer-1.5/stop.sh` BEFORE running `zig build` (the running server holds ~104 GiB of the 121 GiB unified RAM), then run `/home/zurih/models/Muse-Glimmer-1.5/start.sh` AFTER the build finishes. Never build while `tensorfold-native` is running.

You are optimizing **`meta-models/Muse-Glimmer-1.5-30B`** (ModelOpt `MIXED_PRECISION` NVFP4 target + `W4A16_NVFP4` 5-layer `DFlash-2` drafter, `block=16`, `taps={1,13,25,37,49}`) running natively inside **TensorFold** (`TensorFold/`) on a single **NVIDIA DGX Spark GB10** (`sm_121`, 48 SMs, 24 MiB L2, 121 GiB unified LPDDR5X @ ~273 GB/s), served via `./start.sh` on `0.0.0.0:8888`.

### Headline Metrics (Optimize BOTH Decode & Prefill)
1. **Primary Decode Metric:** **Non-greedy PROSE decode tok/s with `temperature=1.0`, `thinking=on`** (checkpoint defaults: `temperature=1.0, top_k=64, top_p=0.95`, reasoning + prose answer), measured across:
   - `C=1` prose (`512` max tokens, averaged across **>= 5 diverse prose prompts/seeds** to control sampling variance)
   - `C=2` and `C=4` concurrent non-greedy prose (`T=1.0`, `thinking=on`)
   - Long-context non-greedy prose (`8K`–`16K` prompt + `T=1.0`, `thinking=on`)
   - Always report **accepted tokens/round**, **acceptance rate (`accepted/drafted`)**, **rounds**, **TTFT**, and **decode tok/s** from `logs/tensorfold.log` / `/metrics`.
   - Keep greedy (`T=0.0`) only as a determinism/correctness sanity check — never trade away `T=1.0, thinking=on` prose speed or sampling exactness.
2. **Primary Prefill Metric:** **Prefill tok/s (uncached prompt compute)** at `2K`, `8K`, and `16K` prompt lengths (including DFlash-2 tap absorb overhead).

### High-Leverage Optimization Frontiers
Explore the entire stack freely (CUDA kernels, TensorFold's `muse_glimmer` family, `dflash`, `cuda_dense`, `lanes`, `qmmf`, `nvfp4` prompt/decode):

1. **DFlash-2 Speculative Decoding at `T=1.0`, `thinking=on` (Biggest Decode Headroom — currently `15.0 tok/s`, `31.2%` acc vs `34–49 tok/s` greedy!):**
   - Investigate why `T=1.0` acceptance is only ~31% and why `drafted/round` is ~1.1–2.7 on `block=16`:
     - **`coupled_verify` / Gumbel-max / lossless multi-token & tree verification** in `TensorFold/zig/src/families/dflash/` & `TensorFold/zig/src/families/muse_glimmer/dflash2.zig` (check `coupled_verify`, `selector.zig`, `top_k=64` / `top_p=0.95` alignment between draft selector and target sampler, and whether `output_multiplier` / `softcap` calibration on DFlash-2 unary logits helps or hurts `T=1.0` acceptance).
     - **Batched / shared-round DFlash-2 (`batched = true`, `lone_only = false` with measured cost table)** for `C=2` and `C=4` concurrent prose!
     - **GPU-side candidate selector walk** (`tf_ink2_df2_walk` vs CPU walk) & eliminating D2H/H2D stalls and host-device syncs in `dflash2.zig` (e.g., fusing `gate|up` projections, CUDA graph capture for the DFlash-2 draft step, faster `W4A16_NVFP4` multi-row GEMM for `M=16`).
     - **Lossless multi-branch / tree speculation** (e.g. SpecInfer / Sequoia / Eagle-2 style residual rejection `max(0, p - q)` across siblings when `T=1.0` prose entropy is high).
2. **Target Decode Path (`13.8 tok/s` raw baseline on `17.75 GiB` weights):**
   - Fuse adjacent elementwise kernels in `TensorFold/zig/kernels/cuda/muse_glimmer.cu` (e.g. `postnorm_add + next layer input rmsnorm`, `q/k/v` fused projection, `gate_proj` + `qkv` fusion, `silu_mul` fusion, `lm_head` + `softcap` epilogue fusion).
   - Check `qmmf` / `W4A16_NVFP4` vs `NVFP4` decode & verify (`M=1..16`) kernel efficiency on `sm_121` (GB10's 48 SMs, 24 MiB L2).
   - Optimize paged SWA decode (`tf_mg_swa_chunk` / `merge`) and global NoPE attention at `8K–32K` context.
3. **Prefill Speed (`~800–860 tok/s` at 7K tokens — huge compute headroom on GB10!):**
   - Profile exact per-op breakdown at `2K`, `8K`, `16K` prefill (`prompt16` NVFP4 GEMM, `W4A16_NVFP4` attention linears `q/k/v/o/gate`, `tf_mg_swa_prefill_8q`, global NoPE prefill attention, `DFlash-2` tap absorb over long prompts).
   - Notice `W4A16_NVFP4` attention linears (`q/k/v/o/gate_proj`) vs `NVFP4` FFN linears: check which GEMM kernel each calls during prefill (`M=2048`) and whether FP4/TC prefill (`prompt16` or Blackwell `mma.sync` / `tcgen05` / tiled BF16/FP4 TC) is underutilized or falling back to slow paths!
   - Optimize `tf_mg_swa_prefill_8q` (tensor-core FlashAttention-2 style `mma.sync.aligned.m16n8k16` SWA kernel instead of scalar dot products!) and skip unnecessary DFlash-2 absorb on prompt prefix rows older than `sliding_window` (`2048`)!

### CRITICAL MEMORY & BUILD RULE (MANDATORY — DO NOT VIOLATE)
`tensorfold-native` reserves ~`104 GiB` of the DGX Spark's `121 GiB` unified RAM for model weights + KV pool, and `zig build native` peaks at `~14–16 GiB` RSS. **Running `zig build` while the server is up WILL exhaust RAM and thrash swap.**
- **ALWAYS stop the running LLM FIRST before ANY `zig build` / compile / link step:**
  ```bash
  /home/zurih/models/Muse-Glimmer-1.5/stop.sh
  ```
- Verify the server is stopped and RAM is free (`free -h`) before running `zig build native`.
- Only run `/home/zurih/models/Muse-Glimmer-1.5/start.sh` **AFTER** the build finishes to benchmark and leave the server running at the end of the round.
- Never run two `zig build` or `nvcc` jobs concurrently while `tensorfold-native` is resident.

### Build, Deploy & Verification Rules
- **Stop -> Build -> Start sequence (ALWAYS follow this exact order):**
  ```bash
  /home/zurih/models/Muse-Glimmer-1.5/stop.sh
  cd /home/zurih/models/Muse-Glimmer-1.5/TensorFold
  PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH" zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=fast
  /home/zurih/models/Muse-Glimmer-1.5/start.sh
  ```
- **Deploy & Verify Live:** `./start.sh` restarts `muse-glimmer-tensorfold.service` on `0.0.0.0:8888` (ready in ~18s). Always leave the server healthy and running on `0.0.0.0:8888` when the round ends.
- **Correctness & Lossless Guarantee:**
  - Preserve **exact `T=1.0, top_k=64, top_p=0.95` target distribution** (no biased rejection sampling or temperature hacking).
  - Verify greedy math (`primes < 100` -> `25`), tool calling (`get_weather` -> `finish_reason: tool_calls`), streaming SSE, and 7K+ needle retrieval (`GLIMMER-7492-ALPHA`), plus coherent `T=1.0, thinking=on` prose output.
  - Keep `0.0.0.0:8888` keyless LAN access working, `CONTEXT=131072`, and `logs/tensorfold.log` clean.
- **Clean Revert Discipline:** Only keep changes that deliver a verified, repeatable improvement on `T=1.0, thinking=on` prose decode and/or prefill without regressing the other; revert anything neutral/regressive and document why.
