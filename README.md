<h1 align="center">Muse-Glimmer-1.5-30B NVFP4 on One DGX Spark</h1>

<p align="center">
  <img src=".github/hero.webp" alt="Muse Glimmer 1.5 on DGX Spark" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **Muse-Glimmer-1.5-30B** (official Blackwell ModelOpt `NVFP4` `MIXED_PRECISION` checkpoint + `W4A16_NVFP4` **DFlash-2** speculative drafter) on a **single NVIDIA DGX Spark (GB10, `sm_121`)** through an OpenAI & Anthropic-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`tensorfold-native`) with our native `muse_glimmer_nvfp4` CUDA family, lossless 63-node coupled Gumbel-max DFlash-2 tree speculation, dynamic FP8 E4M3 paged KV cache, and GB10 optimization patch ([`zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch`](zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch)).

- **API:** OpenAI-compatible & Anthropic Messages at `http://<spark>:8888/v1` (native **image & video multimodal input** up to **50 images/request**, thinking/reasoning split via `reasoning_effort` `low`/`medium`/`high`/`xhigh`, native `<atem:function_calls>` tool calling, SSE streaming, prefix prompt caching, keyless LAN access by default or optional API key lock).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`7436b454`, Zig `0.17.0`, `sm_121`) + native `muse_glimmer_nvfp4` CUDA kernels (`0` warnings, `0` spills on hot decode/prefill kernels) & `W4A16_NVFP4` DFlash-2 drafter (`528`-node CUDA decode graph, `128`-slot graph cache).
- **1× DGX Spark (GB10):** `18.0 GiB` checkpoint weights on disk (`16.2 GiB` target + `1.7 GiB` drafter), **split sliding-window KV rings + per-32-element dynamic FP8 E4M3 paged KV cache** (`3.45 MiB`/page across the 13 full-attention layers + fixed 12-page rings for the 39 sliding layers — **`7.5×` smaller** than full BF16), **full native `1M` (`1,048,576`)** default context, **`8`** concurrent streams (`PARALLEL=8`), `55.28 GiB` paged KV pool (**`16,392` pages / `8.39M` KV tokens — enough for all 8 simultaneous 1M streams**) + `16.0 GiB` async prompt cache (`14336 MiB` pre-warmed at boot), ready in **`~32s`**.
- **One command:** `./start.sh` auto-downloads missing checkpoints, prepares the engine (Docker or native `systemd --user`), and starts cleanly; `./start.sh restart` restarts; `./stop.sh` stops cleanly and frees GPU memory.

---

## Performance (1× DGX Spark · Official SparkDash)

Measured on a **single NVIDIA DGX Spark** (`meta-models/Muse-Glimmer-1.5-30B`, NVFP4 + DFlash-2, `CONTEXT=1048576`):

### Decode — SparkDash Prose (`temp 1`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **52.9** | **52.9** | `72 ms` |
| **×2** | **88.9** | **49.8** | `238 ms` |
| **×3** | **126.2** | **46.4** | `184 ms` |
| **×4** | **153.9** | **42.9** | `231 ms` |

### Prefill — SparkDash (`4K → 256K`)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **4K** | `4,268` | **4,996.4** | `976 ms` |
| **8K** | `8,364` | **4,637.9** | `1.92 s` |
| **16K** | `16,552` | **4,359.6** | `3.91 s` |
| **32K** | `32,940` | **3,939.8** | `8.47 s` |
| **64K** | `65,709` | **3,355.1** | `19.69 s` |
| **128K** | `131,241` | **2,617.1** | `50.24 s` |
| **256K** | `262,315` | **1,828.0** | `143.57 s` |

---

## Architecture & GB10 Optimizations

All changes ship as a clean, reproducible patch onto pinned upstream `ashhart/TensorFold @ 7436b454` ([`zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch`](zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch)):

- **Exact Muse-Glimmer-1.5 Architecture:** 52 dense layers (`H=6656`, `I=19968` SwiGLU, `32Q/2KV` `head_dim=128`, `V=202048` untied), 3:1 `sliding_attention` (`window=2048`, NEOX RoPE `theta=500000`) / `full_attention` (NoPE), scaleless RMSNorm on `W4A16_NVFP4` `embed_tokens` (raw for DFlash-2), 4 Centered RMSNorms/layer (`eps=1e-5` pre / `eps=1e-8` post), weightless FP32 QK-RMSNorm (`q * 3.87`), sigmoid attention output gate, and `20.0 * tanh((logits * 0.19611613513818404) / 20.0)` logit softcap.
- **Native CUDA Vision & Video Tower (`VISION=1`, up to 50 images/request):** Full 50-layer `muse_glimmer_vision` ViT (`H=1536`, `16` heads, `head_dim=96`, 3:1 `32×32` window/full attention, `use_ij_pos_encoding` bilinear 2D pos embedding, 1-indexed 2D RoPE, 2×2 channel-major pixel shuffle, `vision_adapter` + `vision_projection` + weightless `perception_emb_norm`) supporting both default `MXFP8`/`NVFP4` and `DERISKED` `BF16` vision weights alongside DFlash-2, with lazy per-request feature buffers (zero idle VRAM overhead across 64 concurrent streams).
- **Lossless 63-Node Coupled Gumbel-Max DFlash-2 Speculation:** Native `W4A16_NVFP4` 5-layer DFlash-2 drafter over post-layer taps `{1, 13, 25, 37, 49}` (`block=16`), GPU-resident tree selector (`tf_mg_df2_select_tree`, device-resident codebooks, `~8.5 ms` hold), batched multi-stream drafting (`C=1..4`), symmetric flat-bucket tile snapping (`TF_MG_BUCKET_SNAP=1`), and Tensor Core shared-KV tree attention (`tf_mg_tree_attn_tc`).
- **Split Sliding-Window Rings + Per-32-Element Dynamic FP8 E4M3 Paged KV Cache (`TF_MG_KV_FP8=1`):** Keeps the 39 sliding-window layers (`window=2048`) in fixed per-slot 12-page ring buffers (`124 MiB`/slot) and pages only the 13 full-attention layers (`3.45 MiB`/page, **`4.0×` smaller** than storing all 52 layers), while packing each K/V row into 16-byte-aligned `272 B`/plane (`256 B` FP8 E4M3 + `16 B` `__half` per-32-element scales vs `512 B` BF16, another **`1.88×`** reduction). Together, a single DGX Spark holds **`16,392` pages = `8.39M` KV tokens** (`55.28 GiB`, enough for **all 8 concurrent 1M streams simultaneously** with `~21.7 GiB` RAM free), with hardware Blackwell `cvt.rn.f16x2.e4m3x2` dequantization, zero observed DFlash-2 acceptance drop, and automatic compatibility with KV compaction and compact async prompt-cache snapshots (`TF_MG_KV_FP8=0` restores uncompressed BF16 KV).
- **GB10 (`sm_121`) Hardware-Roofline Decode & Prefill Kernels:** Hardware `cvt.rn.f16x2.e2m1x2` FP4→FP16 decode (`M=1..64`, `M=32` 8-warp `BN=128`, `M=64` 3-CTA/SM), fused QK-norm/RoPE/paged-KV & sigmoid gate (`528`-node CUDA graph, ~97–99% of physical LPDDR5X bandwidth), Programmatic Dependent Launch (`TF_QMMF_PDL=1`), **race-free `NOBAR_UNR6` TMA NVFP4 prefill GEMMs hitting 80–82% of GB10's `430.4 TF` FP4 peak** (`SwiGLU 353.6 TF`, `Down 341.0 TF`, `QKVG 329.4 TF`, `O_proj 306.0 TF`), **BF16 FlashAttention-2 prefill** using pre-swizzled 16 KiB blocks, 4-stage `W8` single-bulk TMA with 0 inner `__syncthreads()`, GQA-swizzled L2 sharing, and `2304`-row wave-aligned balanced chunking, and stream-ordered async prompt-cache mempool (`cuMemAllocAsync`) with `14336 MiB` startup pre-warming (`TF_MEMPOOL_WARM_MIB=14336`).

---

## Requirements

- **One NVIDIA DGX Spark** (`NVIDIA GB10`, `sm_121`, 128 GB unified memory) running Ubuntu Linux (`aarch64`).
- **Docker with NVIDIA Container Toolkit** (for default container runtime via `zig/Dockerfile`), or **CUDA 13.0+ (`nvcc`) & Zig `0.17.0`** for host-native builds (`RUNTIME=native`).
- **Local NVMe storage:** `~18 GiB` for the two checkpoints (`16.2 GiB` target NVFP4 + `1.7 GiB` DFlash-2 drafter), downloaded automatically by `./start.sh` from Hugging Face on first run (uses `hf` / `huggingface-cli` / `huggingface_hub` if installed, or falls back to a built-in resumable `python3` + `curl` downloader with zero extra packages required).

---

## Quick Start & Common Operations

```bash
git clone https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark.git
cd Muse-Glimmer-1.5-DGX-Spark

./start.sh                                         # prepare (auto-download + build) and start on :8888
./start.sh status                                  # show runtime status and /health
./start.sh logs                                    # stream live server logs
./start.sh restart                                 # restart the server cleanly
./stop.sh                                          # stop server and free GPU memory

# Dry run / runtime & checkpoint selection
DRY_RUN=1 ./start.sh                               # print launch command without starting
DERISKED=1 ./start.sh restart                      # use Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4
VISION=0 ./start.sh restart                        # disable vision tower (text-only; saves ~1.6 GiB)
VISION_URLS=1 ./start.sh restart                   # allow remote https:// image/video URLs
RUNTIME=docker ./start.sh                          # force Docker container (zig/Dockerfile)
RUNTIME=native ./start.sh                          # force host-native systemd --user service
DRAFTS=0 ./start.sh restart                        # run base model without DFlash-2

# Benchmark suite (C=1/C=2/C=4 T=1.0 prose + 2K/8K/16K prefill + sanity checks)
python3 scripts/bench_suite.py
```

Example OpenAI-compatible request:

```bash
curl -s http://<spark-ip>:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Muse-Glimmer-1.5",
    "messages": [{"role": "user", "content": "Explain Blackwell NVFP4 quantization concisely."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "reasoning_effort": "medium",
    "max_tokens": 512
  }'
```

---

## Vision & Multimodal (Up to 50 Images)

Native multimodal vision is **enabled by default (`VISION=1`)** alongside DFlash-2 speculative decoding and native `1M` context:

- **Up to 50 images per request** (`VISION_MAX_IMAGES=50`, configurable up to `64`).
- **`65,536` visual tokens per request** (`VISION_IMAGE_TOKENS=65536`), dynamically shared across images in the request (up to `4,096` tokens for high-res single/few-image prompts, or `~1,310` tokens per image across a full 50-image batch).
- **Large batch payload headroom:** `VISION_MAX_IMAGE_BYTES=67108864` (`64 MiB`/image, `128 MiB` total encoded bytes per request) so multi-image base64 requests do not hit the default `20 MiB` cap.
- **Image formats:** PNG, JPEG, WebP, GIF (single frame), BMP, and TIFF via `data:image/...;base64,...` data URLs out of the box (Docker includes `libturbojpeg` + `libwebp7`; for host-native JPEG decoding run `sudo apt-get install -y libturbojpeg`; set `VISION_URLS=1` to also enable fetching public `https://` image/video URLs).
- **Video support:** Native temporal-2 video preprocessing and `2×2` spatial pooling (`VISION_VIDEO_TOKENS=32768`, requires `libtfvideo.so` on the host/container).
- **Zero idle KV overhead:** Per-request image feature buffers are allocated lazily on demand and freed immediately after prompt prefill finishes, preserving the full 8-stream / `8.39M`-token FP8 KV pool.

Example multimodal request (`image_url` data URL):

```bash
IMG_B64=$(base64 -w0 photo.jpg)
curl -s http://<spark-ip>:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"Muse-Glimmer-1.5\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/jpeg;base64,$IMG_B64\"}},
        {\"type\": \"text\", \"text\": \"Describe this image concisely.\"}
      ]
    }],
    \"temperature\": 1.0,
    \"reasoning_effort\": \"low\",
    \"max_tokens\": 256
  }"
```

To run text-only and reclaim `~1.6 GiB` (default) or `~3.6 GiB` (`DERISKED=1`) of vision weights:

```bash
VISION=0 ./start.sh restart
```

---

## DERISKED-NVFP4 Guide (`DERISKED=1`)

By default (`DERISKED=0`), `./start.sh` serves the official pure-NVFP4 checkpoint ([`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)) for maximum decode/prefill throughput. You can optionally switch to [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4) by setting `DERISKED=1` — a ModelOpt `MIXED_PRECISION` variant that keeps sensitive layers at higher precision (`BF16` embeddings/`lm_head` and `FP8` attention) while keeping the MLP in `NVFP4`:

| Component | Default (`DERISKED=0`) | DERISKED (`DERISKED=1`) |
| --- | --- | --- |
| **Hugging Face Repo** | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4` |
| **Local Directory** | `~/models/hf/Muse-Glimmer-1.5-30B-NVFP4` | `~/models/hf/Muse-Glimmer-1.5-30B-DERISKED-NVFP4` |
| **`embed_tokens` & `lm_head`** | `W4A16_NVFP4` | `BF16` |
| **`self_attn` (`q/k/v/gate/o_proj`)** | `NVFP4` | Static `FP8 E4M3` |
| **`mlp` (`gate/up/down_proj`)** | `NVFP4` (`mlp_mma4`) | `NVFP4` (`mlp_mma4`) |
| **Vision Tower (50-layer ViT)** | `MXFP8` attn/fc2 + `NVFP4` fc1 + `BF16` proj | Pure `BF16` |
| **DFlash-2 Drafter** | `Muse-Glimmer-1.5-30B-NVFP4-assistant` | Same (`Muse-Glimmer-1.5-30B-NVFP4-assistant`) |
| **Disk Size (target + drafter)** | `~18.0 GiB` (`16.2` + `1.7 GiB`) | `~25.3 GiB` (`23.6` + `1.7 GiB`) |

### Switching to DERISKED

1. **One-command switch** (auto-downloads the `23.6 GiB` checkpoint on first run and restarts `:8888`):

```bash
DERISKED=1 ./start.sh restart
```

2. **Preview without downloading or restarting:**

```bash
DRY_RUN=1 DERISKED=1 ./start.sh
```

3. **Make `DERISKED=1` persistent** across restarts via `scripts/local.sh`:

```bash
cp -n scripts/local.sh.example scripts/local.sh
echo 'DERISKED=1' >> scripts/local.sh
./start.sh restart
```

4. **Switch back to the default checkpoint** anytime:

```bash
DERISKED=0 ./start.sh restart
```

*(If you added `DERISKED=1` to `scripts/local.sh`, remove or comment it out there as well.)*

### Model Name & API Requests

When `DERISKED=1`, the server automatically advertises:

- **Primary model ID:** `Muse-Glimmer-1.5-DERISKED` (add optional comma-separated `ALIASES` if you want extra model IDs listed in `/v1/models`)

```bash
curl -s http://<spark-ip>:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Muse-Glimmer-1.5-DERISKED",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 1.0,
    "reasoning_effort": "medium",
    "max_tokens": 512
  }'
```

To keep existing clients pointing at the original model name without changing client configs, override `SERVED_NAME`:

```bash
DERISKED=1 SERVED_NAME=Muse-Glimmer-1.5 ./start.sh restart
```

### Trade-offs & Notes

- **Engine execution:** `DERISKED=1` runs natively in `muse_glimmer_nvfp4` with the same `W4A16_NVFP4` DFlash-2 drafter and `TF_MG_KV_FP8=1` paged KV cache (`embed=bf16, head=bf16, attn=fp8, mlp=fp4, mlp_mma4=true`).
- **Memory & speed:** Target weights use `~5 GiB` more unified RAM than default (still leaving ample FP8 KV pool capacity for native `1M` context on a 128 GB DGX Spark). Because `embed_tokens`/`lm_head` run in `BF16` and `self_attn` runs in `FP8` (while MLP keeps full hardware `NVFP4` decode/prefill), throughput is lower than the default pure-NVFP4 numbers above in exchange for higher precision on embeddings, attention, and output logits.

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh) (copy [`scripts/local.sh.example`](scripts/local.sh.example) to `scripts/local.sh` to persist overrides).

| Setting | Default | Description |
| --- | --- | --- |
| `DERISKED` | `0` | `0` (default) serves [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (`~16.2 GiB`); `1` switches to [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4) (`~23.6 GiB`, BF16 `embed_tokens`/`lm_head` + FP8 `self_attn` + NVFP4 `mlp`, auto-downloaded) |
| `MODEL_DIR`, `MODEL_REPO` | `~/models/hf/Muse-Glimmer-1.5-30B-NVFP4` | Local target checkpoint (overridden automatically when `DERISKED=1`; auto-downloaded when missing unless `AUTO_DOWNLOAD=0`) |
| `DRAFTER_DIR`, `DRAFTER_REPO` | `~/models/hf/Muse-Glimmer-1.5-30B-NVFP4-assistant` | Local DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) |
| `RUNTIME` | `auto` | `auto` uses the local native binary (`TensorFold/zig-out/native/bin/tensorfold-native`) if built, else builds & runs `zig/Dockerfile` in Docker; set `docker` or `native` to force |
| `HOST`, `PORT` | `0.0.0.0`, `8888` | API bind address and port (keyless LAN enabled via `TENSORFOLD_ALLOW_OPEN_LAN=1` when `API_KEY=0`) |
| `SERVED_NAME`, `ALIASES` | `Muse-Glimmer-1.5`, *(empty)* | Primary model ID and optional comma-separated extra aliases in `/v1/models` |
| `CONTEXT`, `MAX_TOKENS`, `PARALLEL` | `262144`, `262144`, `2` | Conservative context window, default reply cap, and concurrent stream slots; the OOM-safe launch default is 262K context and 2 streams |
| `DRAFTS`, `THINKING`, `REASONING_EFFORT` | `1`, `1`, *(template default)* | Enable DFlash-2 speculative decoding (`1`/`0`), thinking (`1`/`0`), and optional default `low`/`medium`/`high`/`xhigh` |
| `VISION`, `VISION_MAX_IMAGES`, `VISION_IMAGE_TOKENS` | `1`, `50`, `65536` | Native multimodal vision tower (`1`/`0`), max images per request (default `50`, up to `64`), and total visual token budget per request (auto-scales across images, up to `4,096`/image) |
| `VISION_VIDEO_TOKENS`, `VISION_MAX_IMAGE_BYTES`, `VISION_URLS` | `32768`, `67108864`, `0` | Video visual token budget, max encoded bytes per image (`64 MiB` each / `128 MiB` request total for 50-image batches), and optional remote `https://` image/video URL fetching (`1` enables `--vision-urls`) |
| `API_KEY`, `API_KEY_FILE` | `0`, `~/.cache/muse-glimmer-tensorfold/api.key` | Set `API_KEY=1` (or pass `TENSORFOLD_API_KEY`) to require Bearer auth on LAN |
| `TENSORFOLD_MEMORY_RESERVE_GIB`, `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` | *(unset)* | Optional memory headroom reserve / hard cap (unset uses available unified RAM for the paged KV pool) |
| `MIN_AVAIL_GIB`, `MUSE_TENSORFOLD_MIN_FREE_MIB`, `MUSE_TENSORFOLD_RUNTIME_FREE_MIB`, `MUSE_TENSORFOLD_GUARD_GRACE_S`, `MUSE_MEMORY_GUARD` | `40`, `32768`, `4096`, `300`, `1` | Host minimum, startup CUDA-free minimum, runtime CUDA-free minimum, startup grace period, and guard enable switch |
| `MUSE_MEMORY_GUARD_ACTION`, `MUSE_MEMORY_GUARD_FAIL_CLOSED` | `stop`, `1` | `stop` ends TensorFold safely on memory pressure; `stop-restart` waits for recovery and relaunches. Probe failure fails closed by default |
| `MUSE_MEMORY_GUARD_RESTART_WAIT_S`, `MUSE_MEMORY_GUARD_COOLDOWN_S`, `MUSE_GUARD_INTERVAL_S` | `300`, `60`, `2` | Restart recovery window, post-recovery cooldown, and continuous guard poll interval |
| `TF_MEMPOOL_WARM_MIB` | `14336` | Startup async CUDA mempool pre-warming in MiB (eliminates cold 16K–256K first-touch page-fault stalls; `0` disables) |
| `TF_MG_KV_FP8` | `1` | Per-32-element dynamic FP8 E4M3 paged KV cache across the 13 full-attention layers (`3.45 MiB`/page, `8.39M` KV tokens with 39-layer SWA rings); set `0` for uncompressed BF16 KV (`6.50 MiB`/page) |
| `TF_MG_BUCKET_SNAP`, `TF_QMMF_PDL` | `1`, `1` | Flat-bucket symmetric split snapping (`C=1/C=2/C=4`) and Programmatic Dependent Launch |
| `TF_MG_DF2_NODES`, `TF_MG_DF2_SHARED_CAP`, `TF_MG_DF2_C4_CAP`, `TF_MG_DF2_CHILDREN`, `TF_MG_DF2_TAU` | `63`, `15`, `7`, `6`, `1.6` | Lossless coupled Gumbel-max DFlash-2 tree verification parameters |
| `TF_SSE_PACE`, `ENGINE_MALLOC_TUNING` | `1`, `1` | Bounded adaptive SSE pacing (smooths bursty DFlash-2 multi-token delivery) and glibc unified-RAM reclaim (`MALLOC_ARENA_MAX=2`, `128 KiB` mmap/trim threshold) |

---

## Troubleshooting

- **Unified-memory pressure:** `./start.sh` starts `scripts/memory_guard.sh` before weight loading and keeps it running. It stops TensorFold when host `MemAvailable` or CUDA device-free memory falls below the configured threshold, and probe failures fail closed. Set `MUSE_MEMORY_GUARD_ACTION=stop-restart` to wait for recovery and relaunch, or `MUSE_MEMORY_GUARD=0` to disable the guard (not recommended).
- **Tight RAM during native rebuilds (`zig build native`):** By default `tensorfold-native` reserves most available unified RAM (`~104 GiB`) for its paged KV pool, while `zig build native` peaks at `~14–16 GiB` RSS. **Always run `./stop.sh` before building** (or set `TENSORFOLD_MEMORY_RESERVE_GIB=32` in `scripts/local.sh` if you share the Spark with other workloads).
- **Port `8888` already in use:** Run `./stop.sh` first, or set `PORT=8889 ./start.sh` (or in `scripts/local.sh`).
- **Rebuilding after patch edits:** Run `./stop.sh && ./scripts/prepare.sh --rebuild && ./start.sh`.
- **Running without speculative decoding:** Run `DRAFTS=0 ./start.sh restart` (reclaims `~2 GiB` weights/cache; `~14 tok/s` base decode).

---

## Repository Layout

```text
start.sh, stop.sh                 start server (Docker or native systemd --user) and stop cleanly
scripts/config.sh                 all settings, defaults, and runtime helpers
scripts/local.sh.example          template for machine-local overrides (copy to scripts/local.sh)
scripts/prepare.sh                Docker/native engine build and Hugging Face checkpoint verification
scripts/banner.sh                 truecolour Mia's AI Lab / TensorFold startup banner
scripts/chat_template.jinja       Muse-Glimmer chat template with pre-opened recipient header & enable_thinking support
scripts/bench_suite.py            end-to-end decode (C=1/C=2/C=4), prefill (2K/8K/16K), and sanity suite
scripts/weights-integrity.py      fast/full SHA-256 checkpoint & drafter integrity manifest tool
zig/Dockerfile                    reproducible Zig 0.17.0 + CUDA sm_121 + xgrammar v0.2.8 build
zig/patches-upstream/             clean patch series applied onto ashhart/TensorFold @ 7436b454
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (`meta-models`), **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0), **[xgrammar](https://github.com/mlc-ai/xgrammar)** (Apache-2.0), and **[Zig](https://ziglang.org)** (`0.17.0`). Full credits and notices in [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE).
