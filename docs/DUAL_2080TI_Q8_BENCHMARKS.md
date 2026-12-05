# Dual RTX 2080 Ti 22 GB (Turing `sm_75`) — Qwen3.8-Flash-Next Q8_0 Benchmarks & Fork Notes

All fork additions are **opt-in** behind environment flags; when unset, the default upstream Strata v0.2.27 (engine `0.1.74.2`) path is unchanged.

## Test Rig

| Component | Spec |
| --- | --- |
| **GPUs** | 2× NVIDIA GeForce RTX 2080 Ti 22 GB (modded VRAM, Turing `sm_75`, VBIOS `90.02.42.00.F9`, symmetric PCIe Gen3 x16 + x16, active NVLink `NV2` 2×25.78 GB/s P2P) |
| **CPU** | 1× Intel Xeon E5-2696 v3 (Haswell-EP, 18C / 36T, 45 MiB L3, AVX2/FMA, all-core turbo unlock up to 3.8 GHz + undervolt) |
| **Motherboard / RAM** | Huananzhi X99-TF, 128 GB (4× 32 GiB) Samsung `M386B4G70DM0-CMA4` DDR3-1866 ECC quad-channel (~45–55 GB/s real read bandwidth) |
| **Storage** | Kingston NV1 500 GB NVMe (`KINGSTON SNVS500G`, PCIe Gen3) |
| **OS / Toolchain** | CachyOS Linux (`7.3.1-1-cachyos`), NVIDIA driver `615.78.08`, CUDA 13.4 (`13.4.92`), GCC 16.2.1, Ninja Release build (`-DCMAKE_CUDA_ARCHITECTURES=75`) |
| **Included Profile** | [profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin](../profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin) + [profiles/strata-qwen.json](../profiles/strata-qwen.json) |

## Model & Fixed Quality Settings

- **Target model:** Qwen3.8-Flash-Next **Q8_0** (Unsloth, 6 GGUF shards read in place via `--mmap-experts`, ~119.5 GiB of experts)
- **Drafter:** MTP 4 (`--spec 4 --spec-min-p 0.45 --mtp-window 4096`)
- **Context & KV cache:** 256K max context (`--max-context 262144`), all-INT8 K/V (`--kv int8`), 32K resident in VRAM (`--kv-resident 32768`, 3.09 GiB pinned RAM for streaming)
- **Reserves & profile:** `--vram-reserve-mib 450 --peer-reserve-mib 950 --prefill auto:16384 --resident-budget-gib 104`, live-persisted Q8 expert profile (`--expert-profile learned-live.bin --expert-profile-save learned-live.bin --expert-profile-save-every 10`), `--adapt-every 2 --adapt-swaps 48 --peer-adapt-swaps 32 --adapt-decay 0.92 --peer-device 1 --aux-cpus auto --vision`
- **Thinking sampler & vision:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, `reasoning_effort="xhigh"`, `"reasoning_close_retry": true`, elastic CPU `strata-vision` (`gpu: false`, 18 threads, `max_tokens: 1024`, 0 MiB VRAM)

## Key Opt-In Additions in This Fork

| Area | Flag(s) | What it does |
| --- | --- | --- |
| **Expert cache hit rate & prefill warming** | `STRATA_ADAPT_PREFILL=1`, `STRATA_ADAPT_CONT_KEEP=1`, `STRATA_CACHE_PIN_FRAC=0`, peer-aware `--expert-profile-save` | Feeds prefill prompt routing counts (`m.cnt[0..511]`) into `drive.d.usage` for one overlapped `adapt()` round on cold starts / major resets (`resume == 0` or `new_prompt_tok > resume`), while preserving long-horizon `AdaptHistory` usage across incremental multi-turn agent continuations (`STRATA_ADAPT_CONT_KEEP=1`, preventing `-87.5%` usage wipe on `≥512`-token replies + tool outputs); disables false `<25%` tiny-cache pinning of 689 GPU 0 slots when peer GPU 1 is active; includes peer GPU 1 residency in `--expert-profile-save`. Paired with `--vram-reserve-mib 450 --peer-reserve-mib 950` (`6,976` GPU slots, +121) and `--adapt-every 2 --adapt-swaps 48 --peer-adapt-swaps 32 --adapt-decay 0.92` (`0.21 ms/win` overlap wait). |
| **Cross-request rolling suffix cache** | `STRATA_SUFFIX_CACHE=1`, `STRATA_SUFFIX_DELTA=1` | Ported from `zongxinqian/strata-ampere` (MIT `c97837249` / `a60ca2164`). Persistent 262K-token ring-compacted trigram index (~24 MiB RAM, 0 MiB VRAM, filters `kImagePad` on multimodal turns) feeding lossless target-verified `T=12` lookup drafts across requests (+23% to +42% on warm cross-request code/boilerplate reuse, 0% overhead on misses). `STRATA_SUFFIX_DELTA=1` commits only the newly appended delta (+3-token trigram overlap) on resumed multi-turn continuations instead of re-indexing the entire prefix every turn, preventing ring eviction on long sessions (**`98.4` vs `63.7 tok/s`, +54.5%**, `269/278` suffix drafts accepted across `26w` vs `11/11` across `1w` after `18×16K` resumed turns). |
| **Peer GPU residency** | `STRATA_PEER_RESIDENT=1`, `STRATA_PEER_HOT_FIT=1` | Excludes GPU 1's 4,149 cached experts from the 104 GiB RAM complement (keeping all 24,576 experts resident across GPU 0 + GPU 1 + 93.06 GiB pinned RAM with **0.0 MB** file-tier reads) and interleaves hot pairs cleanly across both cards. |
| **v0.2.16+ fused & staged peer prefill** | `STRATA_PF_PEER_OWN=1`, `STRATA_PF_PEER_FIT=1`, `STRATA_PF_PEER_ROUTED=1`, `STRATA_PF_PEER_RING=16`, `STRATA_PF_PEER_STREAM=0.38`, `STRATA_PF_PEER_STAGED_STREAM=0.50`, `STRATA_PF_PEER_CPU=1`, `STRATA_PREFILL_CPU_SHARE_NT=32` | Runs GPU 1's compact peer groups directly on Strata's own fused native int8 prompt kernels (`STRATA_PF_PEER_OWN=1`) alongside GPU 0 (`fz_staged`) over NVLink P2P; `STRATA_PF_PEER_STAGED_STREAM=0.50` + `STRATA_PF_PEER_CPU=1` (`NT=32`) extend peer PCIe streaming and CPU RAM offload into the `65–3,071` token staged prefill zone (**2.0×–3.2× faster medium-prompt TTFT**, bit-identical when `STRATA_PF_PEER_STAGED_STREAM` runs alone, zero decode regression). |
| **Exchange & async overlap** | `STRATA_EXCHANGE_ROTATE=1`, `STRATA_ADAPT_ASYNC_D2H=1`, `STRATA_PEER_ASYNC=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1` | Soft-commit exchange rotation avoids host memcpy on adaptive swaps (25–28 GB avoided per session); async D2H and async peer submit thread drop `peer submit` from `1.4–2.2` → `0.01 ms/win`, `peer wait` to `0.05–0.41 ms/win`, and `adapt join` from `0.8–1.0` → `0.00–0.02 ms/win`. |
| **Adaptive cache retention** | `STRATA_ADAPT_RANK_PRIOR=4`, `STRATA_ADAPT_LONG_DECAY=0.98` | Preserves Zipf-head profile experts during topic switches and extends adaptive decay after 512 generated tokens. |
| **CPU Q8 AVX2 & pool** | `STRATA_Q8_CPU_PAIR=1`, `STRATA_KQ256=1`, `STRATA_POOL_FUSE_QH=1` | Fuses Q8_0 gate/up activation loads on AVX2/FMA (`STRATA_KQ256=1` adds +5.2% 16T / +15.2% 1T DRAM bandwidth at `nt=4` over `STRATA_Q8_CPU_PAIR=1`, +20.8% over `dot_x4`) and fuses Q/H quantization into pool tasks. |
| **Turing CUDA decode & verify** | `STRATA_EXP_MODE=8`, `STRATA_Q8_LOADX=1`, `STRATA_PRECAPTURE_MAX_T=6`, `STRATA_COMBINE_DIRECT=1`, `STRATA_TSUM=1`, `STRATA_GR_Q8_PFS=1`, `STRATA_GR_Q32_G=2`, `STRATA_FUSE_HEAD_GR=1`, `STRATA_QFUSE=1`, `STRATA_PA_V2T=1` | `STRATA_EXP_MODE=8` cuts `T=4` Q8_0 GPU expert kernel latency by −19.1% vs `STRATA_EXPERT_Q8_V2=1` (`123.2 µs`, 473 GB/s); `STRATA_Q8_LOADX=1` (`Strata-2080TI` `c9b001b`, MIT) cuts `T=4` Q8_0 dense/head GEMVs by −21% to −37% (bitwise identical); plus pre-captured verify graphs, direct combine, register-staged Turing QSA prefill attention, and fused Q8 head/GR kernels. |
| **Cold startup I/O** | `STRATA_UNBUFFERED_LOAD=1` | Uses Linux kernel AIO + `O_DIRECT` during startup fills/RAM copy instead of page-cache-thrashing `mmap`, cutting cold startup from **~220 s → 129–131 s** with zero runtime impact. |
| **Embedded GPU-streamed vision** | `STRATA_VISION_GPU_STREAM=1` | Embeds layer-streamed CUDA `VitGpuStream` directly inside `strata` (via `--serve` `VENC` command, auto-wired in `server.py`), keeping the 866 MB `mmproj-BF16.gguf` in host RAM (converted once to `K_HF` F16 + pinned) and double-buffering layers over PCIe 3.0 x16 into `PeerPrefill`'s idle GPU 1 `Dm_b[0..1]` scratch (`0` permanent expert slots lost, only `18 MiB` GPU 1 cuBLAS handle). Cuts `1920×1080` (`1,008` tok / `4,032` patches) vision encoding from **`6,499–6,972 ms` (18T CPU) → `350–353 ms` (18.4×–19.9× faster)** with **`0.999998–0.999999` mean cosine** (`0` tokens < 0.99 vs CPU reference). |

## Measured End-to-End Results

All measurements taken on the dual RTX 2080 Ti 22 GB rig above with Qwen3.8-Flash-Next Q8_0, MTP 4, INT8 K/V (32K resident), 256K max context, and thinking sampler (`xhigh`).

| Metric | Pre-Wave 1/2 Control (v0.2.13) | v0.2.17 `strata-0217-opt-v3` | Current v0.2.20 `strata-0220-opt-v1` (live `llama-swap`) |
| --- | --- | --- | --- |
| **Free VRAM at 16K chunk (GPU 0 / GPU 1)** | ~645 / ~205 MiB (8K chunk) | 450 / 231 MiB | **591 / 373 MiB** (**706 MiB** peer free after load) |
| **Cold start (end-to-end first reply)** | ~219–222 s | **128.8–130.8 s** (−41%) | **130.81 s** (`50.9 tok/s`, `20/22` = 90.9% accepted) |
| **`warm` TTFT / decode** | 7.34 s / 29.7 tok/s | **0.755 s / 53.5–54.5 tok/s** | **50.9 tok/s** (cold+warm `20/22` accepted) |
| **`agent2k` (2048t) decode / wall** | 42.2 tok/s (50.9 s) | **47.71 tok/s** (**45.27 s**) | — (not re-run on v0.2.20) |
| **`long8k` (~7.8K tok, 1 chunk) prefill** | 1,092.3 tok/s | **1,108.7 tok/s** (`7.02 s` TTFT) | — (superseded by 9K/15K 16K-chunk checks) |
| **`long9k` (9,338t, 16K auto chunk)** | — (`721.9` at 8K chunk) | 1,192.8–1,195.4 pp (`7.87 s` TTFT) / 47.1–48.2 dec | **1,197.6 pp** (`7.85 s` TTFT) / **45.5 dec tok/s** (`143/226` acc) |
| **`long15k` (15,027t, 16K auto chunk)** | — (`1,135.6` / `47.7` at 8K chunk) | 1,344.6–1,348.0 pp (`11.23 s` TTFT) / 54.2–55.1 dec | **1,350.3 pp** (`11.18 s` TTFT) / **51.5 dec tok/s** (`143/210` acc) |
| **Xeon CPU throttle delta (`long9k`+`long15k`)** | — | 0 | **0** (`62°C / 47°C` GPU) |
| **Expert file-tier reads (warm/long)** | 0.0 MB | **0.0 MB** (`92.78 GiB` RAM) | **0.0 MB** (`93.06 GiB` pinned RAM) |

### Expert Cache Hit-Rate Upgrade (2026-11-27, greedy `temp=0`, 5-prompt topic-switch + 19.5K stress suite)

| Prompt | Control (`6,855` slots, `pin=689`, `adapt 8/24/16/0.70`) | Live Optimized (`6,976` slots, `pin=0`, `adapt 2/48/32/0.92` + `STRATA_ADAPT_PREFILL=1`) | Decode Gain |
| --- | --- | --- | --- |
| `P1_cold_10k` (12.6K pp) | `51.2%` GPU 0 / `69.0%` combined · `41.3 tok/s` | **`69.5%` GPU 0 / `82.3%` combined · `50.0 tok/s`** | **+21.1%** |
| `P2_code_switch` (Python+SQL) | `44.3%` GPU 0 / `63.0%` combined · `42.8 tok/s` | **`70.5–71.7%` GPU 0 / `81.0–83.0%` combined · `58.8 tok/s`** | **+37.4%** |
| `P3_code_followup` (pytest, 320t) | `41.6%` GPU 0 / `60.5%` combined · `41.4 tok/s` | **`77.8%` GPU 0 / `87.6%` combined · `63.5 tok/s`** *(Arm 1 320t ref)* | **+53.4%** |
| `P4_prose_switch` (essay) | `44.6%` GPU 0 / `63.3%` combined · `34.2 tok/s` | **`68.3%` GPU 0 / `80.5%` combined · `43.5 tok/s`** | **+27.2%** |
| `P5_peak_16k_vram` (19.5K pp) | `49.7%` GPU 0 / `68.3%` combined · `37.1 tok/s` | `50.8%` GPU 0 / `69.8%` combined · `36.9 tok/s` (**`241 / 127 MiB` free VRAM**) | `0.21 ms/win` overlap wait |
| **Live `llama-swap` `xhigh` chat (11.5K ctx, 3,972t sampled `temp=1.0`)** | `57.8–72.5%` GPU 0 / `78–85%` combined (`48–54 tok/s`) | **`82.3%` GPU 0 / `90.6%` combined · `55.6 tok/s`** (`32.42 ms/win`, `1.92` CPU experts/layer, `CPU 11.33 ms/win`, `learned-live.bin` saved) | **`1.92` CPU exp/layer** |

### Persistent Rolling Suffix Cache (`STRATA_SUFFIX_CACHE=1`, 2026-11-26, greedy `temp=0`, default `--lookup-max-t 12`)

| Prompt | Control (per-request suffix only) | `STRATA_SUFFIX_CACHE=1` | Gain |
| --- | --- | --- | --- |
| `T1_seed_schema` (miss / empty cache) | `33.7 tok/s` | `34.1 tok/s` (`0.00 ms/win` overhead) | +0% (no penalty) |
| `T2_cross_req_reuse` (independent code rewrite) | `32.9 tok/s` (`3.71 tok/win`) | **`33.9 tok/s`** (1st cross-req hit) → **`40.6 tok/s`** → **`46.7 tok/s`** (`10.46 tok/win`, `265/266` acc) | **+3% to +41.9%** |
| `T3_novel_prose` (zero overlap) | `48.5 tok/s` | `48.6 tok/s` (`stage 0.02 ms/win`) | +0% (no penalty) |

### Medium-Prompt Prefill Optimization (`STRATA_PF_PEER_STAGED_STREAM=0.50` + `STRATA_PF_PEER_CPU=1`, 2026-12-05, `v0.2.27`)

Same-day A/B (`strata-0227-opt-v1` vs `strata-0227-opt-v2` with `STRATA_PF_PEER_STAGED_STREAM=0.50`, `STRATA_PF_PEER_CPU=1`, `STRATA_PREFILL_CPU_SHARE_NT=32`, `STRATA_PF_PEER_STREAM=0.38`, non-repetitive source code prompts, `0` file-tier blobs):

| Case | Baseline (`opt-v1`) | Optimized (`opt-v2`) | Speedup |
| --- | ---: | ---: | ---: |
| Fresh `192t` | 2,616 ms | **986 ms** | **2.65×** |
| Fresh `512t` | 4,170 ms | **1,550 ms** | **2.69×** |
| Fresh `1,024t` | 5,760 ms | **2,303 ms** | **2.50×** |
| Fresh `1,536t` | 6,847 ms | **2,773 ms** | **2.47×** |
| Fresh `2,560t` | 7,532 ms | **3,694 ms** | **2.04×** |
| Warm `4,096t` | 5,817 ms | **5,632 ms** | **1.03×** |
| Warm `4,096t + 192t` TTFT | 3,603 ms | **1,190 ms** | **3.03×** |
| Warm `128t` decode (`--spec 4`) | 25.5 tok/s | **26.5 tok/s** | +3.9% |

Full length sweep (same binary/env): `fresh_64` unchanged (`579 → 579 ms`), `fresh_96..2560` **2.30×–3.18× faster**, `fresh_8192` unchanged (`7,248 → 7,259 ms`). Live `llama-swap` smoke test: fresh `210t` `1,261 ms` (`47.1 tok/s`), warm `+~150t` `646 ms` (`50.8 tok/s`), fresh `2,364t` `3,845 ms` (`622.3 pp` / `49.5 dec`), warm `2,406t` (`2,359` reused + `47` read) `492 ms` (`60.5 tok/s`). 40-round `strata_soak.py` (`v0.2.24`, `34–37K` ctx, `19,098` cum tokens): zero collapse, median **`56.3 tok/s`** (max `67.6`), flat quartiles (`55.5 / 57.2 / 55.1 / 54.9`), `0` file-tier reads.

### Why `STRATA_PF_PEER_OWN=1` Mattered on v0.2.16+

Without `STRATA_PF_PEER_OWN=1`, v0.2.16 (`STRATA_PF_OWN_ONLY`) declined peer prefill on `--peer-device 1`, causing GPU 1's 4,170 excluded experts to fall back to NVMe mmap reads during every prompt:

| Case (v0.2.16 on dual 2080 Ti) | `STRATA_PF_PEER_OWN` unset | `STRATA_PF_PEER_OWN=1` (`RING=16`) |
| --- | --- | --- |
| `sql` (90t) TTFT | 36.21 s (17.3 GB NVMe read) | **2.51 s** (0.0 MB expert file read) |
| `agent2k` (93t) TTFT | 22.92 s (15.8 GB NVMe read) | **2.35 s** (0.0 MB expert file read) |
| `long8k` (7.8K–9.1K) prefill | 164.8 tok/s (32.7 GB NVMe read) | **1,086.7–1,089.3 tok/s** (0.0 MB expert file read) |

## Verification & Parity Tests

### Passed (Linux CUDA `sm_75` on dual RTX 2080 Ti + local Python)
- `PYTHONPATH=terminal python -m unittest serve.test_server.ThinkingBudget` — **26/26 OK**
- `git diff --check` — clean
- `./build/nv_defaults_test` — **ok**
- `./build/adapt_history_test` — **passed**
- `./build/suffix_drafter_test` — **OK** (including `RollingSuffixSource` cross-request persistence + ring compaction)
- `native_expert_bench` (real Q8_0 shard 4 layer 0, `G=10`, bitwise equal `0 differing`) — `STRATA_EXP_MODE=8`: `T=1` `110.8 µs` (−7.0%), `T=2` `119.4 µs` (−6.1%), `T=4` `123.2 µs` (−19.1%, 473 GB/s vs `STRATA_EXPERT_Q8_V2=1`)
- `kq_cpu_bench` (`q8_0/q8_0`, 1 GiB DRAM streaming, `nt=4`) — `STRATA_Q8_CPU_PAIR=1 + STRATA_KQ256=1`: `50.5 GB/s` 16T / `5.3 GB/s` 1T (+20.8% vs `dot_x4`, +5.2% 16T / +15.2% 1T vs `Q8_CPU_PAIR` alone)
- `STRATA_Q8_CPU_PAIR=1 STRATA_POOL_FUSE_QH=1 ./build/native_arithmetic_parity` & `STRATA_POOL_FUSE_QH=0` (`STRATA_POOL_DEP=1`) — **4,948,992 finite bitwise comparisons passed** each
- `./build/file_expert_source_test --rotation-gpu` — **PASS**
- `./build/file_expert_source_test --resident-gpu` — **PASS**
- `./build/file_expert_source_test --peer-gpu` — **PASS** (6/6 physical 2-GPU exchange & residency cases)
- `./build/native_multi_parity` — **0 failures** (including direct combine bitwise checks)
- `STRATA_TSUM=1 STRATA_Q8_LOADX=1 ./build/mmvq_multi_parity` (and `STRATA_TSUM=0`) — **148,480 / 148,480 outputs compared, 0 differ bitwise**
- `STRATA_TSUM=1 STRATA_Q8_LOADX=1 ./build/q8_gemv_bench --cols 2,3,4,5 --iters 80 --bw 616` — `T=4`: `GDN qkv` `90.6 → 56.8 µs` (−37.3%), `GDN gate` `55.9 → 35.6 µs` (−36.3%), `GDN/QSA out` `53.7 → 34.9 µs` (−35.0%), `QSA q` `87.2 → 67.4 µs` (−22.7%), `head` `1671.4 → 1317.3 µs` (−21.2%)
- `STRATA_TSUM=1 STRATA_GR_Q8_PFS=1 STRATA_GR_Q32_G=2 ./build/gr_parity` — **0 failures** (including `STRATA_HC_Q8 + q8_inject + STRATA_TSUM`)
- `./build/kv_window_parity` — **PASS** (`int8` & `k8v4`, direct & graph; overflow 0, bad 0, stale 0)

### Not Run
- HIP, SYCL, and Metal backend builds (toolchains/hardware unavailable on this rig).

## Build & Sanitized Run Config

```sh
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build build --target strata -j16
```

Example `strata-qwen.json` (replace `<...>` placeholders with your local paths):

```json
{
  "exe": "<strata-dir>/build/strata",
  "cwd": "<strata-dir>",
  "tokenizer": "<q8-pack-dir>/tokenizer",
  "model_name": "Qwen3.8-Flash-Next-Q8",
  "arch": "qwen4exp",
  "args": [
    "--spec", "4",
    "--spec-min-p", "0.45",
    "--mtp-window", "4096",
    "--kv-resident", "32768",
    "--pack", "<q8-pack-dir>",
    "--native", "<models-dir>/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
    "--expert-profile", "<profile-dir>/learned-live.bin",
    "--expert-profile-save", "<profile-dir>/learned-live.bin",
    "--expert-profile-save-every", "10",
    "--expert-cache", "auto",
    "--resident-budget-gib", "104",
    "--kv", "int8",
    "--max-context", "262144",
    "--vram-reserve-mib", "450",
    "--prefill", "auto:16384",
    "--adapt-every", "2",
    "--adapt-swaps", "48",
    "--peer-adapt-swaps", "32",
    "--adapt-decay", "0.92",
    "--peer-device", "1",
    "--peer-reserve-mib", "950",
    "--mtp", "<mtp-dir>/rt-tuned",
    "--draft", "mtp",
    "--aux-cpus", "auto",
    "--vision"
  ],
  "env": {
    "STRATA_UNBUFFERED_LOAD": "1",
    "STRATA_EXP_MODE": "8",
    "STRATA_KQ256": "1",
    "STRATA_Q8_LOADX": "1",
    "STRATA_Q8_CPU_PAIR": "1",
    "STRATA_PEER_HOT_FIT": "1",
    "STRATA_ADAPT_OVERLAP": "1",
    "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
    "STRATA_PREFILL_ROUTED_STREAM": "1",
    "STRATA_PA_V2T": "1",
    "STRATA_PF_PEER_OWN": "1",
    "STRATA_PF_HC_REGION": "1",
    "STRATA_KV_PREFETCH": "1",
    "STRATA_SPEC_COUPLED": "1",
    "STRATA_SPEC_GUMBEL": "1",
    "STRATA_PF_PEER_ROUTED": "1",
    "STRATA_PF_PEER_FIT": "1",
    "STRATA_PEER_RESIDENT": "1",
    "STRATA_ADAPT_RANK_PRIOR": "4",
    "STRATA_PF_PEER_RING": "16",
    "STRATA_PF_PEER_STREAM": "0.38",
    "STRATA_PF_PEER_STAGED_STREAM": "0.50",
    "STRATA_PF_PEER_CPU": "1",
    "STRATA_PREFILL_CPU_SHARE_NT": "32",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_DECODE_TIMING": "1",
    "STRATA_SERVE_STOP_BOUND": "1",
    "STRATA_EXCHANGE_ROTATE": "1",
    "STRATA_ADAPT_ASYNC_D2H": "1",
    "STRATA_PEER_ASYNC": "1",
    "STRATA_POOL_FUSE_QH": "1",
    "STRATA_PRECAPTURE_MAX_T": "6",
    "STRATA_COMBINE_DIRECT": "1",
    "STRATA_QFUSE": "1",
    "STRATA_TSUM": "1",
    "STRATA_GR_Q8_PFS": "1",
    "STRATA_GR_Q8_UP_COLS": "16",
    "STRATA_GR_Q8_UP_MODE": "2",
    "STRATA_GR_Q32_G": "2",
    "STRATA_FUSE_HEAD_GR": "1",
    "STRATA_SMALL_UNR": "3",
    "STRATA_MMVF_ROWS": "1",
    "STRATA_ADAPT_LONG_DECAY": "0.98",
    "STRATA_SUFFIX_CACHE": "1",
    "STRATA_CACHE_PIN_FRAC": "0",
    "STRATA_ADAPT_PREFILL": "1",
    "STRATA_ADAPT_CONT_KEEP": "1",
    "STRATA_ADAPT_MULT_GAIN": "1.5"
  },
  "sampling": {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0
  },
  "vision": {
    "exe": "<strata-dir>/build-vision/bin/strata-vision",
    "mmproj": "<models-dir>/mmproj-BF16.gguf",
    "model": "<models-dir>/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
    "gpu": false,
    "threads": 18,
    "max_tokens": 1024,
    "elastic": true,
    "elastic_idle_s": 120
  },
  "reasoning_close_retry": true,
  "host": "127.0.0.1"
}
```

Full chronological experiment log and rejected/reverted probes: [TO_TEST.md](../TO_TEST.md).
