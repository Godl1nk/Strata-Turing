# Dual RTX 2080 Ti 22 GB (Turing `sm_75`) — Benchmarks & Fork Guide

This document summarizes what this fork adds on top of upstream **Strata v0.2.29 (engine `0.1.77`)**, why each change exists, and the real numbers measured on a dual-2080 Ti workstation.

Every fork addition is **opt-in** via environment variables or flags. When those flags are left unset, the engine runs the unmodified upstream path.

---

## Hardware & Quality Baseline

| Component | Spec |
| --- | --- |
| **GPUs** | 2× NVIDIA RTX 2080 Ti 22 GB (modded VRAM, Turing `sm_75`, VBIOS `90.02.42.00.F9`), PCIe 3.0 x16 + x16, active NVLink bridge (`NV2`, 2× 25.78 GB/s) |
| **CPU** | Intel Xeon E5-2696 v3 (Haswell-EP, 18 cores / 36 threads, 45 MiB L3, AVX2 + FMA, all-core turbo unlock up to 3.8 GHz + undervolt) |
| **Motherboard & RAM** | Huananzhi X99-TF, 128 GB (4× 32 GiB) Samsung DDR3-1866 ECC quad-channel (~45–55 GB/s real read bandwidth) |
| **Storage** | Kingston NV1 500 GB NVMe (`KINGSTON SNVS500G`, PCIe 3.0 QLC) |
| **OS & Toolchain** | CachyOS Linux (`7.3.1-1-cachyos`), NVIDIA driver `615.78.08`, CUDA `13.4` (`nvcc 13.4.92`), GCC `16.2.1`, Ninja Release (`-DCMAKE_CUDA_ARCHITECTURES=75`) |
| **Ready-to-use files** | [profiles/strata-qwen.json](../profiles/strata-qwen.json) · [profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin](../profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin) |

### Fixed Quality Settings (No Precision Shortcuts)
- **Qwen3.8-Flash-Next Q8_0 (Unsloth):** ~119.5 GiB of experts read in place, **MTP-4** drafting (`--spec 4 --spec-min-p 0.45 --mtp-window 4096`), **INT8 KV cache** (`32K` resident in VRAM + `3.09 GiB` pinned RAM streaming up to **256K** context), `STRATA_ROUTE_TAIL_SKIP=0` (exact top-k routing), thinking sampler (`temperature=1.0`, `top_p=0.95`, `top_k=20`).
- **Qwen4-35B-A3B Q8_0 (`Qwen4-Mini`):** layer-split across both GPUs, **MTP** drafting, **INT8 KV cache** up to **1M context**.

---

## Big Picture: What Improved

### 1. Turing FP16 Tensor-Core Prefill (`+25%` to `+40%` Faster Prompt Reading)
Turing (`sm_75`) lacks native BF16 and TF32 Tensor Cores, so three major prefill steps fell back to slow FP32 SIMT math (~14 vs 114 TFLOPS). Porting Strata's FP16 / Ozaki 3×FP16 Tensor-Core kernels (22-bit FP32-grade mantissa) to `sm_75` using `2× m16n8k8` instructions unlocked massive prompt-reading gains with zero needle-in-a-haystack loss:

**Qwen4-35B-A3B Q8_0 (1M context, all 50%-depth needles PASS):**

| Configuration | Context | Prefill Speed | Key Kernel Speedups | Free VRAM (GPU 0 / GPU 1) |
| --- | ---: | ---: | --- | ---: |
| Baseline (SIMT FP32) | 35,745 tokens | `4,167.6 tok/s` | `hc` 173 ms · `qsa_sel` 63 ms · `gdn_rec` 48 ms | 615 / 687 MiB |
| + `STRATA_BF16_TC=1` | 57,329 tokens | `5,338.4 tok/s` | `hc`: `173 → 27 ms` (**6.4×**) | — |
| + `STRATA_SELECT_F16=3` | 65,009 tokens | `5,502.7 tok/s` | `qsa_sel`: `134 → 86 ms` at 212K (**~1.8×**) | — |
| **+ `STRATA_GDN_TC=1` (matched 35K)** | **35,745 tokens** | **`5,329.3 tok/s` (+27.9%)** | `gdn_rec`: `39 → 21 ms` (**1.86×**) | 575 / 651 MiB |
| **+ `STRATA_GDN_TC=1` (68K)** | **67,568 tokens** | **`5,609.6 tok/s` (+34.7%)** | Beats 4-bit vLLM on 2× 2080 Ti (`5,354 tok/s` @ 32K) while running Q8_0 | — |
| **+ `STRATA_GDN_TC=1` (220K)** | **220,292 tokens** | **`5,355.6 tok/s` (+34.4%)** | vs `3,985.8 tok/s` baseline at 244K | — |

**Qwen3.8-Flash-Next Q8_0 (dual-GPU peer mode, all 50%-depth needles PASS):**

| Configuration | Context | Prefill Speed | Decode Speed | Notes |
| --- | ---: | ---: | ---: | --- |
| Baseline (matched) | 35,734 tokens | `1,313.2 tok/s` | `46.1 tok/s` | `329 / 123 MiB` free VRAM |
| **`STRATA_BF16_TC=1` + `STRATA_SELECT_F16=3`** | **35,734 tokens** | **`1,644.8 tok/s` (+25.3%)** | **`61.8 tok/s`** | `283 / 123 MiB` free VRAM |
| Same stack (4× 16K chunks) | 64,998 tokens | **`1,865.4 tok/s` (+40.0%)** | `51.3 tok/s` (64K sweep) | vs `1,332.1 tok/s` baseline at 53K |
| Same stack (cold 76K stress) | 76,004 tokens | **`1,930 tok/s`** | **`50.9 / 52.5 tok/s`** | 2-turn cold + novel JSON continuation |

*(Note: `STRATA_GDN_TC=1` is enabled on `Qwen4-35B` where GDN is on the critical path, and left off on `Qwen3.8-Flash` where it overlaps with PCIe peer streaming.)*

---

### 2. Eliminating Decode Cliffs & NVMe Stutters (`io_uring` + Clock Cache + CPU Pool Fusion)
On long Q8_0 sessions, occasional PLE (per-layer embedding) NVMe reads used to cause `8–144 ms/window` stutters, and DDR3 bandwidth contended between CPU expert threads and PCIe transfers.

**What changed (all bit-exact):**
- **Raw-syscall Linux `io_uring` (`STRATA_IO_URING=1`):** Replaces 16 `pread` worker threads with batched kernel `io_uring_enter` calls (zero extra link dependencies). On the real 51 GB Q8_0 PLE shard (`--direct-only --rows 8000`): **`1,163.5 → 520.0 µs/token` (2.24× faster)**, submit time **`22.41 → 0.71 ms` (31.7× lower)**, auxiliary threads **`23 → 7`**.
- **Smarter PLE cache & prefetch (`STRATA_PLE_CACHE_OPT=1`, `STRATA_PLE_PREFETCH_OPT=1`, `--ple-row-cache 8388608`):** 3-bit Clock/frequency replacement prevents bulk prompt reads from evicting hot decode rows, while 32-slot prefetching reuses partial matches and covers suffix-draft windows. Across a real **145-request, 42K → 203K token coding session**, NVMe `stage` overhead stayed flat at **`0.02 ms/window`**.
- **Fused CPU pool & NVLink P2P (`STRATA_POOL_DEP_FUSE=1`, `STRATA_Q8_CPU_PAIR=1` up to `nt=8`, `STRATA_P2P_DECODE_SCATTER=1`, `--pcie-frac 0`):** Cuts 17-thread CPU barriers in half (`96 → 48/window`), removes PCIe/DDR3 bus contention, and scatters peer results over the `NV2` NVLink bridge.

**Frozen-profile A/B (Baseline → Deployed v0.2.29 decode stack):**
- **GPU-reach wait:** `14.60–16.81 ms` → **`14.23–15.80 ms/window`**
- **CPU compute per expert:** `5.83–6.01 ms` → **`5.49–5.74 ms/expert`** (**−4.5% to −5.8%**)
- **NVLink peer wait:** `0.62–0.88 ms` → **`0.39–0.60 ms/window`** (**−35% to −50%**)
- **Decode speed:** Code `53.2 → 56.1–56.7 tok/s` (**+5.5–6.6%**), Prose `58.8 → 62.5 tok/s` (**+6.3%**), 16K context `53.6 → 61.4 tok/s` (**+14.6%**), 76K cold cliff test **`50.9 / 52.5 tok/s`** (`stage 0.08 / 0.02 ms/win`).

---

### 3. Fixing Phase-Switch Cache Lock-In (`STRATA_ADAPT_SHIFT=1`)
Keeping long-horizon adaptive memory (`STRATA_ADAPT_CONT_KEEP=1`, `STRATA_ADAPT_LONG_DECAY=0.98`, `STRATA_ADAPT_MULT_GAIN=1.5`) delivers **+10–16.7%** on steady multi-turn chats — but a 145-request real-world coding session exposed a hidden lock-in bug:
- During long, suffix-drafted code edits (`T = 6–12` tokens/window), code experts accumulated `3–4×` inflated usage scores.
- When the model immediately switched back to `<think>` reasoning on the next turn (`T = 2.5–3.5`), stale `0.98`-decayed code victims × `1.5×` swap hysteresis blocked recovery for `5–11 seconds` (`57–72%` of the swap budget sat idle, dropping VRAM hits to `31–39%` and live speed to `14–20 tok/s`).

**The fix (`STRATA_ADAPT_SHIFT=1`):** Normalizes usage decay and weights by actual tokens processed (so `T=12` can't inflate scores above `T=3`), and monitors a 2-round smoothed combined GPU hit rate against a symmetric rolling baseline. In steady state, nothing changes; on a genuine phase switch (`edit ↔ thinking`), only untouched experts decay faster (`0.72/round`) while hysteresis relaxes toward `1.0` for up to 6 rounds until hit rate rebounds.

**Paired 6-turn live A/B (`edit ↔ thinking` + steady-state continuation, greedy `temp=0`, frozen profile):**

| Turn / Phase | Control (`SHIFT=0`) | `STRATA_ADAPT_SHIFT=1` | Gain |
| --- | --- | --- | --- |
| Warmup thinking (700t) | `47.5 tok/s` · `66.8%` hit | `49.4 tok/s` · `63.2%` hit | `+1.9 tok/s` |
| Heavy C++ edit (494t, wide `T`) | `58.4 tok/s` · `49.1%` hit · `22.1` CPU exp | **`61.3 tok/s` · `58.2%` hit · `13.1` CPU exp** | **`+2.9 tok/s`, `+9.1 pp` hit** |
| Switch #1: `edit → thinking` (400t) | `43.9 tok/s` · `54.5%` hit · `6.2` CPU exp | **`45.1 tok/s` · `64.3%` hit · `4.1` CPU exp** | **`+1.2 tok/s`, `+9.8 pp` hit** |
| Steady continuation: `think → think` (420t) | `55.6 tok/s` · `71.6%` hit · `3.6` CPU exp | `55.0 tok/s` · **`76.2%` hit · `2.9` CPU exp** | **`+4.6 pp` hit** (arm B +4°C warmer) |
| Switch #2: `edit → thinking` (400t) | `39.7 tok/s` (`25.9` live min) · `50.2%` hit | **`47.8 tok/s` (`29.7` live min) · `60.6%` hit** | **`+8.1 tok/s (+20.4%)`, `+10.4 pp` hit** |
| **Overall 6-turn aggregate** | **`51.34 tok/s`** | **`53.01 tok/s`** | **`+3.25%`** (with zero steady-state hit regression) |

---

### 4. Instant Model-Swap Resume With Zero SSD Wear (`STRATA_SPILL_ON_SHUTDOWN=1`)
When using `llama-swap` to switch between `Qwen3.8-Flash` and `Qwen4-35B`, unloading used to wipe the live KV cache. Writing multi-gigabyte snapshots to a QLC NVMe (`16.4 MB/s` sustained `O_DIRECT` write) was both slow and hard on SSD endurance.

- `STRATA_SPILL_ON_SHUTDOWN=1` parks the active conversation once on `QUIT` into `/dev/shm/strata-spill` (Linux RAM disk, `4 GiB` cap, `--conversation-cache-min-tokens 4096`).
- **Result (22,295-token chat across a full unload + reload):** Saved `662.8 MiB` in **`400 ms`**, restored in **`441 ms`**, and resumed the next turn in **`964 ms`** vs `17,840 ms` cold (**18.5× faster**, **0 bytes written to SSD**). Survives every model swap and idle timeout (clears only on host reboot).

---

### 5. Medium-Prompt Prefill, Suffix Reuse & GPU Vision (v0.2.16–v0.2.27 Foundation)

**Medium-prompt prefill (`STRATA_PF_PEER_STAGED_STREAM=0.50` + `STRATA_PF_PEER_CPU=1`):**
Previously, prompts between 65 and 3,071 tokens stalled on GPU 0's single PCIe link while GPU 1 and the 18-core CPU sat idle. Extending staged streaming to both GPUs and the CPU delivered **2.0–3.2× faster** response times across everyday chat lengths:

| Prompt Size | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Fresh `192` tokens | 2,616 ms | **986 ms** | **2.65×** |
| Fresh `512` tokens | 4,170 ms | **1,550 ms** | **2.69×** |
| Fresh `1,024` tokens | 5,760 ms | **2,303 ms** | **2.50×** |
| Fresh `1,536` tokens | 6,847 ms | **2,773 ms** | **2.47×** |
| Fresh `2,560` tokens | 7,532 ms | **3,694 ms** | **2.04×** |
| Warm follow-up (`4K + 192` new) | 3,603 ms | **1,190 ms** | **3.03×** |

**Other foundational wins carried forward into v0.2.29:**
- **Cross-request rolling suffix cache (`STRATA_SUFFIX_CACHE=1`, `STRATA_SUFFIX_DELTA=1`):** Ported from [strata-ampere](https://github.com/zongxinqian/strata-ampere) (MIT). Lossless target-verified `T=12` lookup drafts across turns (**+23% to +42%** on repeated code, and **`98.4` vs `63.7 tok/s` (+54.5%)** after `18×16K` resumed turns thanks to delta-only commits).
- **Embedded layer-streamed GPU vision (`STRATA_VISION_GPU_STREAM=1`):** Streams the 866 MB `mmproj-BF16.gguf` from pinned host RAM through GPU 1's idle prefill scratch (`0` expert cache slots lost). Cuts `1920×1080` (`1,008` tokens) encoding from **`6.5–7.0 s` (CPU) → `0.35 s`** (**18.4–19.9× faster**, `0.999999` mean cosine match).
- **Expert cache & Turing kernel stack:** `STRATA_EXP_MODE=8` (−19.1% `T=4` Q8 GPU expert kernel), `STRATA_Q8_LOADX=1` (from [Strata-2080TI](https://github.com/fushengss/Strata-2080TI), −21–37% `T=4` Q8 dense GEMVs), `STRATA_KQ256=1` (+5.2% 16T / +15.2% 1T AVX2), `STRATA_UNBUFFERED_LOAD=1` (cold startup `~220 s → ~130 s`), and `STRATA_PEER_RESIDENT=1` (**0.0 MB** expert file reads across VRAM + 92.6 GiB pinned RAM).
- **Long-session stability:** 40-round soak test (`34–37K` context, `19,098` generated tokens) held a flat **`56.3 tok/s`** median across all four quartiles (`55.5 / 57.2 / 55.1 / 54.9`); real 145-request coding session (`42K → 203K` context) stayed flat on GPU attention (`14.7–15.5 ms/win`, `95.2–99.4%` KV VRAM hits, `47.0 tok/s` at `201.6K`).

---

## Opt-In Flag Reference

<details>
<summary><b>Click to expand full flag table</b></summary>

| Area | Flag(s) | Purpose |
| --- | --- | --- |
| **Turing Tensor-Core prefill** | `STRATA_BF16_TC=1`, `STRATA_SELECT_F16=3`, `STRATA_GDN_TC=1` *(Qwen4-35B)*, `STRATA_PA_V2T=1` | Enables FP16 / Ozaki 3×FP16 Tensor Cores on `sm_75` for BF16 projections, QSA block scoring, GDN recurrence, and QSA prompt attention. |
| **PLE I/O & cache** | `STRATA_IO_URING=1`, `STRATA_PLE_CACHE_OPT=1`, `STRATA_PLE_PREFETCH_OPT=1`, `--ple-row-cache 8388608` | Linux raw-syscall `io_uring` NVMe reads, 3-bit Clock RowCache with prefill-pollution guard, and 32-slot partial-match + suffix prefetching. |
| **Shift-aware adaptive cache** | `STRATA_ADAPT_SHIFT=1`, `STRATA_ADAPT_CONT_KEEP=1`, `STRATA_ADAPT_LONG_DECAY=0.98`, `STRATA_ADAPT_MULT_GAIN=1.5`, `STRATA_ADAPT_PREFILL=1`, `STRATA_ADAPT_RANK_PRIOR=4`, `STRATA_CACHE_PIN_FRAC=0` | Keeps high steady-state VRAM hit rates while automatically recovering within ~1 s on `edit ↔ thinking` phase shifts. |
| **Dual-GPU residency & overlap** | `STRATA_PEER_RESIDENT=1`, `STRATA_PEER_HOT_FIT=1`, `STRATA_PEER_ASYNC=1`, `STRATA_P2P_DECODE_SCATTER=1`, `STRATA_EXCHANGE_ROTATE=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `STRATA_ADAPT_ASYNC_D2H=1`, `--pcie-frac 0` | Zero-file-read dual-GPU residency, NVLink P2P decode scatter, zero-memcpy swap rotation, and overlapped adaptive transfers. |
| **Dual-GPU prefill** | `STRATA_PF_PEER_OWN=1`, `STRATA_PF_PEER_ROUTED=1`, `STRATA_PF_PEER_FIT=1`, `STRATA_PF_PEER_RING=16`, `STRATA_PF_PEER_STREAM=0.38`, `STRATA_PF_PEER_STAGED_STREAM=0.50`, `STRATA_PF_PEER_CPU=1`, `STRATA_PREFILL_CPU_SHARE_NT=32` | Runs both GPUs and the 18-core CPU concurrently on short/medium prompts (up to 3,072 tokens, upstream default CPU share; 1.57–1.94× faster on 200–2,560 tokens) and both GPUs on long prompts. |
| **Turing CUDA & AVX2 decode** | `STRATA_EXP_MODE=8`, `STRATA_Q8_LOADX=1`, `STRATA_Q8_INPLACE=1`, `STRATA_Q8_INPLACE_MIN_OUT=6144`, `STRATA_Q8_FAST=1`, `STRATA_Q8_CPU_PAIR=1`, `STRATA_Q8_NT8=1`, `STRATA_KQ256=1`, `STRATA_POOL_DEP_FUSE=1`, `STRATA_GR_Q8_UP_COLS=16`, `STRATA_GR_Q8_UP_MODE=2`, `STRATA_SIDE_MIXER=2`, `STRATA_GU_SWIGLU=1`, `STRATA_HC_UPMIX=1`, `STRATA_L2_PF=1`, `STRATA_L2_PF_MIB=4`, `STRATA_SH_STREAM=1`, `STRATA_FUSE_WAIT=2` | Fast Turing Q8/dense kernels, L2 prefetch during CPU expert waits, and half-barrier fused AVX2 CPU expert pool. |
| **Suffix reuse & persistence** | `STRATA_SUFFIX_CACHE=1`, `STRATA_SUFFIX_DELTA=1`, `--conversation-spill-dir /dev/shm/strata-spill-qwen38`, `STRATA_DROP_CACHE_ON_EXIT=1`, `STRATA_UNBUFFERED_LOAD=1`, `STRATA_FAST_LOAD=1`, `STRATA_VISION_GPU_STREAM=1` | Cross-turn rolling suffix drafting, a model-isolated `/dev/shm` chat tier that is cleared at unload, model file cache given back at unload, fast `O_DIRECT` startup, and GPU-streamed vision. |

</details>

---

## Verification & Parity Summary

### Passed (Linux CUDA `sm_75` on Dual RTX 2080 Ti)
- **Adaptive cache & suffix tests:** `adapt_shift_test` (token invariance, miss-storm recovery, symmetric baseline, streak cap, rescale), `adapt_history_test`, `suffix_drafter_test`, `nv_defaults_test`, `window_rule_test` — **all PASS**.
- **PLE & I/O parity:** `ple_reader_test --selftest` (default + `STRATA_IO_URING=1 STRATA_PLE_CACHE_OPT=1`) — **PASS**.
- **CPU & GPU kernel parity:** `native_expert_parity --synthetic q8_0/q8_0` (`DEP_FUSE + PAIR + NT8`), `native_arithmetic_parity` (4,948,992 bitwise checks), `mmvq_multi_parity` (148,480 bitwise checks), `native_multi_parity`, `gr_parity`, `kv_window_parity`, `file_expert_source_test` (`--rotation-gpu`, `--resident-gpu`, `--peer-gpu`) — **0 failures**.
- **Vision & end-to-end serving:** 3-image GPU-vs-CPU vision cosine parity (`0 / 2,272` tokens `< 0.99`), Python `ThinkingBudget` (`26/26`), `test_qwen4_*` + `test_cache_drop` (`85 passed`), 50%-depth needle recall up to `220K` context (`Qwen4-35B`) and `76K` (`Qwen3.8-Flash`), and live `llama-swap` serving up to `203K` context.

### Not Run
- HIP, SYCL, and Metal backend builds (hardware/toolchains not present on this rig).

---

## Building & Running

```sh
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=ON
cmake --build build --target strata -j16
```

Use [profiles/strata-qwen.json](../profiles/strata-qwen.json) as a starting config (replace the `<...>` placeholders with your local paths).

Full chronological experiment notes, microbenchmarks, and rejected/reverted ideas live in [TO_TEST.md](../TO_TEST.md).
