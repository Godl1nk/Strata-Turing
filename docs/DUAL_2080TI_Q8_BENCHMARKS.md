# Dual RTX 2080 Ti 22 GB (Turing `sm_75`) — Qwen3.8-Flash-Next Q8_0 Benchmarks & Fork Notes

All fork additions are **opt-in** behind environment flags; when unset, the default upstream Strata v0.2.17 (engine `0.1.63`) path is unchanged.

## Test Rig

| Component | Spec |
| --- | --- |
| **GPUs** | 2× NVIDIA RTX 2080 Ti 22 GB (Turing `sm_75`, symmetric PCIe Gen3 x16 + x16, active NVLink `NV2` 2×25.78 GB/s P2P) |
| **CPU** | 1× Intel Xeon E5-2696 v3 (18C / 36T, AVX2/FMA) |
| **Motherboard / RAM** | Huananzhi X99-TF, 128 GB quad-channel DDR3-1866 (~45–55 GB/s real read bandwidth) |
| **Storage** | Kingston NV1 500 GB NVMe (`KINGSTON SNVS500G`) |
| **OS / Toolchain** | CachyOS Linux, CUDA 13.4, GCC 15, Ninja Release build (`-DCMAKE_CUDA_ARCHITECTURES=75`) |

## Model & Fixed Quality Settings

- **Target model:** Qwen3.8-Flash-Next **Q8_0** (Unsloth, 6 GGUF shards read in place via `--mmap-experts`, ~119.5 GiB of experts)
- **Drafter:** MTP 4 (`--spec 4 --spec-min-p 0.45 --mtp-window 4096`)
- **Context & KV cache:** 256K max context (`--max-context 262144`), all-INT8 K/V (`--kv int8`), 32K resident in VRAM (`--kv-resident 32768`, 3.09 GiB pinned RAM for streaming)
- **Reserves & profile:** `--vram-reserve-mib 800 --peer-reserve-mib 1200 --prefill auto:16384 --resident-budget-gib 104`, trained Q8 expert profile (`--expert-profile learned.bin`), `--adapt-every 8 --adapt-swaps 24 --peer-adapt-swaps 16 --peer-device 1 --aux-cpus auto`
- **Thinking sampler:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, `reasoning_effort="xhigh"`

## Key Opt-In Additions in This Fork

| Area | Flag(s) | What it does |
| --- | --- | --- |
| **Peer GPU residency** | `STRATA_PEER_RESIDENT=1`, `STRATA_PEER_HOT_FIT=1` | Excludes GPU 1's 4,170 cached experts from the 104 GiB RAM complement (shrinking RAM copy to 90.23 GiB so all 24,576 experts stay resident across GPU 0 + GPU 1 + RAM with **0.0 MB** file-tier reads) and places hot pairs cleanly across both cards. |
| **v0.2.16 fused peer prefill** | `STRATA_PF_PEER_OWN=1`, `STRATA_PF_PEER_FIT=1`, `STRATA_PF_PEER_ROUTED=1`, `STRATA_PF_PEER_RING=16`, `STRATA_PF_PEER_STREAM=0.35` | Upstream v0.2.16 removed `llama.cpp` MMQ (`STRATA_PF_OWN_ONLY`), which caused `Prefill::set_peer_buffers` to decline peer prefill. `STRATA_PF_PEER_OWN=1` runs GPU 1's compact peer groups directly on Strata's own fused native int8 prompt kernels (`fused::quantize_act_native` + `group_bounds` + `experts_native`, ring-bounded streamed groups, no MMQ gather buffers) while GPU 0 runs `fz_staged` concurrently over NVLink P2P. |
| **Exchange & async overlap** | `STRATA_EXCHANGE_ROTATE=1`, `STRATA_ADAPT_ASYNC_D2H=1`, `STRATA_PEER_ASYNC=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1` | Soft-commit exchange rotation avoids host memcpy on adaptive swaps (25–28 GB avoided per session); async D2H and async peer submit thread drop `peer submit` from `1.4–2.2` → `0.01 ms/win`, `peer wait` to `0.05–0.30 ms/win`, and `adapt join` from `0.8–1.0` → `0.00–0.02 ms/win`. |
| **Adaptive cache retention** | `STRATA_ADAPT_RANK_PRIOR=4`, `STRATA_ADAPT_LONG_DECAY=0.98` | Preserves high-ranked experts and extends adaptive decay after 512 tokens (+3.3–6.0% sustained hit rate). |
| **CPU Q8 AVX2 & pool** | `STRATA_Q8_CPU_PAIR=1`, `STRATA_POOL_FUSE_QH=1` | Fuses Q8_0 gate/up activation loads on AVX2/FMA and fuses Q/H quantization into pool tasks (updated for v0.2.16 `STRATA_OWN_CPU_QUANT=1`). |
| **Turing CUDA decode & verify** | `STRATA_Q8_LOADX=1`, `STRATA_EXPERT_Q8_V2=1`, `STRATA_PRECAPTURE_MAX_T=6`, `STRATA_COMBINE_DIRECT=1`, `STRATA_TSUM=1`, `STRATA_GR_Q8_PFS=1`, `STRATA_GR_Q32_G=2`, `STRATA_FUSE_HEAD_GR=1`, `STRATA_QFUSE=1`, `STRATA_PA_V2T=1` | Multi-column Q8_0 activation reuse across `ROWS` (`STRATA_Q8_LOADX=1`, from `Strata-2080TI` `c9b001b`, MIT: `T=4` dense/head GEMVs −21% to −37%, bitwise identical), grouped Q8 GPU weight reuse, pre-captured verify graphs, direct combine without intermediate copy, register-staged Turing QSA prefill attention, and fused Q8 head/GR kernels. |
| **Cold startup I/O** | `STRATA_UNBUFFERED_LOAD=1` | Uses Linux kernel AIO + `O_DIRECT` during startup fills/RAM copy instead of page-cache-thrashing `mmap`, cutting cold startup from **~220 s → 133 s** with zero runtime impact (all experts stay resident). |

## Measured End-to-End Results

All measurements taken on the dual RTX 2080 Ti 22 GB rig above with Qwen3.8-Flash-Next Q8_0, MTP 4, INT8 K/V (32K resident), 256K max context, and thinking sampler (`xhigh`).

| Metric | Pre-Wave 1/2 Control (v0.2.13) | Wave 1/2 `strata-opt-v2` (v0.2.13) | Current v0.2.17 `strata-0217-opt-v2` (`STRATA_PF_PEER_OWN=1` + `STRATA_UNBUFFERED_LOAD=1`) |
| --- | --- | --- | --- |
| **Experts in VRAM (GPU 0 + GPU 1)** | 6,907 (2,742 + 4,165) | 6,907 (2,742 + 4,165) | **6,917** (2,747 + 4,170) |
| **Free VRAM after load (GPU 0 / GPU 1)** | ~645 / ~205 MiB | 645 / 205 MiB | **659 / 303 MiB** |
| **Cold start (RAM complement: pin + copy)** | ~183 s (`78 s` pin + `105 s` mmap) | ~183 s (`78 s` pin + `105 s` mmap) | **84 s** (`28 s` pin + `56 s` `O_DIRECT` AIO) |
| **Cold start (end-to-end first reply)** | ~219–222 s | ~219–222 s | **128.9 s** (−41%) |
| **`warm` TTFT / decode** | 7.34 s / 29.7 tok/s | 0.83–0.89 s / 36.7–49.0 tok/s | **0.755 s / 46.2–51.2 tok/s** |
| **`agent2k` (2048t) decode / wall** | 42.2 tok/s (50.9 s) | 45.7–47.0 tok/s (46.0 s) | **47.71 tok/s** (**45.27 s**; 48.7 thinking, 1,628/1,647 handoff reused in 277 ms) |
| **`long8k` (~7.8K tok, 1 chunk) prefill** | 1,092.3 tok/s | 1,075.7–1,078.7 tok/s | **1,108.7 tok/s** engine (`7.02 s` TTFT) |
| **`long9k` (9,338t, 16K auto chunk)** | — | — (`721.9` at 8K chunk) | **1,192.8–1,195.4 pp** (`7.87 s` TTFT) / **47.1–48.2 dec tok/s** |
| **`long15k` (15,027t, 16K auto chunk)** | — | — (`1,135.6` / `47.7` at 8K chunk) | **1,344.6–1,348.0 pp** (`11.23 s` TTFT) / **54.2–55.1 dec tok/s** |
| **Decode `GPU-reach wait` / `peer submit` / `adapt join`** | 14.5–16.4 / 1.4–2.2 / 0.8–1.0 ms | 13.9–15.4 / 0.01 / 0.00–0.03 ms | **14.9–15.9 / 0.01–0.02 / 0.00–0.01 ms** |
| **Expert file-tier reads (warm/long)** | 0.0 MB | 0.0 MB | **0.0 MB** |

### Why `STRATA_PF_PEER_OWN=1` Mattered on v0.2.16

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
- `STRATA_Q8_CPU_PAIR=1 STRATA_POOL_FUSE_QH=1 ./build/native_arithmetic_parity` & `STRATA_POOL_FUSE_QH=0` (`STRATA_POOL_DEP=1`) — **4,948,992 finite bitwise comparisons passed** each
- `./build/file_expert_source_test --rotation-gpu` — **PASS**
- `./build/file_expert_source_test --resident-gpu` — **PASS**
- `./build/file_expert_source_test --peer-gpu` — **PASS** (6/6 physical 2-GPU exchange & residency cases)
- `./build/native_multi_parity` — **0 failures** (including direct combine bitwise checks)
- `STRATA_TSUM=1 STRATA_Q8_LOADX=1 ./build/mmvq_multi_parity` (and `STRATA_TSUM=0`) — **148,480 / 148,480 outputs compared, 0 differ bitwise**
- `STRATA_TSUM=1 STRATA_Q8_LOADX=1 ./build/q8_gemv_bench --cols 2,3,4,5 --iters 80 --bw 616` — `T=4`: `GDN qkv` `90.6 → 56.8 µs` (−37.3%), `GDN gate` `55.9 → 35.6 µs` (−36.3%), `GDN/QSA out` `53.7 → 34.9 µs` (−35.0%), `QSA q` `87.2 → 67.4 µs` (−22.7%), `head` `1671.4 → 1317.3 µs` (−21.2%)
- `STRATA_TSUM=1 STRATA_GR_Q8_PFS=1 STRATA_GR_Q32_G=2 ./build/gr_parity` — **0 failures** (including `STRATA_HC_Q8 + q8_inject + STRATA_TSUM`)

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
    "--expert-profile", "<profile-dir>/learned.bin",
    "--expert-cache", "auto",
    "--resident-budget-gib", "104",
    "--kv", "int8",
    "--max-context", "262144",
    "--vram-reserve-mib", "800",
    "--prefill", "auto:16384",
    "--adapt-every", "8",
    "--adapt-swaps", "24",
    "--peer-adapt-swaps", "16",
    "--peer-device", "1",
    "--peer-reserve-mib", "1200",
    "--mtp", "<mtp-dir>/rt",
    "--draft", "mtp",
    "--aux-cpus", "auto"
  ],
  "env": {
    "STRATA_UNBUFFERED_LOAD": "1",
    "STRATA_Q8_LOADX": "1",
    "STRATA_Q8_CPU_PAIR": "1",
    "STRATA_PEER_HOT_FIT": "1",
    "STRATA_ADAPT_OVERLAP": "1",
    "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
    "STRATA_EXPERT_Q8_V2": "1",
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
    "STRATA_PF_PEER_STREAM": "0.35",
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
    "STRATA_GR_Q32_G": "2",
    "STRATA_FUSE_HEAD_GR": "1",
    "STRATA_SMALL_UNR": "3",
    "STRATA_MMVF_ROWS": "1",
    "STRATA_ADAPT_LONG_DECAY": "0.98"
  },
  "sampling": {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0
  },
  "host": "127.0.0.1"
}
```

Full chronological experiment log and rejected/reverted probes: [TO_TEST.md](../TO_TEST.md).
