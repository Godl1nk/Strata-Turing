> **Strata Turing Fork — Dual RTX 2080 Ti 22 GB (`sm_75`) · Based on Strata v0.2.44 (engine `0.1.96`)**
>
> **Credits:** All credit for Strata goes to the original author ([Niko1221/Strata](https://github.com/Niko1221/Strata)) and upstream contributors. The Turing and dual-2080 Ti optimizations in this fork were built with AI coding assistants (**Astra**, **Neon**, and **Opus**) — I set the direction and goals, ran the tests, and validated everything on my own hardware.
>
> **Opt-in by design:** Qwen engine additions sit behind environment variables or flags (leave them unset for upstream `v0.2.44` behavior). NemoChonk additions include native Turing (`sm_75`) kernels, prefix-cache improvements, and loopback hardening.
>
> Full benchmarks, config, and flag guide: **[docs/DUAL_2080TI_Q8_BENCHMARKS.md](docs/DUAL_2080TI_Q8_BENCHMARKS.md)** · Experiment log (including rejected ideas): **[TO_TEST.md](TO_TEST.md)**

### What This Fork Is Built For

Running **Qwen3.8-Flash-Next (Q8_0)**, **Qwen4-35B-A3B (Q8_0)**, and **Mistral 5 NemoChonk-Nano-95B-A7B (UD-Q8_K_XL / MXFP4)** at full quality on an older dual-GPU workstation without cutting precision or shrinking context:

- **GPUs:** 2× modded RTX 2080 Ti 22 GB (Turing `sm_75`), PCIe 3.0 x16 + x16 with an active NVLink bridge (`NV2`, 2× 25.78 GB/s)
- **CPU & RAM:** Xeon E5-2696 v3 (18 cores / 36 threads, AVX2), Huananzhi X99-TF, 128 GB DDR3-1866 ECC, Kingston NV1 500 GB NVMe
- **OS & Build:** CachyOS Linux (`7.3.1-1-cachyos`), NVIDIA `615.78.08`, CUDA `13.5`, GCC `16.2.1`
- **Model settings (unchanged quality):**
  - **Qwen3.8-Flash-Next Q8_0** (~119.5 GiB experts): **MTP-4** drafting, **INT8 KV** (`32K` VRAM, up to **256K** context)
  - **Qwen4-35B-A3B Q8_0**: **MTP** drafting, **INT8 KV**, up to **1M** context
  - **NemoChonk-Nano-95B-A7B (UD-Q8_K_XL / MXFP4)**: **MTP-3** adaptive drafting, **Q8_0 KV** up to **512K** context, BF16 vision encoder, **48** priority prefix checkpoints, **16 GiB** RAM conversation cache + `/dev/shm` shutdown spill
- **Ready-to-use files:** [profiles/strata-qwen.json](profiles/strata-qwen.json) (sanitized server config) · [profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin](profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin) (pre-ranked expert profile)

### Highlights (Measured on the Rig Above)

| Workload | Before (Baseline) | Now (v0.2.37 + Fork Stack) | What You Actually Notice |
| --- | --- | --- | --- |
| **Cold startup (`Qwen3.8-Flash` Q8_0)** | ~220 s | **~130 s** (−41%) | Direct unbuffered / layer-wave loading stops page-cache thrashing |
| **Long prompt reading (`Qwen3.8-Flash` Q8_0)** | `1,313–1,350 tok/s` | **1,645–1,930 tok/s** (+25% to +40%) | Turing FP16 Tensor Cores speed up attention scoring & projections |
| **Long prompt reading (`Qwen4-35B` Q8_0, 1M ctx)** | `4,168 tok/s` (35K) · `3,986 tok/s` (244K) | **5,329 tok/s** (35K) · **5,610 tok/s** (68K) · **5,356 tok/s** (220K) | Up to **+34.7%** faster; beats 4-bit vLLM on the same 2× 2080 Ti |
| **Medium prompts & follow-ups (`Qwen3.8-Flash`)** | `2.62–7.53 s` fresh · `3.60 s` follow-up | **0.99–3.69 s** fresh · **1.19 s** follow-up (**2–3.2× faster**) | Both GPUs and CPU share the work instead of stalling on one PCIe link |
| **Sustained decode (`Qwen3.8-Flash` Q8_0)** | `29.7–42.8 tok/s` | **53.6–61.2 tok/s** typical (mean **57.4**, peak **67.6**, **98.4** on repeated code) | Static slices + peer-aware Haswell L3 prefetch (`39.9%` hit rate, `+4–5%` frozen / `+32%` live) + layer-0 prefetch (`+0.6%`), faster Turing & AVX2 kernels, cross-turn suffix reuse |
| **Sustained decode (`Qwen4-35B` Q8_0, 1M ctx)** | `119.1–155.3 tok/s` (`0.24–0.37 ms` commit) | **126.8–163.7 tok/s** (`+0.3%` to `+6.5%`, `0.04–0.06 ms` commit; up to **197.7** with disk suffix cache) | Async split commit, per-layer AR, P2P handoff, and `STRSFX02` disk suffix persistence on `--layer-split` (bit-exact greedy parity) |
| **Long 200K-token coding sessions** | Frequent `8–144 ms` NVMe stutters & `15–20 tok/s` phase-switch stalls | **0.02 ms/window** NVMe overhead · **+9–10 pp** cache hit on `edit ↔ thinking` switches (`+20.4%` tok/s) | Smooth speed up to 203K context without cache lock-in cliffs |
| **Resume after model swap (`llama-swap`)** | `17.8 s` full re-prefill (22K chat) | **0.96 s** total (**18.5× faster**, **0 bytes** written to SSD) | Conversations flush to `/dev/shm` RAM disk on unload |
| **1080p image encoding (`1,008` tokens)** | `6.5–7.0 s` on CPU | **0.35 s** (**18–20× faster**, `0.999999` cosine match) | Streams vision weights onto GPU 1's idle scratch with 0 expert slots lost |
| **NemoChonk-Nano-95B DSA prefill & decode** | `1,645` (16K) / `1,517` (64K) pp · `78–116` MTP3 dec · `10 s` warm TTFT cliffs | **`1,706–1,770`** (16K, `+3.7–4.1%`) / **`1,587 tok/s`** (64K, `+4.6%`) · **`85–125 tok/s`** MTP3 dec (`+7.6–8.9%`) · **`0.3–1.5 s`** warm TTFT | Pre-unpacked FP32 SMEM MQA-16 (`Q8_0`/`Q4_0`), batched `T=2..6` shared-key DSA indexer, `R=2` K-quant/BF16 GEMV, MTP KV-only catchup & dynamic AVX2 W2 |

### What Was Added (Plain-English Summary)

- **Turing FP16 Tensor Cores for prefill (`Qwen` & `NemoChonk`):** Turing lacks BF16/TF32 Tensor Cores, so several prefill stages fell back to slow FP32 math. Porting FP16 Tensor-Core kernels to `sm_75` (`STRATA_BF16_TC=1`, `STRATA_SELECT_F16=3`, `STRATA_GDN_TC=1`, and NemoChonk's 64×64 WMMA DSA indexer + warp-fast top-k) cut prompt times by **25–40%** on Qwen and **3.5–3.7×** on NemoChonk attention selection.
- **No more decode cliffs or NVMe stutters:** Added zero-dependency Linux `io_uring` reads (`2.24×` faster NVMe), upgraded the PLE row cache to 3-bit Clock replacement, and extended prefetching across suffix drafts (`0.02–0.08 ms/window` at 76K–203K context).
- **Smarter expert caching across coding & thinking phases:** `STRATA_ADAPT_SHIFT=1` makes expert scoring window-size invariant and relaxes swap hysteresis during real hit-rate drops, recovering **+9–10 pp** VRAM hit rate (up to **+20.4% tok/s**) on `edit ↔ thinking` phase transitions.
- **Fewer repeated reads and more experts on the GPU (opt-in):** `STRATA_NC_EXPERT_PLAN=1` gives each NemoChonk layer expert slots by learned use and lends the least used ones to a long chat first (expert hit `95.9% → 98.8%` at 150K tokens, reading `2–7%` faster, no proven change in writing speed). `STRATA_EXACT_REPLY_IDS=1` keeps a reply as the tokens the model wrote, so the next turn does not read it again. `--conversation-cache-slots 16 --prompt-cache 12 --prompt-cache-spread` lets eight chats take turns on one loaded Qwen model: tokens read again fell from `120,496` to `9,644` on Qwen4-35B and from `96,808` to `9,648` on Qwen3.8.
- **Faster dual-GPU & CPU decode:** Turing-tuned Q8 kernels (`STRATA_EXP_MODE=8`, `STRATA_Q8_LOADX=1`), NVLink P2P decode scatter (`STRATA_P2P_DECODE_SCATTER=1`), peer-aware Haswell L3 prefetch (`STRATA_L3_PF=1`, `STRATA_L3_PF_TOP=6`, `STRATA_L3_PF_L0=1` — skips GPU-1 peer experts in router votes, `39.9%` exact miss hit rate + `10.0%` layer-0 inter-window hit rate), fused AVX2 quantization + barrier reduction (`STRATA_KQ256=1`, `STRATA_POOL_DEP_FUSE=1`, `STRATA_Q8_NT8=1`), and fingerprint-validated disk suffix persistence (`STRATA_SUFFIX_CACHE=1`, `STRATA_SUFFIX_DELTA=1`, `STRATA_SUFFIX_CACHE_PATH` for `--layer-split`, `STRSFX02` header with `model_fp` & vocab bounds).
- **NemoChonk-Nano-95B Turing & multi-turn stack:** Native `sm_75` FP16-TC dense & MXFP4 grouped WMMA (`7.26×` vs scalar), `R=2` rows/warp K-quant & BF16 decode GEMV (`M=2..8, N>=1024`), single-pass shared-key `T=2..6` DSA indexer scorer, pre-unpacked FP32 SMEM in `k_mqa_attn_mqa16` (`Q8_0`/`Q4_0`), MTP KV-only prefill/catchup fast path, deterministic batched multi-block `T=1..6` DSA radix Top-K, dynamic cache-line-aligned AVX2 W2 work-stealing + zero-block skip, double-buffered async startup H2D (`−5.6%` reload), 48-slot priority prefix checkpoints + prefix-miss diagnostics, 16 GiB host-RAM conversation parking, split-checksum live-first `/dev/shm` shutdown spill (`NCSPIL04`, async parked restore), probe-before-encode image prefix skipping (`80.5×` faster post-restart on 18-image chats), opt-in background BF16 vision weight preload (`STRATA_NC_MMPROJ_PRELOAD=1`, `−4.0 s` first-image stall), and opt-in full-size DSA search groups for chats longer than half of `--ctx` (`STRATA_NC_DSA_TILE64=1`, about `1.28×` faster reading at 262K–278K with `--ctx 524288`).
- **Zero-SSD-wear prompt persistence, GPU vision & video:** `STRATA_SPILL_ON_SHUTDOWN=1` / `--conversation-spill-persist` (single-GPU and `--peer-device`, plus NemoChonk's `/dev/shm` spill; not active on `--layer-split`) parks active chats to `/dev/shm` on unload (now off in our live setup: `STRATA_DROP_CACHE_ON_EXIT=1` gives the model files' cache back at every stop instead, and nothing of a chat stays in RAM); `STRATA_VISION_GPU_STREAM=1` streams single/batched images (`VENC`/`VENCB`) and sampled video frames (`video_url` with per-frame token caps) onto idle GPU scratch with zero expert slots lost.
- **Even dual-GPU wear across starts (`STRATA_GPU_FLIP=1`):** opt-in server switch that randomly draws `0,1` vs `1,0` once per start across two identical NVIDIA cards (layer splits and `--peer-device`), spreading heat and wear with identical VRAM mirroring and matched speed across Qwen3.8, Qwen4-35B, and NemoChonk.

**Validation:** Built and tested on Linux CUDA `sm_75` (C++/CUDA unit & parity suites including `nv_defaults_test`, `adapt_history_test`, `adapt_shift_test`, `suffix_drafter_test`, `nc_unit_test`, Python serve/vision/video tests, `check_no_ggml` + `check_no_mmq`, and live dual-2080 Ti serving). HIP, SYCL, and Metal backends were not built or tested on this machine.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc, and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0, BF16 |
| **Meta** | INT4-Q4\_K (14.61 GiB) |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Full quality (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Smaller setups (40 GiB VRAM + RAM) |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB) and **Vision** (1.62 GiB).

Starts on an 8 GiB graphics card with RAM or SSD overflow, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.44-windows-x64-setup.exe` · `Strata-0.2.44-linux-x86_64.AppImage` · `Strata-0.2.44-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

