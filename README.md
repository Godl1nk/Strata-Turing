> **Fork Highlights — Dual RTX 2080 Ti 22 GB (`sm_75`) · Qwen3.8-Flash-Next Q8_0 (v0.2.27 / engine `0.1.74.2`)**
>
> **Disclaimer & Credits:** All credit for Strata goes to the original Strata developer ([Niko1221/Strata](https://github.com/Niko1221/Strata)) and upstream contributors. The Turing / dual-RTX 2080 Ti fork optimizations here were written with AI coding models (**Astra**, **Neon**, and **Opus**) — I steered the direction, set the goals, and ran hardware validation on my rig.
>
> All engine changes in this fork are **opt-in** via environment variables or flags (default upstream Strata v0.2.27 path stays unchanged when unset). Full benchmarks, parity tests, flags, and sanitized config: **[docs/DUAL_2080TI_Q8_BENCHMARKS.md](docs/DUAL_2080TI_Q8_BENCHMARKS.md)** · Full experiment log: **[TO_TEST.md](TO_TEST.md)**.

### Rig Specs & Strata Profile
- **GPUs:** 2× NVIDIA GeForce RTX 2080 Ti 22 GB (modded VRAM, Turing `sm_75`, VBIOS `90.02.42.00.F9`), symmetric PCIe Gen3 x16 + x16, active NVLink bridge (`NV2`, 2× 25.78 GB/s P2P)
- **CPU:** Intel Xeon E5-2696 v3 (Haswell-EP, 18 cores / 36 threads, 45 MiB L3 cache, AVX2 + FMA, all-core turbo unlock up to 3.8 GHz + undervolt)
- **Motherboard:** Huananzhi X99-TF (single-socket LGA2011-3)
- **RAM:** 128 GB (4× 32 GiB) Samsung `M386B4G70DM0-CMA4` DDR3-1866 ECC (quad-channel, ~45–55 GB/s real read bandwidth)
- **Storage:** Kingston NV1 500 GB NVMe (`KINGSTON SNVS500G`, PCIe Gen3)
- **OS & Toolchain:** CachyOS Linux (kernel `7.3.1-1-cachyos`), NVIDIA driver `615.78.08`, CUDA `13.4` (`nvcc 13.4.92`), GCC `16.2.1`
- **Model & Quality Settings:** Qwen3.8-Flash-Next **Q8_0** (Unsloth, ~119.5 GiB experts), **MTP 4** (`--spec 4 --spec-min-p 0.45 --mtp-window 4096`), **all-INT8 K/V** (`--kv int8 --kv-resident 32768`), **256K context** (`--max-context 262144`), `--peer-device 1`, `--resident-budget-gib 104`, `--prefill auto:16384`, elastic CPU vision (`--vision`, 0 MiB VRAM), thinking sampler (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort="xhigh"`)
- **Ready-to-Use Strata Profile & Config:**
  - Expert profile (48×512 ranked Q8_0 pairs, 193 KB): **[profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin](profiles/qwen3.8-flash-next-q8-dual2080ti-learned.bin)** (pass to `--expert-profile` and `--expert-profile-save`)
  - Sanitized server config (all live opt-in flags + vision + sampler): **[profiles/strata-qwen.json](profiles/strata-qwen.json)**

### Measured Results (Same Rig & Q8_0 Quality Settings)

| Metric | Pre-Wave 1/2 (v0.2.13) | This Fork (v0.2.27 / engine `0.1.74.2` + opt-in stack) |
| --- | --- | --- |
| **Cold startup (ready / first reply)** | ~219–222 s (`183 s` RAM pin+copy) | **129–131 s** (−41%; `O_DIRECT` AIO) |
| **GPU expert residency & free VRAM (16K chunk)** | ~645 / ~205 MiB (8K chunk) | **6,976 / 24,576 slots (28.4%)** (`2,827` GPU 0 + `4,149` GPU 1); **241 / 127 MiB** free (`--vram-reserve-mib 450 --peer-reserve-mib 950`) |
| **Expert cache hit rate (multi-domain greedy / live `xhigh`)** | `41.6–51.2%` GPU 0 / `60.5–69.0%` combined *(v0.2.20 pre-cacheopt)* | **76.0% avg GPU 0 / 86.0% avg combined** across 6-turn cross-domain loop (peak **81.4% / 89.7%** on ZH, `4.4–4.8` steady swaps/win) · **82.3% GPU 0 / 90.6% combined** (live 3,972t `xhigh`, `1.92` CPU experts/layer) |
| **Decode speed (multi-domain greedy / live `xhigh`)** | `34.2–42.8 tok/s` *(pre-cacheopt greedy)* · `29.7 tok/s` *(v0.2.13)* | **57.66 tok/s** aggregate across 6-turn cross-domain loop (**48.8–67.6 tok/s**, +7.7% vs `53.55` control; `T4` ZH **60.4**, `T5` K8s **62.1**, `T6` CUDA **67.6**) · **55.6 tok/s** sustained live `xhigh` (`3,972t`, `temp=1.0`) |
| **Cross-request code boilerplate (`STRATA_SUFFIX_CACHE=1`, `STRATA_SUFFIX_DELTA=1`)** | `32.9 tok/s` (`3.71 tok/win`) · `63.7 tok/s` after `18×16K` churn | **40.6–46.7 tok/s** (+23% to +42%, up to `10.46 tok/win` at `T=12`) · **`98.4 tok/s` (+54.5%, `269/278` acc)** after `18×16K` resumed turns |
| **Medium-prompt & warm follow-up TTFT (`96–2,560t`)** | `2.62–7.53 s` fresh · `3.60 s` warm `+192t` *(v0.2.27 without staged peer/CPU)* | **0.99–3.69 s** fresh (**2.04×–3.18× faster**) · **1.19 s** warm `+192t` (**3.03× faster**, `STRATA_PF_PEER_STAGED_STREAM=0.50` + `STRATA_PF_PEER_CPU=1`) |
| **`long9k` / `long15k` (16K auto chunk, `xhigh`)** | — (`721.9` / `1,135.6` at 8K chunk) | **1,197.6 pp (`7.85 s`) / 1,350.3 pp (`11.18 s`)** · **51.5–52.9 dec tok/s** (`1,299.3 pp` on 12.6K v0.2.22 live; 40-round 34–37K soak median **56.3 tok/s**, 0 collapse) |
| **Vision encoding (`1920×1080`, `1,008` image tokens)** | `6,499–6,972 ms` *(18T AVX2 CPU, `+1.0 s` elastic reload)* | **`350–353 ms`** (**18.4×–19.9× faster** warm; `88 ms` on `512×512`; `STRATA_VISION_GPU_STREAM=1` on GPU 1 idle scratch, **0 expert slots lost**, `0.999999` mean cosine vs CPU) |
| **Expert file-tier reads (warm / long)** | 0.0 MB | **0.0 MB** (100% resident across VRAM + 93.06 GiB pinned RAM; `KV` 99.3–99.8% VRAM hit) |

### What Changed (Opt-In)
- **Expert cache hit-rate & adaptive warming (`STRATA_ADAPT_PREFILL=1`, `STRATA_ADAPT_CONT_KEEP=1`, `STRATA_ADAPT_MULT_GAIN=1.5`, `STRATA_CACHE_PIN_FRAC=0`, peer-aware `--expert-profile-save`):** Prefill routing counts seed `drive.d.usage` for one overlapped `adapt()` round on cold starts / major resets (`STRATA_ADAPT_PREFILL=1`), `STRATA_ADAPT_CONT_KEEP=1` preserves long-horizon adaptive usage across incremental multi-turn agent continuations (`+4.5` to `+9.6 pp` GPU 0 hit rate and up to `+16.7%` decode speed on turns 7–10), and `STRATA_ADAPT_MULT_GAIN=1.5` adds multiplicative swap hysteresis (`cand >= 1.5 * victim`) across GPU 0 and peer GPU 1 (`−38%` steady-state swaps/win, `+7.7%` aggregate cross-domain decode with `STRATA_GR_Q8_UP_COLS=16 STRATA_GR_Q8_UP_MODE=2`); unpins falsely locked `<25%` GPU 0 slots when peer GPU 1 is present; pairs with `--adapt-every 2 --adapt-swaps 48 --peer-adapt-swaps 32 --adapt-decay 0.92`, tighter reserves (`+121` permanent GPU slots), and peer-aware `--expert-profile-save`.
- **Persistent cross-request rolling suffix cache (`STRATA_SUFFIX_CACHE=1`, `STRATA_SUFFIX_DELTA=1`):** Ported from [strata-ampere](https://github.com/zongxinqian/strata-ampere) (`c97837249` / `a60ca2164`, MIT). 262K-token ring-compacted trigram index (~24 MiB RAM, 0 MiB VRAM, filters `kImagePad` on vision turns), lossless target-verified `T=12` lookup drafts across requests; `STRATA_SUFFIX_DELTA=1` commits only the new delta (+3-token trigram overlap) on resumed continuations so long multi-turn prefixes do not evict earlier code from the 262K ring (**+54.5%** after `18×16K` resumed turns).
- **Fused & staged dual-GPU prefill (`STRATA_PF_PEER_OWN=1`, `STRATA_PF_PEER_STAGED_STREAM=0.50`, `STRATA_PF_PEER_CPU=1`, `STRATA_PREFILL_CPU_SHARE_NT=32`, `STRATA_PF_PEER_STREAM=0.38`):** Runs GPU 1 directly on Strata's own fused native int8 prompt kernels alongside GPU 0 (`165 → 1,096–1,350 tok/s` long prefill, 0 MB NVMe reads, +95 MiB extra free VRAM on GPU 1), and extends peer PCIe streaming + CPU RAM offload into the `65–3,071` token staged zone (**2.04×–3.18× faster** medium-prompt and warm follow-up TTFT, bit-identical default when unset, `0/48` layer diff for `STRATA_PF_PEER_STAGED_STREAM=0.50` alone).
- **Zero-file-read dual-GPU residency & async swap overlap:** `STRATA_PEER_RESIDENT=1`, `STRATA_PEER_HOT_FIT=1`, `STRATA_PF_PEER_FIT=1`, `STRATA_PF_PEER_ROUTED=1`, `STRATA_EXCHANGE_ROTATE=1` (avoids 25–28 GB host memcpy), `STRATA_ADAPT_ASYNC_D2H=1`, `STRATA_PEER_ASYNC=1` (`peer submit` `0.01 ms/win`, `adapt join` `0.00–0.02 ms/win`), `STRATA_ADAPT_RANK_PRIOR=4`, `STRATA_ADAPT_LONG_DECAY=0.98`.
- **Turing CUDA & AVX2 CPU kernels + GPU-streamed vision (`STRATA_VISION_GPU_STREAM=1`):** `STRATA_EXP_MODE=8` (−19.1% `T=4` Q8_0 GPU expert kernel vs `STRATA_EXPERT_Q8_V2=1`), `STRATA_KQ256=1` (+5.2% 16T / +15.2% 1T AVX2 Q8_0 CPU experts over `STRATA_Q8_CPU_PAIR=1`), `STRATA_Q8_LOADX=1` (from [Strata-2080TI](https://github.com/fushengss/Strata-2080TI) `c9b001b`, MIT: −21–37% `T=4` Q8_0 dense/head GEMVs), `STRATA_PA_V2T=1`, `STRATA_PRECAPTURE_MAX_T=6`, `STRATA_COMBINE_DIRECT=1`, `STRATA_TSUM=1`, `STRATA_GR_Q8_PFS=1`, `STRATA_GR_Q32_G=2`, `STRATA_FUSE_HEAD_GR=1`, `STRATA_POOL_FUSE_QH=1`, `STRATA_UNBUFFERED_LOAD=1`, plus opt-in engine-embedded GPU-streamed vision (`STRATA_VISION_GPU_STREAM=1`: streams `mmproj-BF16.gguf` from host RAM into GPU 1's idle `PeerPrefill` scratch via `VENC`, **18.4×–19.9× faster** on `1080p` with **0 expert slots lost** and automatic CPU `strata-vision` fallback).
- **Verification:** Passed on CUDA `sm_75` + local Python (`ThinkingBudget` 26/26, `nv_defaults_test`, `adapt_history_test`, `suffix_drafter_test`, `mmvq_multi_parity` 148,480 bitwise checks, `native_arithmetic_parity` 4.95M bitwise checks on both `STRATA_POOL_FUSE_QH=1` and `STRATA_POOL_DEP=1`, `file_expert_source_test --rotation-gpu / --resident-gpu / --peer-gpu`, `native_multi_parity`, `gr_parity`, `kv_window_parity`, live `llama-swap` end-to-end serving). HIP/SYCL/Metal builds were not run.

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

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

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

<sub>Files: `Strata-0.2.27-windows-x64-setup.exe` · `Strata-0.2.27-linux-x86_64.AppImage` · `Strata-0.2.27-macos-arm64.dmg`</sub>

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
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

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
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

