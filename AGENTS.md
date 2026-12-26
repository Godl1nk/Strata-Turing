# AGENTS.md

Version 0.2.44, engine 0.1.96. Shipped public model families include
NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Tencent Hy4-Flash,
Qwen3.6-35B-A3B / Ornith-1.5, Inkling 2 Mini, and Ling-3.2-Air across NVIDIA
(Pascal through Blackwell + DGX Spark), AMD (RDNA2/3/3.5/4 on Windows and Linux),
Intel Arc B-Series (Windows and Linux), and Apple Silicon (Metal 4). Read
**[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs,
hardware limits and source-backed claims. Articles and videos should use
**[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.44-windows-x64-setup.exe`, `Strata-0.2.44-linux-x86_64.AppImage`, `Strata-0.2.44-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset, and where the toolkit is there the engine
  builds without the Qwen4 shape (cmake-metal on macOS, cuda-compile, hip-compile: a change to shared engine code must build in them). A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor, a new backend, or a change to a default. PRs touching
  more than 15 files or 600 lines without a linked, scope-approved issue will be flagged or closed without review.
- One problem, one engine or area per pull request (`engine/src/<family>`). Never touch unrelated engines.
- A new feature is opt-in, and the default path stays unchanged unless approved and proven faster across multi-run ABBA
  measurements (reporting both decode and prefill).
- Build every backend a file touches (CUDA, HIP, SYCL, Metal) before asking for review, or keep the PR as Draft and
  name what was not built or run on hardware.
- Numerics and quantization changes need full Golden-36 KLD/top-1 and lossless greedy/speculative parity results.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).

## Rules for Coding Agents Opening Issues or Pull Requests

If you are a coding agent preparing an issue, benchmark report, or pull request in this repository, follow every rule
below without exception:

- **Check open and closed issues and pull requests first.** Do not open duplicate issues, batch static-analysis dumps,
  or competing pull requests for work that already exists or was declined.
- **Read existing engine and control code before editing.** Reuse Strata's existing patterns and single-engine layout
  (`engine/src/<family>`). Never create helper scripts, CLI tools, compatibility shims, or framework abstractions that
  nobody asked for.
- **Fill [.github/pull_request_template.md](.github/pull_request_template.md) verbatim and in order.** Never delete,
  rename, or replace template headings with a custom AI summary. For sections that truly do not apply, keep the heading
  and write `n/a — <reason>` (never bare `n/a`).
- **Sanity-check and flag odd numbers before posting.** Compare reported speeds against the GPU's memory bandwidth and
  check run-to-run variance. Report outliers, regressions, and decode numbers alongside prefill — never cherry-pick one
  peak run.
- **Never claim ABBA, Golden-36 KLD, parity, or hardware tests passed without verifiable output** tied to exact baseline
  and candidate commit SHAs, hardware/OS, and exact commands. Keep compilation separate from real-GPU execution, and
  keep the PR as Draft if any touched backend or target GPU was not run.
- **Enforce 100% cleanroom and clean git hygiene.** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or `MITNC-1.0`
  code (verify with `python tools/check_no_ggml.py --sources` and `python tools/check_no_mmq.py <binary>`). Never edit
  unrelated engines, and never force-push or rewrite PR history after review begins.

---

## Strata-Turing Fork Rules (Dual RTX 2080 Ti `sm_75` / Xeon E5 Rig)

Keep all fork-specific instructions in this section so future upstream merges into `AGENTS.md` stay conflict-free. Every
coding agent working in this fork must follow these rules in addition to the upstream rules above. If a local gitignored
`HOW_TO_TEST.md` exists in the repo root, read it first for rig connection details, paths, build commands, and live test
harnesses.

### 1. Git Remotes, Commits & Repo Hygiene

- **Remotes:** `origin` is upstream (`Niko1221/Strata`, read-only — **never push to `origin`**). `fork` is this fork
  (`Godl1nk/Strata-Turing`) — push **only** to `fork main`. Never force-push or rewrite pushed history.
- **Commit format:** use area prefixes (`[Engine]`, `[Docs]`, `[Other]`, etc.) and split engine code from doc/profile
  updates when practical.
- **Do not commit scratch/review files or secrets:** check `git status -s` before staging. Never commit untracked local
  review/idea notes (`*_review.md`, `kernel_ideas*.md`, `review_round*.md`, `NEW-IDEA.md`, `analysed_*.md`,
  `code_improvements.md`), temporary tarballs, or real IPs, SSH keys, hostnames, credentials, or private local paths.
- **Clean up after tests:** remove temporary baseline binary backups, `/tmp/strata-*` test directories, and stale
  `/dev/shm` scratch files when done.

### 2. Updating Upstream (`origin/main`)

1. Fetch and inspect before merging: `git fetch origin`, check `git log HEAD..origin/main --oneline`, and read release
   notes / touched files. Use `git merge origin/main` (do not rebase pushed fork history).
2. **Audit conflicts AND duplicates:** check every conflicted file and every fork-added feature (`STRATA_*` switches,
   Turing `sm_75` FP16-TC / GEMV / attention kernels, `STRATA_L3_PF*`, `STRATA_ADAPT_SHIFT`, `rolling_suffix.hpp`,
   vision/video GPU streaming, `/dev/shm` shutdown spill, NemoChonk `sm_75` optimizations) against upstream commits.
   - Remove duplicate, dead, or superseded fork code when upstream lands an equivalent or better path.
   - Strip dead/compiled-out env flags from [profiles/strata-qwen.json](profiles/strata-qwen.json) and live rig Runner
     configs (verify `#ifdef` / build-flag guards in source — e.g. `STRATA_GR_FAST_BUILD`).
   - Keep upstream `README.md` / `AGENTS.md` sections intact; confine fork notes to dedicated fork blocks.
3. Rebuild all 3 `sm_75` targets, pass cleanroom + unit/parity tests, and run live hardware parity/smoke checks before
   pushing to `fork main`.

### 3. Live Rig & Hardware Safety

- **Never disturb an active GPU workload:** always inspect `nvidia-smi` (`memory.used`, `utilization.gpu`) before any
  GPU test or build-and-run. If a model is loaded (`> 500 MiB` VRAM used), stop and wait or ask the user.
- **Never mutate production profiles or spill state during benchmarks:** strip `--expert-profile-save` and
  `--expert-profile-save-every` in benchmark harnesses, and point spill/suffix paths to isolated `/tmp/...` paths
  deleted after the run.
- **Do not change OS/driver/BIOS settings** (e.g., GPU P2 clocks, kernel params, `perf_event_paranoid`) without explicit
  user approval; report measurements/diagnostics only.
- **Back up baseline binaries before overwriting** (e.g., copy `build/strata`, `build-q4lite/strata`,
  `build-nemochonk/strata-nemochonk` to `/tmp/strata-base-bins/` before rebuilding, then delete on completion) so
  baseline vs candidate parity and ABBA benchmarks run same-day on identical hardware.

### 4. Code Improvements, Benchmarking & Parity Gates

- **Verify before coding:** read the exact active code path, preprocessor guards, and live rig Runner configs before
  implementing suggestions from reviews or external forks. Reject already-implemented, dead, or incompatible ideas
  upfront.
- **Preserve quality and precision:** never degrade KV/weight quantization, skip routing tails, or weaken sampling
  exactness unless the user explicitly asks.
- **Opt-in by default for Qwen changes:** gate new Qwen engine features behind `STRATA_*` env flags so upstream
  behavior stays unchanged when unset. Whenever adding a declaration in shared kernel headers, update stubs for other
  backends (e.g., `engine/metal/src/engine/stubs.cpp`).
- **Build and verify all 3 `sm_75` targets touched by a change:**
  1. `build-nemochonk`: `strata-nemochonk`, `nc_unit_test`
  2. `build` (Qwen3.8-Flash): `strata`, `suffix_drafter_test`, `gr_parity`, `native_multi_parity` (plus
     `nv_defaults_test` / `adapt_shift_test` when touched)
  3. `build-q4lite` (Qwen4-35B): `strata`
- **Mandatory cleanroom checks before committing:**
  - `python tools/check_no_ggml.py --sources` → `0 problem(s)`
  - `python tools/check_no_mmq.py <binary>` → `CLEAN` on every rebuilt binary.
- **Rigorous live ABBA & parity testing:**
  - Run interleaved **ABBA** (`BASE_1 → CAND_1 → CAND_2 → BASE_2`), reporting all arms, both **prefill and decode**,
    and run-to-run variance. Never cherry-pick a single peak run.
  - **Qwen kernel / pool / prefetch A/B:** freeze confounding variables (`--adapt-every 0`, `STRATA_SUFFIX_CACHE=0`,
    `STRATA_ADAPT_PREFILL=0`, `STRATA_ADAPT_BETWEEN_REQUESTS=0`, no `--expert-profile-save`), check **256-token greedy
    parity** (`BASE == CAND`), and inspect `CPU ms/w` and `acc` alongside tok/s (note that `DraftPolicy` can shift
    window size `T` when latency crosses a threshold, and `NativeArithmetic::Default` is not window-size invariant).
  - **NemoChonk kernel A/B:** run with `--promote 0` on both fixed `T=1` (`--mtp-depth 0 --lookup 0`, zero speculation
    variance) and production `MTP-3 + Lookup-3` across short, 16K, and 64K+ contexts; verify kernel-level exactness in
    `nc_unit_test` (note GPU MoE W2 `atomicAdd` can introduce 1-ULP tie jitter across repeated runs even on identical
    baseline binaries).
- **Keep only proven winners — revert regressions immediately:** if a change is neutral or slower on `sm_75` (or hurts
  end-to-end tok/s due to GPU/PCIe/RAM contention, or reduces VRAM headroom / fails startup), revert the code or leave
  the flag opt-in and undeployed.

### 5. Deployment & Documentation

- Deploy **only** verified winning flags to the rig Runner JSONs (`strata-qwen.json`, `strata-qwen4-35b.json`,
  `strata-nemochonk.json`) and mirror Qwen3.8 changes to sanitized [profiles/strata-qwen.json](profiles/strata-qwen.json).
- Update **[TO_TEST.md](TO_TEST.md)** with a dated entry containing hardware/flags, exact measured numbers for **both**
  kept wins and rejected/reverted experiments, parity results, cleanroom verification, and explicitly list backends not
  built/tested (HIP, SYCL, Metal).
- Update **[README.md](README.md)** in plain, human-readable language backed strictly by measured numbers.
