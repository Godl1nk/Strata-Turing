# TO_TEST — the 2x RTX 2080 Ti 22 GB NVLink rig

Working plan for the uncommitted changes in this tree (updated 2026-11-11, on upstream 0.2.13 / engine 0.1.59,
commit dbb2d168 + the local sm_75 change set). Nothing here is measured on sm_75 yet
unless marked passed. When the rig is reachable, work top to bottom: correctness gates before speed, and the
two default changes (sections 1-2) decide whether they stay defaults or become opt-in before any PR
(CONTRIBUTING: a default changes only where it was measured faster).

Rig confirmed by owner: one Xeon E5-2696 v3 (all-core turbo, 40/40 undervolt), Huananzhi X99 TF Gaming,
4x 32 GB DDR3-1866, CachyOS, 2x RTX 2080 Ti 22 GB (modded) with an NVLink bridge. RAM has not arrived.
Model: Qwen3.8-Flash-Next, Unsloth Q8_0 pack (~188 GB), resident expert complement, int8 KV.

## 0. Build and boot checks

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_BUILD_TESTS=ON
cmake --build build -j
```

Upstream now bundles ggml in `third_party/strata-ggml`; the default build needs no llama.cpp checkout.
Build on the Xeon, or add `-DSTRATA_PORTABLE=ON` when building on a newer CPU for it.

- `nvidia-smi topo -m` — the two cards show NVLink (NV#), not PCIe, between them.
- Both cards report compute capability 7.5 and ~22 GiB (the pipeline default needs >= 18 GiB each).
- `lscpu`, `numactl --hardware` and the memory inventory — record actual cores, nodes and RAM speed. This is
  a single-socket system. Confirm four memory channels and each card's negotiated PCIe width under load.
- Serve baseline: `--kv int8 --max-context 32768 --vram-reserve-mib 1000 --prefill auto`, layer split,
  one request slot. Setup can choose `--resident-budget-gib 104` for 128 GiB Q8; this can hold the full CPU
  complement after excluding both GPU caches. Check the actual resident and file-read logs before changing it
  to `--resident-experts`. Use a draft model + `--spec 2` for the pipeline tests.
- For the full-expert Q8 reference, set `STRATA_ROUTE_TAIL_SKIP=0`. Budget-mode setup otherwise retains
  route-tail skipping, which omits some low-ranked expert work and changes answers (docs/QUANTS.md).

## Method (every A/B below)

- 5+ interleaved pairs, a fresh engine per arm; report medians and per-pair deltas. Match expert-cache slots
  for kernel comparisons. For capacity tests such as trimming, record each arm's actual slots and cache hits.
- Use the same prompt set in each arm, with a fresh engine or empty prompt cache. Record expert-cache hits
  and accepted draft tokens so different CPU work or drafting acceptance can explain timing changes.
- In-server timers (`STRATA_DECODE_TIMING=1`, `STRATA_PREFILL_TIMING=1`) over wall clock; nsys only to diagnose.
- Confirm the change is live from its startup log line BEFORE recording numbers (listed per section).
- Identity gate for anything called exact: 10 fixed prompts, greedy, fixed flags, token-for-token identical
  with the switch on and off, plus a 4K and a 20K prompt (the maintainers' "10 prompts + exact_pp 4K/20K"
  gate). Any difference = a bug, stop and bisect.
- Log every run: date, git rev, full flags, pack, context length, tok/s. Keep passed / failed / not-run apart.

## 1. sm_75 base table — DEFAULT CHANGE, verify first

Files: src/core/nv_defaults.cpp, nv_defaults_test.cpp, include/strata/core/nv_defaults.hpp,
sm75_series.hpp, tc_sm75.hpp; docs DETAILS.md / OLDER_GPUS.md.

On a rig whose visible cards are all 7.5 the engine now sets `STRATA_SM75_PERF=1` (the bitwise Turing
kernel series), `STRATA_EXPDEC=1`, `STRATA_QSA_ROWS=1` at startup. Stands on the authors' 2080 Ti / CMP 50HX
measurements, not ours.

- Log line: `strata: sm_75 (Turing): 3 exact speed switches on by default (STRATA_SM75_PERF=0 turns them off, as does STRATA_DEFAULTS=026...)`.
- `ctest -R nv_defaults_test` — passed locally already (no GPU needed).
- Identity gate: default vs `STRATA_SM75_PERF=0` (10 prompts + 4K/20K). Must be identical.
- A/B decode + prompt: default vs `STRATA_SM75_PERF=0`. If the stack wins, drop-one `STRATA_EXPDEC=0` and
  `STRATA_QSA_ROWS=0` to confirm each pays on this box.
- Decision: keep the default only if faster here; otherwise make the table opt-in before a PR.

## 2. Two-card pipeline — DEFAULT CHANGE, unmeasured schedule

File: src/program/generate.cpp (`sm75_pipeline_default_on`); docs MULTI_GPU.md / DETAILS.md.

Exactly two sm_75 cards with >= 18 GiB each + `--serve` + draft + `--spec 2+` + layer split now get
`--pipeline-windows 2` with the drafter on card 0 by default. Not a bitwise switch (a schedule); answers
stay the serial loop's up to CPU rounding. NOT measured on sm_75.

- Log line: `--pipeline-windows 2 is on by default for a layer split of 2 stages (two sm_75 cards with 18 GiB or more each)`.
- A/B: default vs `STRATA_SM75_PIPELINE=0` (same as `--pipeline-windows 0`). Decode tok/s, 5+ pairs.
- Also compare `STRATA_MTP_STAGE0=0` and `=1` with explicit `--pipeline-windows 2` in both arms. Otherwise
  `=0` raises the automatic pipeline threshold to three stages and silently changes two things at once.
- Watch: it disables itself with `--peer-device`, remote helpers, `--adapt-async`, and an explicit `--draft dflash2`
  without mtp fallback (upstream 0.2.12 rule — use `--draft mtp` for the cleanest pipeline A/B); `--batch` blocks it
  unless `STRATA_PW_WITH_BATCH=1`. Note which config you measured.
- Decision: if it does not pay, flip the default to opt-in (`STRATA_SM75_PIPELINE=1`) before any PR.

## 3. STRATA_SM75_MAX=1 — eight exact extras, opt-in

File: src/core/nv_defaults.cpp. Sets: `ADAPT_NOWAIT=1`, `ADAPT_LAG=2`, `ATTN_DAILY=1`, `SIDE_MIXER=2`,
`B6_MMVQ_ROWS=1`, `GU_SWIGLU=1`, `NO_MMVQ_ROWS2=1`, `CPU_IQ_ALL_EXACT1=1`. All bitwise on the cards where
they were measured; Turing speed unknown.

- Log line lists all eight names after the base three.
- Identity gate: MAX=1 vs unset — must be identical.
- A/B decode: MAX=1 vs unset (base table on in both). Then drop-one for any suspect:
  - `ADAPT_LAG=2` / `ADAPT_NOWAIT`: +7.9% on a DDR3 E5-2673 v3 + PCIe 3.0 x8 box (#906).
    Adaptive lag applies to serial decode; pipeline windows, batching and the peer tier bypass it.
    Do not combine with `STRATA_ADAPT_OVERLAP=1` (if tried: LAG=1, NOWAIT=0).
  - `CPU_IQ_ALL_EXACT1`: applies to selected i-quant formats on AVX2 CPUs without AVX-512. It does nothing
    for this Q8_0 expert pack (type 8), so do not expect its activation line or count it as a Q8 speedup.
  - `NO_MMVQ_ROWS2`: dense Q8_0 GEMVs one row/block (+1-4% on an A4000). `q8_gemv_bench` gives the kernel-level number.
  - `GU_SWIGLU`: fused gate/up+SwiGLU+q8_1 launch (sm_86 drop-one -0.8/-1.4). Applies to the split formats
    at n_embd 2560 with 80 dots/row.
- Decision: MAX stays opt-in regardless; write down which extras paid so a future default table can use them.

## 4. STRATA_GDN_KEYHEAD=2 — prompt DeltaNet recurrence on Turing, opt-in

Files: src/prefill/kernels.cu (`gdn_keyhead_ok`), gdn_rec_parity.cu; docs DETAILS.md / OLDER_GPUS.md.

The key-head kernel (3 value heads/thread, 2 barriers/token, 64 blocks) already runs on sm_80+ where its
64 blocks fit; `=2` allows sm_75 with plain copies (no cp.async). Occupancy gate stays (per_sm x sms >= 64;
a 2080 Ti has 68 SMs). Same bits. 1.28-1.57x on the recurrence on sm_80+ cards; Turing unmeasured.

- `build/gdn_rec_parity` — bit-for-bit vs the pipelined kernel (run FIRST).
- `build/gdn_rec_parity --bench` — the kernel A/B on this card.
- Engine A/B: prompt 4K / 20K / 128K tok/s, `STRATA_GDN_KEYHEAD=2` vs unset (`=0` forces the old kernel
  everywhere as a third arm if needed).
- Decision: if it pays, the parked FlashQLA-SM70-SM75 step 2 (subgroup port, STRATA_GDN_SUBGROUP) becomes
  worth implementing; if not, drop that idea.

## 5. STRATA_KQ256=1 on the Q8_0 pack — CPU expert rows, opt-in

Files: src/kernels/cpu/native_expert.cpp (gate/up dispatch now covers type 8), kq_avx2.cpp (unchanged),
native_expert_parity.cpp, native_arithmetic_parity.cpp; docs QUANTS.md.

- `ctest -R native_arithmetic_parity` — 8/8 passed locally (4,948,992 bitwise comparisons each), including
  the new (8,8) format and the KQ256=1 variant. Re-run on the rig's Xeons.
- `build/native_expert_parity --synthetic q8_0/q8_0` — gate AND down rows bit-for-bit vs ggml's dot for
  1..8 tokens, plus the 4-token timing print (new gate coverage; compile-checked locally, not run).
- Engine A/B on the Q8_0 pack: `STRATA_KQ256=1` vs unset, decode and prompt. Expectation: Q4_K was neutral
  in-engine (~1.4 tokens/group); the QUANTS.md table shows the old Xeons at 64% of RAM bandwidth at 3
  tokens/expert on Q8_0, so verify windows and prompt are where this can pay. `kq_cpu_bench` isolates it.
- Run the identity gate with the Xeon's AVX2/FMA build before timing.

## 6. Resident mode + memory layout — verify

- `--resident-experts` on the layer split: startup/runtime log must show expert blob reads from the file
  = 0 after warmup. The layer split excludes both caches from the RAM copy and saves evictions back over
  each card's host link. The Q8 experts total 119.5 GiB before cache exclusions. Actual RSS also includes
  buffers and backups of cache slots borrowed for prefill; measure it rather than assume 95-99 GB.
- The Q8 n-gram/PLE table is 50.7 GiB (54.4 GB), read from SSD for this baseline. The old 28.8 GB figure
  belongs to the IQ4_NL table. Record PLE I/O separately from expert file reads.
- Large prefill chunks can borrow GPU expert slots whose RAM backups exceed the budget. Check long-prompt
  expert file reads as well as decode. Start with `--prefill auto` and inspect lend-region warnings.
- Sweep `--adapt-swaps` only if swap timing is significant. More swaps also consume DDR3 and PCIe bandwidth.
- Start at 32K context, then repeat the winning configuration at the context actually needed. Read per-card
  KV/state allocations from logs; the layer split reserves session state on each card.
- Use CPU-pool timing, expert hit rates and measured RAM bandwidth to identify the bottleneck.

## 7. --peer-device 1 vs layer split — where NVLink actually matters

- The peer tier can overlap its expert computation with CPU work. Its prompt path uses P2P when the startup
  probe passes; decode currently uses host activation/output buffers (`src/core/peer_experts.cpp`).
- `STRATA_PEER_RESIDENT=1` now excludes the peer's cache from the RAM complement. The shared eviction helper
  copies old peer weights back before refill, uses separate primary/peer exchange ranges, and commits after
  both tiers finish. Peer-only rounds also commit. The primary's prompt loan remains represented in RAM.
  Default off. Compare unset versus `1` with `--peer-device 1 --resident-experts`; no layer split or helpers.
- Include `STRATA_ADAPT_NOWAIT=1` and `STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_OVERLAP_RESIDENT=1` correctness
  runs, and both values of `STRATA_EXCHANGE_ROTATE`. Verify cold starts, repeated prompts, peer-only swaps,
  full and bounded RAM budgets, long prompts borrowing primary slots, and zero peer swaps. These are
  hardware test requirements, not completed model runs. Record actual exchange-buffer RAM as well as RSS.
- Synthetic checks: `file_expert_source_test --resident-gpu` exercises two caches on one GPU;
  `file_expert_source_test --peer-gpu` exercises the actual peer on two GPUs (exit 77 if unavailable).
  Each covers full/bounded RAM, pinned/pageable storage, rotation, isolated exchange ranges, repeated
  evictions, peer-only rounds, prompt backups, overlap aliases, and exact uploaded/evicted bytes.
- A/B against the split only after the memory check. Record actual cache capacity, expert file reads and
  NVLink traffic separately for prompt and decode. On-rig behavior remains unverified.
- Note: peer mode disables the pipeline default (section 2) — compare against the split's best config.

## First rig results — 2026-11-13

CachyOS, CUDA 13.4, GCC 15, sm_75 build of dbb2d168 plus local changes. Two RTX 2080 Ti cards reported
22528 MiB each and NV2. All 12 targeted CTest checks passed, including the physical peer exchange test
after its fixture assigned distinct usage scores to the two candidate eviction slots.

One fresh process per mode, 32K capacity, int8 KV, 104 GiB expert RAM budget, auto prefill, full routing
(`STRATA_ROUTE_TAIL_SKIP=0`), and the same 20-token Fibonacci prompt with 128 greedy output tokens.
Q8 experts were read in place from the six Unsloth shards. The engine used `--spec 2` with no MTP pack.

| Mode | Decode tok/s | Expert RAM copy | Time to READY | Expert blobs read from file during request |
| --- | ---: | ---: | ---: | ---: |
| Layer split (24/24) | 21.0 | 98.49 GiB | 215.39 s | 0 |
| Peer, resident exclusion off | 14.8 | 104.00 GiB | 213.92 s | 70 |
| Peer, resident exclusion on | 14.9 | 88.15 GiB | 154.88 s | 0 |

Both peer runs used 3042 primary slots and 4166 peer slots. With exclusion on, all 755 primary prompt
loan backups fit in RAM; with exclusion off, zero fit. These are engine RAM-copy figures, excluding
exchange buffers and the rest of process memory. Peer prefill fell back to the primary GPU because the
peer's prefill buffers did not fit. The adaptive peer runs differed at the third greedy token. A follow-up
with `--adapt-every 0 --pcie-frac 0 --peer-prefill-rows 0` and `STRATA_PREFILL_CPU_SHARE=0` matched all
128 greedy output token IDs between the peer modes. That combined control does not isolate which setting
caused the earlier difference. Long-prompt speed, repeatability, and the full identity gate remain open.
Raw logs are in `/home/ubuntu/models/LLAMA-CPP/Strata-turing-test` on the rig.

Peer prefill fit test: one fresh process per mode on the same rig and model, peer residency on,
1000 MiB peer reserve, auto prefill, a 3920-token repeated-text prompt and 32 greedy output tokens.
With the original allocation, peer prefill declined and the prompt took 17.24 s. Retrying with cached
experts only took 8.12 s. The final opt-in `STRATA_PF_PEER_FIT=1` eight-slot retry took 5.52 s, left
216 MiB free on the peer at setup, and processed about 16056 expert rows per layer on GPU 1.
All three output token streams matched. Decode took 2.54–2.56 s. One run per mode, with no repeated
or long-context sweep. Logs: `nofit-peer-on`, `fit-peer-on`, and `ring-peer-on`.

Target follow-up, same 3920-token prompt and 32 output tokens: a 16-slot peer ring with 50% streaming
gave 661 prefill and 12.5 decode tok/s, with the same output IDs as the 8-slot/35% run.
An 8-slot ring with 50% streaming gave 628 prefill tok/s. A trimmed 24/24 layer split gave 460 prefill
and 17.5 decode tok/s and fit 6876 experts in VRAM. Each is one run.
The 8-slot/35% prefill timeline still attributed 2.63 s to waiting for copies. The 1000 tok/s target
allows 3.92 s for the entire request's prefill, about 1.60 s less than this run took.

Official MTP tensors were fetched from the pinned checkpoint, verified and packed into Q2_0 for the
drafter. The target model remained Q8_0. Same 20-token coding prompt, 32K capacity, 24/24 trimmed split,
`--spec 4`, up to 256 generated tokens. Serial MTP produced 245 tokens at 28.2 tok/s and 3.60 tokens/window.
Pipeline windows 2 with the drafter on GPU 0 produced 256 tokens at 30.3 tok/s and 2.94 tokens/window.
The pipeline kept 30 speculative windows and rolled back 39. The runs diverged at generated token 3
and had different stopping points and VRAM cache sizes, so this does not isolate the pipeline gain.
Logs: `goal-mtp-0` and `goal-mtp-2`.

vLLM 2080 Ti Definitive Edition comparison: its NVLink tensor parallelism and SM75 FlashQLA path
target a GPU-resident dense model. On this Q8 Flash-Next run, the GDN timing bucket was 190 ms and
expert copy wait was 2633 ms, so prefill work focused on the transfer schedule.
`STRATA_PF_PEER_ROUTED=1` skipped 1970 of 6234 planned peer copies, reaching 716 prefill tok/s.
With `STRATA_PREFILL_ROUTED_STREAM=1` also enabled, the primary skipped another 2266 of 11580 planned
copies. The same prompt took 4.50 s (871 prefill tok/s), down from 5.52 s (710 tok/s), with all 32
output IDs matching and 12.7 decode tok/s. One run per configuration. Linux CUDA sm_75 build and
`routed_stream_test` passed. Logs: `peer-route-peer-on` and `both-route-peer-on`.

On the same MTP prompt, Q8 multi-token AVX2 (`STRATA_KQ256=1`) gave 30.5 decode tok/s with the default
0.20 gate. Enabling the 0.80 threshold also requires `STRATA_PIPELINE_DEBUG=1`. That run rolled back
6 rather than 38 windows but reached 28.8 tok/s and stopped at a different token count. These runs
do not establish an AVX2 or gate speedup. Engine logs confirm the existing EXPDEC fast path falls
back on both Q8 gate/up and Q8 down. Logs: `gate-kq-2` and `gate80-2`.

NVLink follow-up: `nvidia-smi topo -p2p n` reported OK both ways. The 871 tok/s peer prompt run used P2P
and spent 1588 ms waiting for expert copies on the primary timeline. Reducing the primary routed-copy
depth to eight gave 855 tok/s and matching tokens. That run passed `auto:4096`, which the parser rounded
to 8192. Explicit `--prefill 4096` fit the full 48-slot peer ring but ran at 284.5 tok/s with matching
tokens. Its longer timeline fell largely in dense work buckets, so the measurements do not establish
that ring size caused the regression. Logs: `nv-fit-peer-on` and `nv-explicit-peer-on`.

Decode follow-up: `--spec 3 --pcie-frac 0.50` with MTP and two pipeline windows reached 22.1 tok/s.
The verify GPU-reach wait was 70.96 ms/window, up from 28.39 ms in the spec-4 baseline. Same-layer
peer MTP at spec 4 reached 23.3 tok/s and spent 60.61 ms/window in adaptive wait and join.
Both are single runs. Logs: `nv-decode-2` and `nv-peer-mtp-peer-on`.

Peer decode timing now logs rows, layer launches, host submission time and remaining wait under
`STRATA_DECODE_TIMING=1`. On the instrumented MTP run, GPU 1 did 42939 rows in 3777 layer launches.
Submission took 2.26 ms/window and the wait after CPU work was 0.45 ms/window. Adaptation wait plus
join was 61.00 ms/window. Output counters matched the uninstrumented run and decode was 23.1 tok/s.
The Linux CUDA sm_75 build passed. Log: `nv-peer-timed-peer-on`.
With adaptive swaps disabled, peer MTP reached 30.3 tok/s on the same 20-token prompt and 256-token
limit. The fixed cache reduces hit rate and changes the workload, so this is one configuration
comparison rather than an isolated timing of swap copies. Log: `nv-peer-static-peer-on`.

Lean peer adaptation (`--adapt-every 8 --adapt-swaps 24 --peer-adapt-swaps 16`,
`STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_OVERLAP_RESIDENT=1`) reached 30.7 decode tok/s on the same
256-token test. Swap wait plus join dropped from 61.00 to 1.27 ms/window, while CPU and verify time
rose as the cache admitted fewer experts. This combines lower swap limits and overlap, so the result
does not isolate either effect. Log: `lean-peer-peer-on`. The overlap gate now marks primary layers
after exchange staging, which can discard swaps that exceed the exchange range.

A Q8 profile saved from the 256-token peer MTP coding test gave 36.4 decode tok/s with a fixed cache
when replaying the training prompt (245 tokens, then EOS), against 30.3 tok/s with the shipped
profile (256 tokens). This is an in-sample probe with different outputs, not a held-out speedup.
Logs: `train-peer-peer-on` and `profile-peer-peer-on`.
On a held-out 21-token SQL explanation prompt, with peer RAM deduplication off and swaps disabled
in both arms, the stock profile ran at 22.1 decode tok/s and the one-prompt profile at 15.0.
Both emitted 256 tokens. Logs: `heldout-stock` and `heldout-trained`.

2026-11-14, capacity-aware placement: on the held-out SQL prompt, stock profile, fixed cache,
peer RAM deduplication and MTP spec 4, `STRATA_PEER_HOT_FIT=1` raised decode from 28.7 to
37.0 tok/s (256 output tokens in both arms). Both used 2815 primary and 4166 peer slots.
CPU expert work fell from 12.26 to 8.19 distinct experts per layer-window, and GPU 1 served
62325 rows instead of 34647. These are single-run measurements and placement can change
rounding and output tokens. Linux CUDA sm_75 build passed. Logs: `hot-fit-baseline` and `hot-fit-fit`.

Capacity-aware placement plus lean overlapping refills on the same SQL prompt gave 37.3 decode tok/s
versus 37.0 with fixed placement (256 output tokens each). The refill settings were
`--adapt-every 8 --adapt-swaps 24 --peer-adapt-swaps 16` with both overlap flags enabled.
CPU experts fell from 8.19 to 7.02 per layer-window, but refill wait and join added 1.56 ms/window.
Output IDs differed. One run per arm, so the 0.3 tok/s difference is inconclusive.
Log: `fit-lean-peer-stock`.

Q8 GPU weight reuse: `STRATA_EXPERT_Q8_V2=1` enables the grouped Q8 gate/up and down kernels
for 2560×640 native Q8 experts. The Linux sm_75 engine built and `iq_multi_parity` reported
zero failures, including bitwise equality on the Q8/Q8 case. On the same SQL prompt with
capacity-aware placement, fixed cache and MTP spec 4 at 32K, decode rose from 37.0 to 38.4
tok/s with all 256 output IDs identical. One run per arm. Log: `q8-v2`.
The 8K context and 2048-token prompt allocation arm gained 76 GPU expert slots but decoded
at 35.7 tok/s, with different output work. Log: `ctx8`.
With the Q8 kernel still enabled, MTP spec 6 increased tokens per window from 2.81 to 3.12 but
raised verify time from 69.61 to 98.16 ms/window, dropping decode to 30.0 tok/s. Log: `q8-spec6`.

MTP cap 4, fixed cache, same SQL request without prompt reuse. In a single loaded engine,
`spec_min_p` of 0.10, 0.20, 0.35 and 0.50 gave 41.5, 42.1, 42.9 and 40.7 decode tok/s.
The no-floor control gave 36.1 cold and 41.5 warm. The 0.35 floor matched all 256 output IDs,
lowered the mean verify width from 3.97 to 3.75, and reduced full-window time from 67.77 to
64.83 ms. The 0.20 and 0.50 floors first differed at tokens 252 and 151. One run per floor.
Log: `mtp4-floor`.

Changing `STRATA_PEER_HOT` from 0.45 to 0.55 shifted 5,800 routed rows to the peer without
changing the mean CPU misses (8.19 distinct experts per layer-window) or any output IDs.
The 0.55 run got 19.3 tok/s and saw higher host, draft and stage times. One cold run,
so the size of the regression is unconfirmed. Log: `mtp4-p55`.

With 12 CPU pool workers, MTP 4 and no confidence floor, the warm sweep gave 28.5 tok/s
at PCIe share 0.05 with or without auxiliary affinity, 33.0 at share 0, and 31.3 at share
0.125. The last two used auxiliary affinity. Each share produced different routing work.
Keep the 16-worker automatic PCIe run as the reference. Log: `mtp4-w12`.

Adaptive scoring probe: count each routed expert once per verify window instead of once per
row. Linux CUDA sm_75 build passed. With adaptation every 8 windows (24 primary and 16 peer
swaps maximum per round), 36.6 vs 18.0 tok/s in one cold run per arm. CPU misses moved only
from 7.02 to 6.93 per layer-window and CPU expert time from 41.33 to 40.17 ms/window.
Output first differed at token 252. Stage timings varied widely; this probe established
no speedup. Patch dropped from the workspace. Logs: `mtp4-adapt-0`, `mtp4-adapt-1`.

Combined run with MTP cap 4, the grouped Q8 kernel, both routed-copy filters and the eight-slot
peer ring. The 7920-token repeated-text prompt gave 1172 prefill and 39.7 decode tok/s (32
output tokens). The 0.35 floor gave 42.9 tok/s on SQL, 31.2 on code and 30.9 on prose.
Warm 0.0 controls gave 41.7, 31.6–32.5 and 30.6–30.9 respectively. SQL matched all 256 IDs.
Code and prose differed from their warm controls at tokens 245 and 126. SQL with auxiliary
affinity and the 0.35 floor matched all 256 IDs at 43.0 tok/s. With the 16-worker PCIe
overrides (0, 0.125, 0.20), SQL gave 43.0, 42.4, and 42.7 tok/s and differed in all three arms.
Log: `mtp4-combined`.

Selective PCIe probe, MTP 4 and confidence floor 0.35. The test picked pinned misses by the
number of rows using each expert, with a two-row minimum. Linux CUDA sm_75 built. Compared
with the stock selector at PCIe share 0.24, SQL went from 42.3 to 42.8 decode tok/s with
256 identical output IDs. CPU entries fell from 10.52 to 8.75 per layer-window, while
distinct CPU experts rose from 6.73 to 6.94. The stock automatic share gave 42.7–42.9.
At automatic share, code measured 36.0–36.4 versus 31.7–31.9 tok/s, but output diverged
at token 3 and ran to a different length. DMA mode gave 42.6 on SQL at share 0.24 and
34.9–38.4 on code at automatic share. Long-prompt prefill was 1162–1165 tok/s on
7920 repeated-text tokens. Logs: `mtp4-pcie-rows-0`, `mtp4-pcie-rows-2`, `mtp4-pcie-dma-2`.
The offload probe was reverted after testing because it did not improve over the stock automatic
share on a matching output. The engine source was restored on the rig and in the workspace.

Grouped AVX2 Q8 kernels (`STRATA_KQ256=1`) with the same dual-GPU settings as the combined run:
SQL 42.9, code 31.3, prose 30.8 tok/s with the 0.35 floor. All three arms matched the corresponding
combined output IDs. The long arm matched its 32 output IDs at 1168.5 prefill and 39.5 decode tok/s.
The no-floor code arm differed between runs. Warm results did not show a dependable gain.
Log: `mtp4-kq256`.

Q8 cache profile trained on 28 prompts from `bench/profile_corpus.json` (2,092 traced windows).
Ranked by distinct expert use per dispatch group, with a small stock-profile prior selected by
five training folds. Held-out stock trace replay (1,182 windows) predicted 11.79 to 9.36 distinct
misses per layer-window before PCIe offload. Both live arms used 2,815 primary and 4,166 peer
slots, fixed cache, MTP cap 4, confidence floor 0.35, one warmup and trace logging off.
On 15 short held-out requests, aggregate decode rose from 33.25 to 37.10 tok/s, with distinct CPU
misses down from 10.64 to 8.64 per layer-window. SQL reached 53.1 vs 43.1, Python refactoring
51.4 vs 44.6 and Russian chat 50.5 vs 37.5. All three emitted 256 or 192 tokens in both arms
but output IDs differed. The only short prompt with identical IDs was the summary (30.8 to
34.1 tok/s). The 3,920- and 7,920-token repeated-text prompts both matched all 32 output IDs.
Prefill measured 865.6 to 873.9 and 1179.8 to 1177.7 tok/s respectively; decode was 38.1 to
40.0 and 39.6 to 38.7. One warm run per arm. Rig directory: `mtp4-profile-study`.
Use `--expert-profile mtp4-profile-study/learned.bin` from the rig test checkout's parent.

Rank-aware adaptation (Linux CUDA sm_75 build passed): `STRATA_ADAPT_RANK_PRIOR=4` adds a
rank-based score to the live counts on both GPU caches. Eligibility still requires observed
use. Run with `STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_OVERLAP_RESIDENT=1 --adapt-every 8
--adapt-swaps 24 --peer-adapt-swaps 16` and the trained Q8 profile. On the same ten short prompts,
fixed cache, ordinary adaptation and rank-aware adaptation got 38.52, 41.01 and 42.84 decode
tok/s, with 8.67, 7.17 and 6.83 distinct CPU misses per layer-window. Rank-aware SQL and Python
refactor got 54.0 and 53.8 tok/s with different output IDs from fixed placement. The 3,920-token
prompt matched fixed placement's 32 output IDs at 876.6 prefill and 44.6 decode tok/s, compared
with 873.9 and 40.0. The 7,920-token prompt got 1184.6 prefill and 44.1 decode tok/s, with a
different continuation. One warmed sequence per adaptive arm. Logs: `learned-adapt`, `learned-prior`.

MTP confidence and swap sweep, same 6,981 GPU slots and rank prior 4. Each arm ran the
same warmed sequence, including 256-token continuations after the 7,920-token prompt.
At confidence 0.45, halving each round's swap caps from 24/16 to 12/8 raised SQL from
54.1 to 57.0 decode tok/s with all 256 IDs matching. On the 3,920-token prompt, prefill
was 879.8 vs 875.3 and decode 39.2 vs 47.2 tok/s with all 32 IDs matching. Across ten
short prompts, decode was 40.8 vs 42.3 tok/s and the mean swaps/window was 3.00 vs 1.49.
The lighter arm's best 256-token long continuation was 42.9 tok/s. The baseline's
best was 44.5 decode and 1173.3 prefill at confidence 0.45. Repeating confidence 0.35
in the same engine changed the long continuation, so floor comparisons include cache-history effects.
CUDA hit-add/weighted-combine fusion compiled on sm_75 but did not improve the best long
result (44.4 decode, 1172.3 prefill) and matched four of twenty baseline output sequences.
The experimental code was reverted and the rig engine rebuilt. Logs: `sw-base`,
`sw-lean`, `sw-fused` in `mtp4-profile-study`.

Prompt-seeded GPU cache experiment on Linux CUDA sm_75. One pre-decode adaptive round used
expert counts from the last 128 eligible prompt rows. It ran on all three long requests and
was charged to prefill. For the 7,920-token prompt with a 256-token continuation and a 0.45
MTP confidence floor, prefill fell from 1188.7 to 1179.3 tok/s and decode from 46.1 to 44.8.
The output IDs differed. The 3,920-token prompt also regressed, from 863.9/52.0 to 855.9/43.5
prefill/decode tok/s. The experiment was reverted in the workspace and rebuilt on the rig.
The existing `STRATA_SPEC_COST=1` policy measured 1181.3 prefill and 45.4 decode tok/s
on the 7,920-token request with different output IDs. It cut mean window time from 65.32
to 53.25 ms, while lowering accepted output from 3.01 to 2.42 tokens/window.
Logs: `prompt-0`, `prompt-16`, and `prompt-cost` in `mtp4-profile-study`.
Updating every four windows with rank prior 8 (same 24/16 swap caps) measured 1182.1
prefill and 41.8 decode tok/s on the 7,920-token, 0.45-floor request. This variant
increased GPU cache swaps from 3.1 to 6.0 per window and CPU expert time from 34.91
to 41.59 ms per window. Log: `prompt-fast-adapt`.
The joint `STRATA_PREFILL_ROUTED_STREAM_DEPTH=32 STRATA_GDN_KEYHEAD=2` arm got 1183.7
prefill and 43.6 decode tok/s on the 7,920-token, 0.45-floor request. On 3,920 tokens it
got 862.1 prefill and 43.8 decode tok/s. This sweep tested the two flags together.
Log: `prompt-prefill`. The best matched-sequence long control remains 1188.7 prefill
and 46.1 decode tok/s, with 256 generated tokens.

PCIe and host sweep on the learned profile, rank prior 4, MTP cap 4 and confidence 0.45.
On the 7,920-token prompt with 256 generated tokens, PCIe shares 0.16 and 0.19 reached
48.6 and 48.1–48.9 decode tok/s, 0.22 reached 46.7–49.2, and 0.29 fell to 43.4.
The 49.2 run matched all 256 IDs of the 48.1 and 43.4 runs. Automatic share reached 49.5
at the end of the sequence with a different continuation. The 34-task CPU pool reached
47.2 and 50.2 with auxiliary affinity on versus 45.7 and 45.0 with it off. The 47.2 and
45.0 runs matched all 256 IDs. The 50.2 run had a different continuation and 1178.9
prefill tok/s. The adaptive cache continued learning between requests. Logs:
`long-pcie` and `long-host` in `mtp4-profile-study`.

Thinking-mode benchmarks use the pack's single-user chat format with an open thinking
block. Every request sets temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence and
frequency penalties 0, repetition penalty 1.0, and penalty window 0. Seed 20261114
is fixed for these comparisons. The full Q8_0 expert pack and MTP cap 4 are kept.
At 32,768 context and INT8 KV, the 7,930-token prompt and 256 generated tokens measured
1181.2 prefill and 47.1 decode tok/s with the 0.45 MTP confidence floor and automatic
PCIe share. The 0.16 and 0.19 PCIe runs in the same sequence reached 50.2 and 50.7
decode tok/s, with prefill at 1183.0 and 1179.8. Short SQL reached 55.9 decode tok/s.
The adaptive cache learns between requests. Log: `thinking32` in `mtp4-profile-study`.

The same thinking settings at `--max-context 262144 --kv int8` reached
`READY 262144`. Reserving 256K cut GPU expert capacity from 6,981 to 6,293 slots.
The 7,930-token run at PCIe share 0.16 and auxiliary affinity measured 1152.2 prefill
and 43.7 decode tok/s (256 generated). A 260,030-token repeated-text prompt with
automatic PCIe share prefilled in 223.5 s (1163.4 tok/s) and generated 128 tokens
at 50.7 tok/s. Peak sampled temperatures in the 256K sequence were 82 °C on GPU 0,
61 °C on GPU 1 and 77 °C on the CPU package, sampled every two seconds.
Logs: `thinking-262144-int8` and `thinking-thermal.log`.

Before the preference for all-INT8 KV, the K8/V4 probe used 8-bit keys and 4-bit
values. It increased combined GPU expert slots from 6,293 to 6,438. On 7,930
tokens with auxiliary CPU affinity and PCIe share 0.16, it gave 1063.7 prefill
and 46.5 decode tok/s. On 260,030 repeated-text tokens, it gave 1066.2 prefill
and 46.0 decode tok/s (128 generated). Both used the requested thinking settings.
Log: `thinking-256-k8v4`. The all-INT8 comparison retains 8-bit keys and values.
All-INT8 streaming (`--kv int8 --kv-resident 32768 --max-context 262144`)
reserved 3.09 GiB pinned RAM for KV and recovered 607 expert slots (6,900 combined).
Same thinking-mode sequence, same model and MTP cap 4. The tuned 7,930-token
request gave 1152.1 prefill and 49.9 decode tok/s, versus 1152.2 and 43.7 with
fully resident INT8 KV. The 260,030-token request gave 1147.5 prefill and
48.4 decode, versus 1163.4 and 50.7 fully resident. One run per arm.
Log: `thinking-256-stream`.

On the Xeon E5-2696 v3 (AVX2/FMA), `STRATA_Q8_CPU_PAIR=1` fuses CPU gate and up
dot products for Q8_0 expert groups of one to four rows. It reuses each activation
load and its scale. Both Linux build arms passed the native arithmetic suite
(4,948,992 finite bitwise comparisons per arm). With the requested thinking sampler,
256K context, all-INT8 KV with 32K resident, and MTP 4, the 7,930-token prompt at a
0.45 confidence floor gave 1174.4 to 1175.8 prefill and 45.4 to 46.4 decode tok/s
with all 256 output IDs matching. CPU expert time fell from 37.37 to 36.19 ms/window
at the same 6.86 CPU experts per layer-window. The Python refactor prompt was
40.0 to 41.1 decode tok/s, also with matching IDs. The tuned affinity/PCIe arm
was 47.6 to 49.9 tok/s with different outputs and more CPU experts in the fused arm,
so it does not isolate the effect of the kernel. One warmed sequence per arm.
Logs: `thinking-cpu-0` and `thinking-cpu-1`.

Draft and VRAM sweep with the AVX2 fusion on, 256K context, INT8 KV (32K resident),
the thinking sampler above, and the same six-request sequence. On the tuned 7,930-token
request with 256 output tokens, stock MTP window gave 1164.5 prefill / 44.2 decode tok/s,
4K draft attention 1163.1 / 49.5, and lookup chaining 1165.7 / 47.3. The lookup chain
accepted no extra tokens on either 7,930-token request. The 4K draft window added seven
expert slots. Dropping primary reserve from 1,000 to 768 MiB added 47 more slots and
gave 1177.8 / 50.9, plus 57.7 decode on SQL. Free primary VRAM fell to 426 MiB at one
request start, triggering the engine's low-memory warning. Each arm used a fresh process,
one warmed sequence, and the same seed. Continuations differed. Logs: `width-base`,
`width-small`, `width-chain`, and `width-fit`.

Layer-weighted Q8 cache ranking used 114,336 routed layer-windows from 28 thinking-mode
prompts. At 6,907 GPU expert slots, five contiguous validation folds gave 7.93 distinct
misses per layer-window, versus 7.87 for the existing learned profile, before PCIe offload
and adaptive swaps. Picking the best static placement with full knowledge of that same
trace gave 7.70 misses, a lower bound for static placement on those recorded routes.
At hypothetical capacities of 8,000 and 10,000 slots, the existing ranking would give
6.64 and 4.83 misses on that trace. These are replay estimates. The extra slots were
unavailable in the live configuration. Rig replay: `thinking-layer-replay.result`.
In the same static replay, predicting the top two misses from each layer's previous four
windows hit 47.1% of predictions and covered 11.9% of misses. That leaves one wasted
expert transfer per layer-window on average even before accounting for adaptive swaps.
Live A/B on CUDA sm_75 used one warmed 16-request sequence per arm, a 4K draft window,
256K context, INT8 KV with 32K resident, and 1,000 MiB reserve per GPU. On the eight
held-out prompts, aggregate decode was 39.41 for the learned profile and 39.30 tok/s
for the layer-weighted profile. On the three 7,930-token runs, aggregate prefill/decode
was 1162.2/46.35 versus 1166.6/49.31 tok/s. The fastest individual run was 1168.8/52.72
with the new profile. All continuations differed across arms. On that fastest run,
GPU 1 processed 60,075 expert rows and added 1.13 ms/window of wait after CPU work,
while CPU experts took 33.05 ms/window within the 63.06 ms/window total. The held-out
result did not justify changing the default profile. Logs: `layer-learned`, `layer-layer`.

Lossless Q8 expert packing probe. Sampled 250,675,200 bytes from four experts per layer
on 12 layers, across gate, up and down. The Q8 weight bytes had marginal Shannon entropy
of 7.67–7.69 bits per weight. The high byte of the FP16 scale had 2.34–2.43 bits of
entropy. A fixed-width 4–7-bit representation with a 32-bit exception bitmap and
packed corrections took at least 34.37 bytes per 32-weight block in the sample, including
its two scale bytes. The existing Q8_0 block takes 34 bytes. This is a size estimate for
that encoding, with no codec or kernel timed.

Expert dispatch replay at 6,907 resident slots used the same 114,336 recorded layer-windows.
Among windows with any cache miss, the last distinct miss in route order served an average
of 1.08 token rows. The heaviest miss served 2.33 rows and had multiple rows in 70.6% of
those windows. At a 0.10 PCIe share the floor rule scheduled 0.37 copies per layer-window,
or 0.95 with a one-expert minimum for layers with at least two misses. These counts assume
all candidates can be transferred and omit the effects of adaptive swaps.
Limiting a layer with at least two misses to one copy, and requiring at least three
token rows for that expert, scheduled 0.38 copies per layer-window with 3.56 rows per
copy. That is close to the 0.10 share's copy count in this replay. This selection
policy was measured in replay only.
On the dual RTX 2080 Ti rig, the default PCIe share, `STRATA_PCIE_MIN1=1`, and
`STRATA_PCIE_BALANCE=1` measured 43.40, 39.89, and 41.78 aggregate decode tok/s over
eight requests after warmup. Each arm used a fresh process, the learned Q8 profile,
MTP cap 4, a 4K draft window, 256K context, INT8 KV with 32K resident, and the thinking
sampler above. Two 7,930-token requests per arm averaged 645.7/48.76, 648.8/44.34,
and 643.1/43.89 prefill/decode tok/s. This sweep omitted the earlier peer prefill fit
settings, so all three arms fell back to primary-only prefill. The final request also
fixed `pcie_frac=0.16`, which pauses timing-based selection for that request. Generated
IDs differed from the control on all requests in both experimental arms. The four
held-out requests averaged 39.31, 37.09 and 38.30 decode tok/s. Minimum-one dispatch
cut CPU expert time from 37.19 to 33.53 ms per window there, while GPU-reach wait
rose from 16.40 to 20.96 ms. Logs: `pcie-study-control`, `pcie-study-min1`, `pcie-study-balance`.

Three-row PCIe dispatch probe. Each layer with at least two misses sent at most one
expert to CUDA0, choosing the pinned miss with the most rows if it served at least three.
Both arms used the same sm_75 build, 256K context, INT8 KV with 32K resident, MTP cap 4,
the thinking sampler, and the eight-slot dual-GPU prefill ring. Across eight requests
after warmup, decode fell from 42.70 to 40.45 tok/s. Across the two 7,930-token runs,
prefill/decode was 1162.0/46.43 versus 1164.9/44.77 tok/s. The experimental arm peaked
at 1171.3/47.62 on the long prompt with auxiliary affinity, and code rose from 38.24
to 40.89 decode tok/s. All output sequences differed. Overall PCIe copies fell from
0.32 to 0.26 per layer-window and CPU expert time was similar (36.09 vs 36.36 ms per
window). CUDA build and `file_expert_source_test --resident-gpu` passed. The experiment
was reverted and the rig binary rebuilt. Logs: `busy-study-control`, `busy-study-busy`.

Draft vocabulary coverage at temperature 1.0. The shipped subset has 106,299 token IDs
and omitted 84 of 1,480 generated tokens across eight held-out requests. Adding the 196
missing IDs from 5,376 training output tokens reduced the held-out misses to 80. On the
two 7,930-token control requests the shipped subset omitted 11 of 512 generated tokens.
These counts measure coverage only. Actual acceptance also depends on how the draft
scores tokens it can propose.

Shared Gumbel drafting (`STRATA_SPEC_COUPLED=1 STRATA_SPEC_GUMBEL=1`) on the same
thinking-mode suite, dual-GPU prefill, 256K context, INT8 KV with 32K resident, and
MTP cap 4. Across eight requests after warmup it gave 44.47 decode tok/s versus
42.70 for the earlier control. The four held-out requests gave 41.45 versus 39.77.
The two 7,930-token requests averaged 1166.5/46.50 prefill/decode versus 1162.0/46.43.
The fastest long request gave 1165.0/50.78, and short SQL reached 53.57 decode tok/s.
Across the suite this mode emitted 2.70 tokens per window versus 2.77 and spent
32.93 versus 36.09 ms per window on CPU experts. All continuations differed, and
each mode ran one warmed sequence. Logs: `busy-study-control`, `spec-study-gumbel`.
Rejection sampling (`STRATA_SPEC_PROB=1`) with the draft confidence floor disabled
gave 42.33 decode tok/s for the suite and 37.95 on the four held-out requests. The
7,930-token pair averaged 1166.9 prefill and 47.61 decode tok/s, with a 49.37 decode peak.
Across the suite it emitted 2.95 tokens per window and used 40.02 ms per window for CPU
experts. The control and Gumbel arms used per-request confidence floors of 0.35 or 0.45,
so this comparison includes the gate change. All output IDs differed across arms.
Log: `spec-study-prob`.

AVX2 Q8 kernel probe on the E5-2696 v3. The synthetic CPU replay used a 2 GiB arena,
48 layers, 6.48 experts per layer and 1.34 rows per expert. With fused gate/up and 16
threads, the control medians were 30.92 and 30.95 ms/window. Prefetching the next
gate/up row and the down row two ahead gave 35.89 and 35.84 ms/window. All 4,948,992
finite bitwise comparisons passed. The prefetch change was reverted. With affinity,
12, 16, 18, 24 and 32 workers gave 31.32, 31.01, 31.37, 32.32 and 31.73 ms/window.
The 16-thread result corresponds to about 52 GB/s of logical Q8 expert bytes charged
per window. A separate 1 GiB sequential AVX2 read with 16 physical cores measured
55.9 GB/s median. Replay counts are logical bytes, with no DRAM-counter measurement,
and neither benchmark includes the full engine or concurrent GPU transfers. Rig logs:
`q8-prefetch-window.log`, `q8-prefetch-parity.log`, `q8-workers-window.log`,
`q8-stream-read.log`.

Q8 AVX2 activation preparation on the same Xeon. The candidate loaded and
converted each activation block once per gate/up task, then reused it for
both projections. Both modes passed 5,409,792 finite bitwise comparisons,
including Flash Next's 2,560 by 640 expert shape. In ABBA order on a 2 GiB
arena with 16 physical threads, light-load medians were 30.93 ms/window
for control and 30.82–30.83 for the candidate. At 11.04 experts per layer,
they were 51.30–51.33 and 51.28–51.34. Source restored. A second replay
through the actual `ExpertPool` compared automatic task sizing with 24,
32, 64 and 96 tasks per phase. Its heavy-load baseline was 51.32–51.36 ms
median and 55.48–55.52 ms p95. The best p95 across both repeats was 55.46
ms with 64 tasks, and 24 tasks regressed to 57.34–59.09 ms. Neither replay
includes concurrent GPU transfers or measures tok/s. Logs and private
benchmark source: `q8-prepare/{window.result,pool-window.result,pool-window.cpp}`.

CPU expert reads by draft position on the dual RTX 2080 Ti rig. The opt-in
`STRATA_CPU_PREFIX_DUMP` records which row first needs each distinct CPU expert
after GPU and PCIe assignment. The nine-request trace used the thinking sampler,
MTP 4, 256K context and INT8 K/V with 32K resident. Across 616 four-row windows,
the leading row and three draft rows added 113.04, 83.91, 72.83 and 55.64 CPU
experts on average across all 48 layers. The third draft added 20 to 115
experts at the 10th and 90th percentiles, about 100 to 573 MiB of logical
weights. This replay holds device assignments fixed within each observed window.
A narrower live window can change those assignments and the continuation.
With trace logging enabled, the two 7,930-token requests averaged 1173.5
prefill and 46.1 decode tok/s. These runs measure routing, not a speedup.
Logs: `cpu-prefix-study.trace` and `prefix-study.result` in `mtp4-profile-study`.

Cache update replay at 6,907 slots with the learned profile and its rank prior of 4.
The model combines both GPU tiers into one cache, allows up to 40 swaps every eight
windows, and omits PCIe dispatch and copy timing. Lowering usage decay from 0.7
to 0.4 reduced distinct misses per layer-window from 6.398 to 6.353 on 2,305
thinking windows and from 8.002 to 7.871 on 1,182 held-out greedy windows.
Giving each expert one vote per window, or weighting votes by the square root of
its row count, made little further difference. Allowing slots to move between
layers gave 6.355 and 7.848–7.854 misses at decay 0.4 and the same swap budget.
The small changes do not justify implementing cross-layer eviction.
Logs: `replay-decay.result` and `replay-mobility.result`.
Live `--adapt-decay 0.4` gave 43.18 decode tok/s across eight requests versus
42.70 with the earlier 0.7 control. The two 7,930-token requests averaged
1170.6/46.91 prefill/decode versus 1162.0/46.43. All continuations differed.
The same thinking sampler, Q8_0, INT8 K/V, 256K context, MTP 4 and 24/16 swap
limits were used. One warmed sequence per arm. Logs: `decay-fast` and
`busy-study-control`. The measured difference does not justify changing defaults.

Dual PCIe copy probe on the Xeon and both RTX 2080 Ti cards. A 5,222,400-byte
Q8 expert copied from pinned RAM in 0.432–0.433 ms to either GPU. Two such
copies, one to each card, completed in 0.451 ms (23.15 GB/s total), versus
0.862–0.866 ms to one card. While the 16-worker synthetic Q8 replay was doing
expert computations, the two-card copy median was 0.493 ms (21.18 GB/s).
The replay's first two repeats took 38.25 and 35.04 ms/window during that
test, and the last took 31.08 ms/window. CPU and GPU copies share DDR3
bandwidth. The probe included no GPU expert compute or result synchronization.
The current peer path handles resident experts. It would need staging and
dispatch of pinned misses to use its second PCIe link on demand.
Logs: `dual-pcie.result`, `dual-pcie-cpu-active.result`, and
`dual-pcie-cpu-active.log` in `mtp4-profile-study`.

On-demand peer staging prototype (`STRATA_PEER_STAGE_MISS=1`). When the primary
already plans a PCIe fetch and at least five misses remain, the peer can stage
one pinned expert used by at least two rows. Results use the existing mapped
host return path. The CUDA sm_75 build and resident-cache byte tests passed.
One warmed sequence per arm used the thinking sampler, Q8_0, INT8 K/V, MTP 4,
256K context and dual-GPU prefill. Staging cost one peer resident slot.
Across eight requests, control and staging decoded at 42.77 and 42.70 tok/s.
The four held-out short requests improved from 39.86 to 42.01, while the two
7,930-token runs went from 1164.5/46.54 to 1167.4/41.78 prefill/decode tok/s.
CPU expert time across the suite fell from 36.07 to 33.61 ms/window and peer
wait rose from 0.83 to 0.88 ms/window. Long requests emitted 3.16 versus 2.96
tokens/window. All continuations differed. The serving rig binary was restored.
Logs: `peer-stage-control` and `peer-stage-on` in `mtp4-profile-study`.

Turing Q8 expert kernel microbenchmark on the RTX 2080 Ti, native 2560 by 640
experts, repeated CUDA event timings with weights in VRAM. At 16 expert groups,
the standard and `STRATA_EXPERT_Q8_V2=1` kernels took about 194/186 microseconds
for one token row per expert, 333/233 for two, and 570/325 for four. The same
sequence in reverse order confirmed these timings and all four parity runs
reported zero failures. The tuned rig configuration already uses Q8 V2. These
are isolated GPU timings, not end-to-end decode results.
Log: `q8-sm75-bench.result` in `mtp4-profile-study`.

Q8 V2 tile sweep on the same 2080 Ti. Tested two or four output rows per warp,
with and without shared activation staging, plus four rows for gate/up and two
for down. For 16 groups with a repeated 3/2/1/1-token pattern, the current
staged 4/4 tile took 216.3–216.5 microseconds. The nearest alternative, staged
4/2, took 224.3–224.5 microseconds. The current tile also led the one- and
two-token cases at 8, 16 and 24 groups. All ten parity runs passed. The rig
test sources were restored. Log: `sm75-tiles.result` in `mtp4-profile-study`.

Skipping the first shared-memory barrier in both Q8 V2 expert projections
reduced the 16-group one-token case from 203.2 to 200.7 microseconds and the
mixed case from 216.4 to 215.6–215.7. All four parity runs passed. On the live
Q8_0 thinking suite, control and the barrier variant both gave 41.49 aggregate
decode tok/s over eight warmed requests. The two 7,930-token runs gave
1165.7/45.81 versus 1159.2/44.98 prefill/decode tok/s. Two of eight continuations
matched exactly. The experimental source was restored and the serving binary
matches the control checksum. Logs: `sm75-first-barrier.result`,
`barrier-study-control` and `barrier-study-on`.

Optional Turing kernel bundle on the same Q8_0 thinking suite. The earlier
control, `STRATA_SM75_MAX=1`, and that bundle with cache refill overlap
restored (`STRATA_ADAPT_LAG=1 STRATA_ADAPT_NOWAIT=0`) gave 42.77, 42.35,
and 41.58 decode tok/s across eight requests. The two 7,930-token prompts
averaged 1164.5/46.54, 1168.2/45.62, and 1163.6/43.93 prefill/decode
tok/s. Peer wait was 0.84, 1.39, and 0.83 ms/window across the suite.
One and two of eight outputs matched the earlier control, respectively.
One warmed sequence per arm, with Q8_0, MTP 4, 256K context, and INT8 K/V.
Logs: `sm75-extra-max`, `sm75-extra-overlap`, and `peer-stage-control`.

Serve now reads `STRATA_SPEC_COST_TABLE` when cost-aware MTP is enabled,
using the same parser as standalone generation. The rig test seeded 33/42/50/57
ms for one through four rows below 6K and 36/45/53/60 ms from 6K to 24K.
Those are estimates from earlier CPU prefix traces and window timings.
Unseeded and seeded policies gave 42.23 and 43.16 decode tok/s over eight
warmed requests. The earlier confidence-only control gave 42.77. On the
two 7,930-token requests the corresponding prefill/decode rates were
1165.3/43.14, 1163.3/45.15, and 1164.5/46.54. Seeded CPU expert time was
29.57 ms/window versus 36.07 for the control, and tokens per window fell
from 2.77 to 2.39. Each experimental arm matched one of eight control
continuations. CUDA sm_75 build and `draft_policy_test` passed. The serving
binary was restored and verified by checksum. Logs: `spec-seed-unseeded`,
`spec-seed-calibrated`, and `peer-stage-control`.

GPU KV residency sweep on the dual RTX 2080 Ti rig, Q8_0 with MTP 4,
INT8 K/V, a 256K context limit and 1,000 MiB GPU reserves. Reducing the
resident KV window from 32K to 8K increased primary GPU expert residency
from 6,907 to 6,967 total GPU experts. After one warmup per arm, the two
7,930-token requests averaged 1167.2/44.14 versus 1161.5/49.14 prefill/decode
tok/s. Across eight requests, decode was 41.93 versus 43.19 tok/s. Three
held-out short requests averaged 39.96 versus 38.80 decode tok/s. One of
eight continuations matched exactly. Both long requests fit inside 8K
during prefill, so this run only measures the short-context trade-off.
On those two requests, CPU expert time fell from 36.18 to 32.47 ms per
verification window and emitted tokens per window rose from 2.93 to 3.07.
Logs: `kv-residency-32768` and `kv-residency-8192` in `mtp4-profile-study`.

Long-context follow-up, one warm run per configuration. At 24,011 input
tokens, 32K and 8K GPU KV residency gave 1255.81/39.48 and 1263.65/45.92
prefill/decode tok/s. The outputs stopped after 163 and 235 tokens. At
260,030 input tokens and 128 output tokens, they gave 1163.36/43.04 and
1170.52/51.06 tok/s. Output IDs differed for both prompts. At 260,030
input tokens the smaller tier reduced KV hits from 94.33% to 90.84% and
read 352.4 MiB from RAM instead of 264.6 MiB. CPU expert time was 33.62
and 28.58 ms per verification window, while emitted tokens per window
were 2.84 and 3.05. The paired runs used the same thinking sampler,
256K capacity, INT8 K/V and MTP 4. The serving profile retains 32K while
the 8K result is evaluated on more continuations. Logs:
`kv-extended-32768` and `kv-extended-8192` in `mtp4-profile-study`.

Offline cache replay with 6,907 slots and at most 40 swaps per eight
verification windows. Adding one vote per distinct expert use from the
previous eight windows to the existing rank-aware score changed misses per
layer-window from 6.398 to 6.393 on the thinking trace and from 8.002 to
7.984 on held-out greedy routing. Supplying the actual next eight windows
to the same scoring rule gave 6.158 and 7.763. The future routes are known
only in replay. Both GPUs are modeled as one cache with fixed layer sizes;
the replay excludes dispatch, transfer, and synchronization time. Log:
`replay-window-prior-checked.result` in `mtp4-profile-study`.

Turing QSA attention check on the RTX 2080 Ti. In two runs per arm at
32K context with 2,048 queries, the INT8 prefill kernel took 18.12–18.27
ms with the default and 8.51–8.53 ms with register staging (`STRATA_PA_V2T=1`).
Both passed the FP64 reference checks. On the dual-GPU Q8_0 engine with
MTP 4, INT8 K/V, 32K GPU KV residency, and the thinking sampler at 256K
capacity, the two 7,930-token prompts averaged 1178.86 and 1188.45
prefill tok/s. At 24,011 input tokens, the attention portion fell from
1431 to 1063 ms and prefill rose from 1252.57 to 1266.40 tok/s.
One warmed sequence per arm. The two short continuations matched exactly;
the three longer continuations differed. The launcher now enables
`STRATA_PA_V2T=1` for its next start. Logs: `qsa-prompt-sm75.result`,
`qsa-prompt-e2e-0`, and `qsa-prompt-e2e-1` in `mtp4-profile-study`.

Opt-in split decode attention (`STRATA_QSA_SPLIT_ATTN=1`) reuses the
register-staged Turing kernel to compute separate ranges of selected KV
cells and merges their partial softmax results. CUDA sm_75 and sm_86
compilation passed. Seven synthetic INT8 cases passed the FP64 reference
check on an RTX 2080 Ti. At 32K context and four query rows, GPU time fell
from 0.128 to 0.028 ms. With 260,030 context cells it fell from 0.177 to
0.041 ms. These timings cover attention and its merge with K/V in VRAM.
With register-staged prefill active in both arms, five warmed Q8_0
requests gave 45.71 decode tok/s using the established decode kernel and
45.01 with split decode. The two 7,930-token requests averaged 45.43
and 45.87 tok/s. All five continuations differed. llama-swap uses the
established decode kernel. Logs: `qsa-split-final-parity.result` and
`qsa-split-e2e` in `mtp4-profile-study`.

Streamed KV resolver on the RTX 2080 Ti, measured with CUDA events across
6,000 captured resolves per run. With 2,048 resident slots and 1,024 misses
per call, CUDA clock sweeps took 8.38–8.41 µs before and 7.57 µs after
replacing 64-bit modulo with a conditional wrap. A warmed hit-only case
took 3.06–3.09 µs before and 3.09 µs after. This probe measures page-table
work, without K/V transfers or an inference request. The same change
bounds the miss list and restores the absent state for excess pages.
CUDA sm_75 compilation and sm_86 `kv_window_parity` passed, including
Q4_0, INT8 and K8V4, direct launches and graph replay, and the INT8
capacity boundary and retry. HIP/SYCL builds were not run. The live
engine still uses the previously verified binary. Rig log:
`kv-resolve-sm75.result` in `mtp4-profile-study`.

Live llama-swap: the Docker runner entered the host mount namespace but kept
the container's private cgroup namespace. The engine saw `0::/` in
`/proc/self/cgroup` while probing the host cgroup filesystem. The available RAM
check failed, so the live worker used file-backed experts despite the 104 GiB
resident budget. Entering the matching cgroup namespace exposed the Docker
group and its ancestors without moving the process or changing its limits.
The live runner now enters that namespace when it differs from the host's.
Timed control through llama-swap: SQL decoded at 31.4 tok/s. The 7,972-token
reference prompt processed at 308.4 tok/s and generated 256 tokens at
26.8 tok/s. After correcting the launcher, the live worker pinned 89.87 GiB
of experts. SQL decoded at 40.0 tok/s and the 7,972-token prompt averaged
1142.7 prefill and 37.3 decode tok/s. The long request reported zero expert
file reads and zero fetch wait, down from 2,623.7 ms of fetch wait. Mean CPU
expert time remained 43.16 ms per verification window. Both arms used the
same API prompts, sampler, Q8_0 and MTP 4, with INT8 K/V and a 256K context
limit. One newly started worker per arm. Logs: `live-performance-control.engine.log`
and `live-performance-fixed.engine.log` in `mtp4-profile-study`.
On the corrected live worker, four requests per arm comparing automatic PCIe
offload and a 0.16 share averaged 39.4 and 40.5 decode tok/s. The 8K replay
peaked at 45.6 with automatic selection. Output continuations differed, and
cache reuse varied for the short prompts. The launcher uses automatic PCIe
selection. Log: `live-pcie-probe-after-fix.result`.

Live KV residency follow-up. Q8_0 with MTP 4, INT8 K/V and 256K max context.
Reducing GPU KV residency from 32,768 to 16,640 cells added 40 primary GPU
expert slots (6,907 to 6,947 combined). The largest resolve group can hold
eight query rows, including a split of a wider suffix-verify window. The
24,052-token request measured 1247.1/39.43 versus 1230.4/39.29 prefill/decode
tok/s. Seven scored requests averaged 39.09 versus 38.29 decode tok/s after
one warmup. The two 7,972-token requests averaged 42.50 versus 40.36 decode
tok/s. Cache reuse and worker history differed between arms. The tested
16,640-cell arm reported no KV overflow. Live residency stays at 32,768.
Logs: `live-kv-mixed-32768.result` and `live-kv-mixed-16640`.

Live MTP confidence follow-up on the restored 32K worker. The first pass
used a fresh process and included an uncached 7,972-token request in the
0.45 arm. Reversing order on the warmed worker yielded 39.93 decode tok/s
at a 0.45 floor and 39.41 at 0.55 over four requests each. The continuations
differed in both passes. A separate warm comparison gave 38.20 decode tok/s
at 0.45 and 38.92 at 0.35 over four requests each. The two 8K continuations
split the result: 45.4 and 36.8 at 0.35, versus 42.5 and 38.4 at 0.45.
The live floor stays at 0.45. Logs: `live-gate-probe.result`,
`live-gate-warm.result`, and `live-gate-lower.result`.

Independent peer staging test. GPU 1 could stage a pinned Q8_0 miss serving
at least two verification rows even when GPU 0 had no PCIe copy queued. It
reserved one expert slot. Through llama-swap, seven requests after warmup
averaged 38.05 decode tok/s with the original engine and 38.03 with the
test binary. The 7,972-token pair fell from 40.20 to 36.02 decode tok/s.
At 24,052 input tokens prefill/decode was 1232.8/40.5 versus 1233.5/40.4.
Both arms used Q8_0, 256K context, INT8 K/V, MTP 4 and the thinking sampler.
The production binary was restored and the scheduling experiment was removed
from the workspace. Logs: `live-peer-independent-control` and
`live-peer-independent` in `mtp4-profile-study`.

FP16 accumulation probe on both 22 GiB RTX 2080 Ti cards. Independent
register-fed MMA chains measured about 85.5 TFLOP/s with either FP16 or FP32
accumulators. Disassembly had 2,048 `HMMA.1688.F16` and 2,048
`HMMA.1688.F32` instructions across the two probe kernels. Synthetic cuBLAS
NT GEMMs with N=640 and K=2560 showed a shape-dependent difference when
writing FP32 output. FP32 accumulation versus FP16 plus output widening
took 0.028–0.029 versus 0.024 ms at 128 rows, 0.048–0.049 ms for both at
512 rows, and 0.121–0.125 versus 0.141 ms at 2048 rows. Relative RMS error
versus FP32 output was 0.10–0.16%. These are isolated instruction and
GEMM measurements. No model quality or live throughput results for FP16
accumulation. Log: `peer-independent/accumulation-probe-fp32-output.result`.

Qwen3.8 Flash Next Q8_0 prefill trace on the dual 22 GiB RTX 2080 Ti rig
with INT8 K/V, MTP 4 and the thinking sampler. Five inputs (31, 127, 517,
7,930 and 24,011 tokens) logged 1,806 FP16-input cuBLAS `Gemm::f16` calls.
None used the exact 128-row shapes that improved in the synthetic test.
The 127-token input used 126 rows, including 96 calls with N=640, K=2560.
By FLOP count the leading shape was T=8192, N=10240, K=2560 (74 calls),
followed by T=8192, N=2560, K=6144 (96 calls). This trace counts calls
and estimated arithmetic work. Log: `gemm-shape-trace.engine.log`.

Replayed six traced shapes with synthetic operands on both cards using Strata's
cuBLAS math mode and 32 MiB workspace. FP16 accumulation with a separate FP32
output conversion took 4.8–13.0% longer on the four 8192-row shapes. At 126 rows
it reduced gate/up time by 10–12% and increased down-projection time by 19%.
FP16 relative RMS error was 0.10–0.41% against the FP32 output. Fixed cuBLAS
algorithms for the three highest-work shapes matched on the synthetic operands.
The best fixed choice per shape and card ranged from 1.3% longer to 2.1% shorter
than the warmed FP32 default. The probes did not measure end-to-end speed or
model quality. No dispatch change was deployed. Logs: `accumulation-traced-matched-gpu*.log`
and `gemm-shapes-fp32-matched-gpu*.log`.

Layer-split trim study on the dual RTX 2080 Ti rig. Automatic placement selected
layers 0–23 on CUDA0 and 24–47 on CUDA1. It allocated 5,581 Q8 expert slots.
The explicit split used 5,581 slots untrimmed and 6,621 with
`--trim-stage-weights`. On the 7,930-token prompt, untrimmed and trimmed gave
844.3/39.4 and 873.9/44.9 prefill/decode tok/s. The peer layout gave
1183.3/46.8. Aggregate decode over the five scored requests after warmup was
38.71, 41.61 and 40.82 tok/s respectively. All used a 256K context limit,
INT8 K/V with 32K resident, MTP 4, and the thinking sampler. Both split arms
used zero pipeline windows. Each arm ran once. None of the five trimmed
continuations matched either comparison. The deployed peer layout was kept.
Logs use the `trim-study-` prefix.

Overlapped layer-split follow-up on the same dual RTX 2080 Ti rig. With
`--pipeline-windows 2`, explicit split 24 and dense-weight trimming, the
cache held 6,476 Q8 experts. The 7,930-token request gave 873.4/38.53
prefill/decode tok/s, with 33 of 69 speculative next windows rolled back.
At 24,011 input tokens it gave 1341.1/38.72, with 28 of 35 rolled back.
The matched peer-cache run gave 1163.0/43.76 and 1277.9/43.11 respectively.
All used MTP 4, the thinking sampler, INT8 K/V with 32K resident and 256K
maximum context. One request per input per arm after a 64-token warmup.
At 8K both emitted 256 tokens. At 24K the pipeline stopped after 114 tokens
and the peer after 134. Sampled continuations differed. Scored peer requests
reported zero decode fetch wait. Its warmup included a 5.6-second graph capture.
Logs use the `pipeline-study-` prefix. A separate same-process study with
the same 6,476 slots ran two 7,930-token requests per arm in symmetric order.
Serial, threshold 0.5 and threshold 0.8 gave 44.0, 45.4 and 46.3 aggregate
decode tok/s. Threshold 0.5 rolled back 30 of 94 speculative next windows.
Threshold 0.8 rolled back 15 of 70. The biggest gap between repeats was
about 10 tok/s. Log: `pipeline-gates.engine.log`.

Live llama-swap reproduction of the xhigh prompt asking for a pelican on
a bicycle in SVG. Used Q8_0, MTP 4, INT8 K/V, 256K context limit and the
thinking sampler. The cold request averaged 36.3 engine decode tok/s over
2,400 tokens. A warmed repeat reused 57 of 62 input tokens and averaged
41.3 engine decode tok/s. In the warmed stream, retokenized text measured
46.3 tok/s in seconds 0–4, 48.3 in 4–10 and 33.9 in the final 17.9 seconds.
The final interval averaged 96.4% GPU 0 and 9.1% GPU 1 utilization by
one-second NVIDIA samples. The cold stream included proxy loading messages,
so only its engine average is comparable. Logs: `live-pelican-sustain.result`
and `live-pelican-warm.result`.

A longer warmed repeat averaged 40.4 engine decode tok/s over 4,096 tokens.
Retokenized stream intervals were 51.5 tok/s in seconds 4–10, 43.0 in 60–70,
and 29.4 in 70–80. From 70–80, average GPU utilization was 96.2% and 7.8%,
respectively, while GPU 0 averaged 1,860 MHz, slightly above its 60–70 mean
of 1,852 MHz. The next two intervals were 33.5 tok/s each. Request-wide
MTP acceptance was 2,442 of 3,951 drafts. This capture has no per-window
acceptance or expert timing. Log: `live-pelican-long.result`.

Traced the same Q8_0 xhigh payload through a private copy of the serving
configuration. One run each with the plain prompt and with an added coding
system message averaged 42.7 and 38.2 engine decode tok/s over 3,600 tokens.
The agent-like replay reached 28.6 tok/s around seconds 5–10 of timed
verification. Compared with its first interval, tokens per window rose from
2.12 to 2.16 and time per window rose from 60.9 to 75.6 ms. In the later
generation phase, average CPU expert time rose from 25.5 to 57.6 ms/window
for the agent-like request and from 26.2 to 65.8 for the plain request.
Reported CPU experts per layer-window rose from 4.78 to 10.94 and 4.97 to
12.32, respectively. GPU 1 processed 793,692 rows across the two phases of
the agent-like request. The engine waited up to 0.82 ms/window for GPU 1
after CPU work. The synthetic system message differs from the live agent's
configuration. Logs: `sustained-window/rounds-summary.txt` and `engine.log`.

Early decode on the same agent replay. Matched all 1,230 timed reasoning
windows to the expert route trace by verification width. The first two
five-second intervals gave 35.2 and 30.2 decode tok/s. Across both GPUs,
coverage of distinct experts per layer dispatch fell from 69.5% to 51.5%
before PCIe offload. Misses rose from 6.67 to 10.39 per dispatch and draft
acceptance rose from 51.4% to 68.2%. Even at a fixed four rows, misses rose
from 8.51 to 13.61 and mean window time from 70.61 to 96.26 ms. GPU cache
coverage recovered to 80.6% at 20–25 seconds, reaching 41.4 tok/s. This is
one synthetic agent replay. Logs: `sustained-cache/control.{route,rounds}.trace`.

Stock versus learned placement at 6,907 fixed slots. On the 1,182-window
held-out trace, stock and learned averaged 11.71 and 9.33 distinct misses
per layer. Among the worst tenth of the first 150 matched agent windows,
they averaged 20.57 and 23.98. Using stock's per-layer slot counts with the
learned expert order averaged 24.12 there. A 50/50 blend of the normalized
rank priors averaged 21.89 in those worst agent windows and 10.15 over the
full held-out trace. This fixed-placement replay charges no transfers and
keeps routes fixed. The training trace excluded the agent and plain replays.
Scripts: `sustained-cache/rank-{tail,quota}.py`.

With live adaptation enabled, the same early agent replay gave 35.7, 36.0,
and 37.9 aggregate decode tok/s over 32 seconds for learned, stock, and the
50/50 blend. At seconds 5–10, speeds were 29.2, 36.0, and 32.5 tok/s, and
distinct expert coverage across both GPU caches was 53.4%, 69.5%, and 66.0%.
The slowest full five-second intervals were 29.2, 32.0, and 32.5 tok/s.
All three used the same binary, 6,907 slots, MTP 4, Q8_0, INT8 K/V, the
256K context limit, and the thinking sampler. Each arm used a fresh worker
and a short warmup. The continuations differed. The learned arm's printed
63.6% rate excludes peer and PCIe routes. Including those routes, the GPUs
handled 598,889 of 780,000 routed rows (76.8%). None of the arms read expert
weights from disk during the scored request. The blend remains a candidate
pending a repeat on long agent turns. Logs: `sustained-cache/early-{base,stock,mix}.engine.log`.

Early refill follow-up. The control ran 24 primary and 16 peer swaps every
eight windows. The candidate allowed 16 and 12 every four windows. In the
second five-second interval, distinct GPU cache coverage rose from 53.4%
to 58.1%, and decode rose from 29.2 to 30.6 tok/s. Across about 32 seconds,
decode fell from 35.7 to 34.2 tok/s and CPU expert time rose from 27.90 to
30.85 ms/window. Both arms used the same Q8_0 serving binary, MTP 4, INT8
K/V, 256K context and thinking sampler. Each used a freshly loaded worker,
one short warmup, and one synthetic agent request. The sampled continuations
differed. The existing refill cadence stays live. Logs:
`sustained-cache/early-{base,burst}.{engine.log,rounds.trace,route.trace}`.

Cost-aware MTP on the blended expert profile. The confidence-only and
cost-aware arms used the same seeded-study CUDA binary, MTP 4, INT8 K/V,
256K context and thinking sampler. The cost-aware arm seeded estimates of
33/42/50/57 ms below 6K and 36/45/53/60 ms below 24K. On one 45-second agent
replay per arm, decode rose from 36.8 to 39.6 tok/s and the slowest full
five-second interval rose from 32.2 to 35.6. CPU expert time fell from 28.98
to 17.24 ms/window as mean width fell from 2.82 to 1.79 rows. Committed
tokens per window fell from 2.06 to 1.59. The sampled continuations differed.
Logs: `sustained-cache/width-{base,cost}.{engine.log,rounds.trace,route.trace}`.

A follow-up compared the blended profile plus the cost-aware policy against
the live binary and learned profile. With one fresh worker and warmup per
arm, the 8,543-token prompt and 768-token continuation measured 708.2 prefill
tok/s in both arms. Decode was 39.3 tok/s live versus 38.3 for the candidate.
The sampled continuations differed. The candidate improved the short agent
replay above and stayed disabled in the live runner after this comparison.
Logs: `sustained-cache/width-long-{current,candidate}.{result,engine.log}`.

Hybrid MTP experiment. The opt-in peer-GPU serve path starts with the usual
confidence rule. After eight eligible windows, a moving average of distinct
CPU expert jobs per routed row switches on the cost rule at 26% and returns
to the confidence rule below 19%. Merged prompt windows, suffix drafts and
chains do not feed the gate. Windows tests for the gate and draft policy
passed, and the Linux CUDA sm_75 benchmark binary built. One enabled and
one disabled run use the same binary and blended expert profile. Logs:
`sustained-cache/hybrid-{on,off}.{result,engine.log,rounds.trace}`.
Over the 3,600-token agent reply, decode rose from 39.3 to 40.8 tok/s.
The answer phase rose from 37.3 to 39.3 tok/s, and the lowest full
five-second interval across the reply rose from 32.6 to 33.0 tok/s.
The gate selected the cost policy in 133 of 1,266 thinking windows and
286 of 325 answer windows. The following 8,543-token prompt with a 768-token
completion went from 702.6/34.5 to 704.2/33.6 prefill/decode tok/s. The
continuations differed. At the thinking-budget transition, prefix reuse
also differed substantially. This affects end-to-end latency beyond the
decode numbers. The live launcher leaves the hybrid option off.

Host row share follow-up. Replacing distinct host jobs with the actual
fraction of routed rows handled by the CPU at the same thresholds raised
the number of thinking windows using cost mode from 133/1,266 to 493/1,369.
The reply fell from 40.8 to 37.6 decode tok/s and its lowest full five-second
interval fell from 33.0 to 30.7. The 8,543-token follow-up improved from
704.2/33.6 to 702.3/36.6 prefill/decode tok/s. One fresh worker per arm,
different sampled continuations and different prefix reuse at the thinking
transition. The Windows policy tests and Linux CUDA build passed. Restored
the distinct-job signal in the source and kept the test binary and logs
privately in `sustained-cache/hybrid-rows.*` and `strata-hybrid-rows`.

Exact thinking-budget handoff. On serial CUDA serving,
`STRATA_SERVE_STOP_BOUND=1` advertises exact output caps and commits no rows
beyond the cap. The API uses the engine cap for the thinking pass and keeps
the parser live if the boundary hits a partial tag or UTF-8 character.
The 22 thinking-budget tests and `serve_stop_bound_test` passed. The Linux
CUDA sm_75 candidate used Q8_0, MTP 4, INT8 K/V, 256K context, the live
expert profile and the requested sampler. The bounded arm reused all but
the 19 wrap-up tokens at all four tested handoffs, reading them in
188–255 ms. Logs: `bounded-thinking/bound-{on,off}.{engine.log,server.log,result}`.
The matched unbounded arm fell back at one of four handoffs. At a 258-token
budget, it reused 89 of 370 tokens and reread 281 in 3,369 ms. The bounded
arm reused 351 and read 19 in 194 ms. Both reused 2,793 of 2,812 tokens on
the 3,600-token replay. Sampled continuations differed. The tested binary
and server update are enabled in the Q8 llama-swap runner. An authenticated
smoke request completed both phases and reused 95 of 114 tokens, reading
only the 19 wrap-up tokens in 273 ms. Eight cancellation tests also passed.

DACAN PCIe-offload comparison on the live Q8 worker. DACAN reports 72.4
tok/s on Swift 1.5 Q8_0, with two 32-core Ice Lake Xeons, two 22 GB 2080 Ti
cards and greedy decoding. Its native engine source is private. Six
interleaved 320-token runs of the warmed SVG agent prompt used the thinking
sampler on this rig, all reusing 67 input tokens. Default and per-request
`pcie_frac=0` yielded 51.31 and 50.68 aggregate decode tok/s respectively,
960 scored tokens per arm. The mixed cold/warm sweep confirmed zero
PCIe expert fetches with the override. Its fresh 7,760-token prompt on the
default arm measured 1,067.0 prefill and 36.6 decode tok/s. The repeat
with offload disabled reused 7,755 prompt tokens, so its prefill rate is
not comparable. The live worker keeps the default offload policy. Logs:
`bounded-thinking/dacan-pcie{,-warm}.result`.

A lossless format probe sampled 73,728 Q8_0 blocks from routed expert
tensors across the model shards. Byte entropy of the quantized values was
7.677 bits per weight. Level-1 zlib expanded the sampled 2.51 MB to 2.65 MB,
or 2.62 MB after bitplane transpose. Seven-bit storage with a per-block
outlier bitmap and literal outlier bytes used 3.08 MB. These are size
measurements on sampled weights, with no decode throughput test.

Sustained cache history on the same dual 2080 Ti rig. The candidate keeps
the existing decay until 512 generated tokens, then uses 0.98. At the next
native generation it restores the original decay and scales the counts to
match that shorter history. MTP 4, Q8_0, INT8 K/V, 256K context and the thinking
sampler stayed fixed. The first 3,600-token agent replay went from 37.6 to
42.0 decode tok/s and the plain replay from 42.9 to 44.8. The agent answer
phase went from 36.3 to 40.1 tok/s and 52.83 to 44.23 ms of CPU expert work
per window. The slowest full five-second reasoning interval fell from 30.2
to 28.4 tok/s. The candidate and control used different binaries and their
continuations differed. Logs: `sustained-cache/{control,history}.result`
and `*.engine.log`. The rejected-draft accounting trial fell back on an
unsupported window and was removed.

With the same CUDA sm_75 binary in both arms, the 3,600-token agent replay
went from 39.2 to 42.3 decode tok/s with `STRATA_ADAPT_LONG_DECAY=0.98`.
Answer decode went from 36.2 to 42.8 tok/s, and CPU expert work in that
phase fell from 59.76 to 41.11 ms/window. The slowest full five-second
reasoning interval went from 28.3 to 30.4 tok/s. The next request, an
8,543-token prompt with 384 output tokens, went from 701.6/33.8 to
708.4/26.3 prefill/decode tok/s. The option was inactive during that short
continuation, but the two workers entered it with different GPU cache
contents and sampled different output. One worker and one measured run per
arm. The live launcher keeps the option disabled. Logs:
`sustained-cache/repeat-{off,on}.result`, `*.engine.log` and `*.rounds.trace`.

Prompt-conditioned placement replay. Captured per-layer prompt and decode
routes for six Q8_0 requests on the peer layout (657–7,930 input tokens).
Replayed 6,907 initial slots, the existing rank prior, and up to 40 adaptive
refills per eight windows. Prefill scores count distinct expert IDs per four
prompt rows. With up to 128 one-time admissions, full-prompt scores reduced
the six-request total logical DDR3 expert bytes by 3.18% after charging for
all uploads, and by 1.35% over the first 16 decode windows. The 7,930-token
request read about 777 MiB more. This replay holds routing fixed and models
both GPU caches as one pool. It does not measure elapsed time, PCIe overlap,
or time to first token. Log: `prompt-placement-replay.result`.

Using the last 256 prompt rows to bias the existing adaptive refills for
the first 24 windows, with no upfront uploads and the existing decode-use
eligibility check, saved 1.08% across the six requests and 354 MiB on the
7,930-token request. Full-prompt bias reached 1.33% across the six but lost
105 MiB on the 7,930-token request. These replay variants were not deployed.
Log: `prompt-placement-confirmed.result`.

The 7920-token repeated-text prompt completed prefill in 6.653 s (1190 tok/s) with both routed-copy
filters and the eight-slot peer ring. Decode was 12.5 tok/s in that peer configuration without MTP.
The overlap fix built on Linux CUDA sm_75. The lean overlap timing above predates that fix.
One run per configuration. Log: `long-route-peer-on`.

Comparable reports: [two 2080 Ti cards and two Xeons](https://github.com/Niko1221/Strata/pull/3929)
reached 51 decode tok/s on UD-IQ4_XS, and the [eight-card Turing fork](https://github.com/fushengss/Strata-2080TI)
reported 57–60 decode and 1080 prefill tok/s at 4K on Q8_0 with 99.8% expert cache hits. Its prompt changes
preserve expert slots by splitting long prompts and fix contention from inherited thread affinity.
[One-card Turing MTP versus DFlash2](https://github.com/Niko1221/Strata/issues/2197) favored MTP on four
IQ3_XXS prompts. These reports differ in model quantization, memory residency or hardware from this rig.

2026-11-20 Wave 1 & Wave 2 host/peer/GPU optimizations (`strata-opt-v2`) on the same dual 2080 Ti 22 GB +
Xeon E5-2696 v3 rig (Q8_0, MTP 4, INT8 K/V 32K resident, 256K context, `--vram-reserve-mib 1000`, thinking
sampler `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`,
`reasoning_effort="xhigh"`):
- Fixed startup NVMe thrashing when 100% of experts live in VRAM + RAM complement (`generate.cpp`: disable
  default file-tier `io_prefetch` and `RouterLookahead` when `unbacked == 0`, eliminating ~50.4 GB of unused
  `pread` calls and cutting warm TTFT from 7.34 s to 0.83–0.89 s).
- Fixed upstream `STRATA_FUSE_HEAD_GR=1` + `STRATA_HC_Q8=1` correctness bug (`verify.cpp`: `mix_q8` path now
  honors `fuse_head_gr` and applies layer 47's FFN output).
- Added opt-in `STRATA_EXCHANGE_ROTATE=1` soft-commit pointer rotation + portable `xstage_`, `STRATA_ADAPT_ASYNC_D2H=1`
  layer-ordered D2H/H2D overlap without host stream sync, `STRATA_PEER_ASYNC=1` dedicated GPU 1 submit thread,
  `STRATA_POOL_FUSE_QH=1` fused L1 Q8_0 `quant_h` in Phase 5, `STRATA_COMBINE_DIRECT=1` fused mapped+hits+combine
  kernel (`native_moe_combine_multi_mapped`, -96 launches/window), `STRATA_TSUM=1` transposed butterfly support
  inside `gr_up_q8_q32_kernel`, and `STRATA_PRECAPTURE_MAX_T=6` startup graph pre-capture before `READY`.
- Verified on rig: `file_expert_source_test` (`--rotation-gpu`, `--resident-gpu` 6/6, `--peer-gpu` 6/6),
  `native_arithmetic_parity` (4,948,992 bitwise comparisons with `STRATA_Q8_CPU_PAIR=1 STRATA_POOL_FUSE_QH=1`),
  `native_multi_parity` (`combine mapped (direct) bitwise (8 cases)`), `gr_parity` (`STRATA_TSUM=1 STRATA_GR_Q8_PFS=1
  STRATA_GR_Q32_G=2`, 0 failures), and locally `serve.test_server.ThinkingBudget` (22/22) + `git diff --check`.
  HIP/SYCL/Metal builds were not run (no HIP/SYCL/Metal toolchains on this machine).
- Measured non-CPU window time fell from 24.7–26.9 ms/window (`strata-exact-limit`) to 19.4–21.2 ms/window
  (`strata-opt-v2`): `peer host submit` 1.4–2.2 → 0.01 ms, `peer wait` 0.7–1.9 → 0.1–0.4 ms, `adapt join`
  0.8–1.0 → 0.00–0.03 ms, `GPU-reach wait` 14.5–16.4 → 13.9–15.4 ms, `other` (capture stalls) 0.00 ms.
- Live-sampling 3-arm A/B (`opt-v1/live_ab/{ctrl,opt-v2,opt-v2-mmap}.*`, one fresh worker per arm, sampled
  continuations differed):
  - `warm`: 7.34 s / 29.7 tok/s (`ctrl`) → 0.89 s / 36.7 (`opt-v2`) → 0.83 s / 49.0 (`opt-v2-mmap`)
  - `sql` (256t): 33.7 (5s floor 28.9) → 39.9 (36.6) → 39.7 (38.0) tok/s
  - `agent2k` (2048t): 42.2 (floor 36.4, 50.9 s) → 47.0 (floor 39.3, 46.0 s) → 46.4 (floor 40.8, 46.7 s) tok/s
  - `long8k` (7868t pp / 256t dec): 1092.3 / 40.3 → 1078.7 / 48.3 → 1061.1 / 42.2 tok/s
  - `sql2` (fresh 256t post-2K+8K): 37.8 → 36.2 → 41.0 (floor 39.7) tok/s
  Default `--ple-io direct` (`stage 0.01 ms/win`) beat `--ple-io mmap` (`stage 0.68–0.94 ms/win`);
  `STRATA_ADAPT_LONG_DECAY=0.98` raised sustained hit rates +3.3 to +6.0% without hurting `sql2`.
- Rejected / reverted: `--vram-reserve-mib 640` (too low, 158 MiB free), `STRATA_GDN_SPLIT=1` (incompatible with
  `--lookup-max-t 12` batched GDN commit), `STRATA_SIDE_MIXER=2` / `v2-mmvq` / `v2-prio` (regressed `GPU-reach wait`
  +0.2–1.0 ms/win on this sm_75 card).
- Deployed `strata-opt-v2` + `--aux-cpus auto` + default `--ple-io direct` + Wave 1/2 opt-in flags +
  `STRATA_ADAPT_LONG_DECAY=0.98` to `/home/ubuntu/models/swap/Runner/strata-qwen.json` (backup at
  `strata-qwen.json.bak-20261120`). Authenticated live `llama-swap` verification on `Qwen3.8-Flash-Next-Q8`:
  `agent2k` 45.7 tok/s overall (44.7 thinking, 49.1 answer with 1653/1672 reused in 269 ms), `long8k` 1075.7 pp /
  47.4 dec tok/s, 645 MiB free on GPU 0 and 205 MiB free on GPU 1, 27.3 GB host memcpy avoided by rotation,
  0 file-tier expert reads.

### Upstream v0.2.16 merge (2026-11-20) — engine 0.1.62 + `STRATA_PF_PEER_OWN=1`

- Merged upstream `origin/main` (`58ee32277`, v0.2.16, engine 0.1.62, new `engine/` + `terminal/` + `app/`
  layout) while preserving all custom Codex + Wave 1/2 opt-in flags. Pre-upstream backup preserved at branch/tag
  `backup/pre-upstream-20261120` (`bc1cd73ed`) and rig `/home/ubuntu/models/LLAMA-CPP/Strata-turing-test/source/`.
- Conflict/compat fix 1: updated `native_quant_h_blockable` / `native_quant_h_range` in
  `engine/src/kernels/cpu/native_expert.cpp` for upstream `STRATA_OWN_CPU_QUANT=1` (`f.d_act == 8`,
  `traits(f.d_act).from_float(...)`).
- Conflict/compat fix 2 (`STRATA_PF_PEER_OWN=1`, opt-in in `engine/src/prefill/prefill.cpp`): upstream v0.2.16
  removed `llama.cpp` MMQ (`STRATA_PF_OWN_ONLY`), which caused `Prefill::set_peer_buffers` to decline peer
  prefill. With `STRATA_PEER_RESIDENT=1`, that left GPU 1's 4,170 experts on mmap fallback during prefill
  (14–35 GB NVMe reads per prompt; `sql` TTFT 36.2 s, `long8k` 165 tok/s). Added opt-in `STRATA_PF_PEER_OWN=1`
  running GPU 1's compact peer groups on Strata's own fused native int8 kernels (`fused::quantize_act_native` +
  `group_bounds` + `experts_native`, ring-bounded streamed groups, no MMQ gather buffers) while GPU 0 runs
  `fz_staged` concurrently. Default path (`STRATA_PF_PEER_OWN` unset) is unchanged.
- Validation (passed on rig CUDA `sm_75`, dual RTX 2080 Ti 22 GB + local; HIP/SYCL/Metal builds not run):
  - Local: `PYTHONPATH=terminal python -m unittest serve.test_server.ThinkingBudget` (22/22 OK), `git diff --check` clean.
  - Rig CPU/GPU unit & parity (`source-0216`): `nv_defaults_test` (ok), `adapt_history_test` (passed),
    `STRATA_Q8_CPU_PAIR=1 STRATA_POOL_FUSE_QH=1 native_arithmetic_parity` (4,948,992 finite bitwise checks),
    `file_expert_source_test --rotation-gpu / --resident-gpu / --peer-gpu` (PASS, 6/6 physical 2-GPU),
    `native_multi_parity` (0 failures), `STRATA_TSUM=1 STRATA_GR_Q8_PFS=1 STRATA_GR_Q32_G=2 gr_parity` (0 failures).
  - Rig standalone benchmark (`strata-0216-opt-v2`, `STRATA_PF_PEER_OWN=1`, `STRATA_PF_PEER_RING=16`, Q8_0, MTP 4,
    INT8 K/V 32K resident, 256K ctx, thinking sampler):
    - `warm`: TTFT 0.831 s, 51.15 tok/s client (48.5 engine)
    - `agent2k` (ring 8 run): 46.59 tok/s overall, 49.3 tok/s answer (1,628/1,647 reused in 280 ms)
    - `long8k` (7,753t, 1 chunk): 1,076.7 pp client / 1,086.7 pp engine (7.14 s), 42.37 dec tok/s, 0.0 MB expert file reads
    - `long16k` (15,751t, 2 chunks): 1,116.9 pp client / 1,120.9 pp engine (14.05 s), 47.20 dec tok/s
    - GPU memory: 6,917 experts in VRAM (2,747 GPU 0 + 4,170 GPU 1), 659 MiB free GPU 0 / 303 MiB free GPU 1.
  - Deployed to live `llama-swap` (`Strata-Qwen.sh` → `source-0216/terminal`, `strata-qwen.json` →
    `source-0216/build/strata-0216-opt-v2` + `STRATA_PF_PEER_OWN=1` + `STRATA_PF_PEER_RING=16`; backups at
    `Strata-Qwen.sh.bak-pre0216`, `strata-qwen.json.bak-pre0216`). Live authenticated verification on
    `Qwen3.8-Flash-Next-Q8`: `warm_followup` 47.27 tok/s, `live_long8k` (7,753t) 1,088.4 pp engine / 1,080.0 client,
    0.0 MB expert file reads, 653 MiB free GPU 0 / 301 MiB free GPU 1.
  - Cold startup optimization (`STRATA_UNBUFFERED_LOAD=1`, Linux kernel AIO + `O_DIRECT`): cut 90.23 GiB RAM
    complement from 183 s (`78 s` `cudaHostAlloc` + `105 s` mmap copy) to **84 s** (`28 s` `cudaHostAlloc` + `56 s`
    `O_DIRECT` AIO), reducing end-to-end cold start through `llama-swap` from **219–222 s → 133.2 s** (−40%) with
    zero runtime regression (`warm_8k` 7,753t: `1,089.3` pp engine / `1,081.9` client, `49.9` dec engine / `50.49`
    client, `0.0 MB` file-tier reads). Full summary in `docs/DUAL_2080TI_Q8_BENCHMARKS.md`.

### Upstream v0.2.17 merge (2026-11-20) — engine 0.1.63

- Merged upstream `origin/main` (`3142b66b9`, v0.2.17, engine 0.1.63); pre-merge backup preserved at branch/tag
  `backup/pre-0217-20261120` (`8b0e8f1a6`) and rig `/home/ubuntu/models/LLAMA-CPP/Strata-turing-test/source-0216/`.
- Conflict resolutions:
  - `engine/src/kernels/cpu/pool.cpp`: moved opt-in `STRATA_POOL_FUSE_QH=1` to `mode_ == 8` so upstream's new
    default `STRATA_POOL_DEP=1` keeps `mode_ == 7`.
  - `engine/src/prefill/prefill.cpp`: kept opt-in `STRATA_PF_PEER_OWN=1` + `STRATA_PF_PEER_FIT=1` +
    `STRATA_PF_PEER_ROUTED=1` alongside upstream's new `peer_i8` / `wmma_l` peer prefill paths.
  - `engine/src/core/expert_source.cpp`: combined upstream's `peer->direct_mode()` output routing with fork's
    `peer_staged_expert` / `peer_staged_blob` args.
  - `engine/src/core/nv_defaults.cpp` + `nv_defaults_test.cpp`: merged upstream `sm_120` + `STRATA_ADAPT_FETCH=2`
    with fork `sm_75` defaults/tests.
  - `terminal/serve/test_server.py`: kept both fork `exact_limit` tests and upstream `budget_alias` tests.
- Validation (passed on rig CUDA `sm_75` `source-0217` + local; HIP/SYCL/Metal not run):
  - Local: `PYTHONPATH=terminal python -m unittest serve.test_server.ThinkingBudget` (26/26 OK), `git diff --check` clean.
  - Rig CPU/GPU unit & parity: `nv_defaults_test` (ok), `adapt_history_test` (passed),
    `native_arithmetic_parity` (4,948,992 finite bitwise checks each with `STRATA_POOL_FUSE_QH=1` and `STRATA_POOL_DEP=1`),
    `file_expert_source_test --rotation-gpu / --resident-gpu / --peer-gpu` (PASS, 6/6 physical 2-GPU),
    `native_multi_parity` (0 failures), `gr_parity` (0 failures).
  - Rig standalone (`strata-0217-opt-v2`, `package_throttle_count` delta = 0): cold start `129.28 s`, `warm`
    `0.755 s` TTFT / `46.21` tok/s, `long8k` (7,753t) `1,096.2` pp engine (`1,088.7` client) / `44.34` dec tok/s,
    `agent2k` (2048t) `47.71` tok/s overall (`45.27 s` total, `48.7` thinking, 1,628/1,647 handoff reused in `277 ms`),
    `0.0 MB` file-tier reads, 659 / 303 MiB free VRAM.
  - Live `llama-swap` (`Strata-Qwen.sh` → `source-0217/terminal`, `strata-qwen.json` → `source-0217/build/strata-0217-opt-v2`,
    backups at `*.bak-pre0217`): cold spawn + first reply `128.90 s`, `live_long8k` (7,753t) **`1,096.8` pp engine
    (`1,089.4` client) / `52.1` dec engine (`52.69` client)**, `0.0 MB` file-tier reads, 653 / 301 MiB free VRAM.
- **2026-11-21 community fork audit & `sm_75` Q8_0 tests (`strata-0217-opt-v3`):**
  - **Adopted (code, MIT, opt-in): `STRATA_Q8_LOADX=1`** in `engine/src/kernels/cuda/native_mmvq.cu` (ported from
    `fushengss/Strata-2080TI` commit `c9b001b`, gated opt-in behind `STRATA_Q8_LOADX=1` so the default path stays
    byte-identical). Loads each column's `Q8_1` activation once per block across `ROWS=2` rows for
    `SmallTraits<Q80Block, 8>`.
    - Parity: `mmvq_multi_parity` **148,480 / 148,480 outputs bitwise equal, 0 differ** (default, `STRATA_Q8_LOADX=1`,
      and `STRATA_TSUM=1 STRATA_Q8_LOADX=1`).
    - Microbench (`q8_gemv_bench --cols 2,3,4,5 --iters 80 --bw 616` on RTX 2080 Ti, `STRATA_TSUM=1`): at `T=4`,
      `GDN qkv` `90.6 → 56.8 µs` (−37.3%, `307 → 490 GB/s`), `GDN gate` `55.9 → 35.6 µs` (−36.3%), `GDN/QSA out`
      `53.7 → 34.9 µs` (−35.0%), `QSA q` `87.2 → 67.4 µs` (−22.7%), `head 2560->248320` `1671.4 → 1317.3 µs`
      (−21.2%, `404 → 513 GB/s`). Beat `STRATA_NO_MMVQ_ROWS2=1` on every shape (`66.5 / 41.4 / 38.8 / 79.0 / 1734.1 µs`).
    - End-to-end greedy A/B (`strata-0217-opt-v3`, unlocked clocks): `GPU-reach wait` fell on every prompt by
      **−0.54 to −1.09 ms/window** (`warm` `15.75 → 15.06 ms`, `50.3 → 51.1 tok/s`; `code` answer `15.98 → 14.89 ms`,
      `41.6 → 44.0 tok/s`; `math` `15.71/15.77 → 14.97/15.06 ms`, `34.5 → 37.2 tok/s`; `long10k` `15.98 → 15.44 ms`,
      `37.5 → 38.4 tok/s`). Zero extra VRAM or GPU power.
  - **Adopted (live deployment only, external weight file under Qwen Community License 1.0): `mtp/rt-tuned`**
    (`DevDock-AI/Speedy` v0.5.0 self-distilled `mtp-tuned-dense.bin`, 116,099,072 B, SHA-256
    `dfe18647e0c95d05302907be88f021590119645a1567fcd770c8d309df852d75`, kept in `mtp/rt-tuned/` with license notice;
    stock `mtp/rt/` preserved). Lossless (target verifies every token). Fixed-cache greedy A/B (`--adapt-every 1000000`,
    `STRATA_Q8_LOADX=1`): `warm` `83.3% → 87.0%` (`51.4 → 51.6 tok/s`, identical SHA `af45a9b3`), `math` `77.8% → 79.6%`
    (`27.4 → 28.3 tok/s`), `long10k` `67.4% → 73.1%` (`2.48 → 2.85 tok/win`, `39.4 → 43.1 tok/s`, +9.4%); adaptive
    greedy A/B `long10k` `62.2% → 73.2%` (`38.4 → 42.1 tok/s`); sampled A/B `long10k` `42.4 → 44.8 tok/s`, `agent1k_b`
    `41.4 → 45.4 tok/s`.
  - **Rejected: GPU clock lock (`sudo nvidia-smi -lgc 1900,2100`)** on GPU 1 (`1350 → 1875 MHz`) and both GPUs.
    Zero prefill gain (`long10k` `762.4 → 760.7 / 761.4 tok/s`) and zero `GPU-reach wait` gain (`15.06 → 15.11 / 15.19 ms`),
    while adding +35 W GPU 1 power (`79 → 115 W`), +9°C GPU temp, and pushing Xeon `package_throttle_count` delta from
    `39 → 3,750 / 5,719`. Reverted with `nvidia-smi -rgc`.
  - **Live `llama-swap` verification (`strata-0217-opt-v3` + `STRATA_Q8_LOADX=1` + `mtp/rt-tuned`, backup at
    `strata-qwen.json.bak-pre-loadx-20261121`):** cold spawn + `warm` **`128.79 s`** (`51.9 tok/s`, `20/23` = 87.0%
    drafts accepted), `live_long8k` **`1,108.7 tok/s` prefill** (`7.02 s` TTFT) / **`46.1 tok/s` decode**, `649 / 301 MiB`
    free VRAM (`60°C / 47°C`). Not run: HIP, SYCL, Metal builds.
- **2026-11-22 prefill-16K + HC region + KV prefetch + shared Gumbel + CPU governor A/B (`strata-0217-opt-v3`):**
  - **Adopted: `--prefill auto:16384` + `STRATA_PF_HC_REGION=1` + `STRATA_KV_PREFETCH=1` + `--vram-reserve-mib 800 --peer-reserve-mib 1200`.**
    Auto chunk increased from `8,192 → 16,384` tokens (eliminating the 8K–16K 2-pass prefill cliff):
    - `long9k` (9,340t): `721.9 → 1,194.1–1,195.4 tok/s` (**+65.6%**, TTFT `12.98 → 7.87 s`).
    - `long15k` (15,029t): `1,135.6 → 1,346.3–1,348.0 tok/s` (**+18.7%**, TTFT `13.29 → 11.20 s`).
    - Safety catch: at `--peer-reserve-mib 1000`, GPU 1 dropped to `28–29 MiB` free at chunk 16384; raising to
      `--peer-reserve-mib 1200` restored `231–234 MiB` free on GPU 1 (`450 MiB` free on GPU 0) with `0` file reads.
  - **Adopted: `STRATA_SPEC_COUPLED=1` + `STRATA_SPEC_GUMBEL=1`** (lossless sampled drafting, paired with `mtp/rt-tuned`
    and `STRATA_Q8_LOADX=1` at `temp=1.0, top_p=0.95, top_k=20, xhigh`, matched thermal load `throttle_delta 1648 vs 1616`):
    - `warm`: `50.9 → 54.5 tok/s` (`87.0% → 95.2%` accepted).
    - `long9k`: `44.5 → 48.2 tok/s` (**+8.3%**, `57.4% → 74.5%` accepted, `2.21 → 2.69 tok/win`).
    - `long15k`: `47.9 → 55.1 tok/s` (**+15.0%**, `59.8% → 76.1%` accepted, `2.33 → 3.16 tok/win`).
    - `code1k`: `43.1 → 43.6 tok/s` (`67.7% → 71.6%` accepted).
    - `math1k`: `35.4 → 39.5 tok/s` (**+11.6%**, `72.3% → 77.7%` accepted).
  - **Rejected: CPU `performance` governor** (`schedutil → performance` inline on the same loaded server): triggered
    immediate Xeon thermal throttling (`throttle_delta 0 → 2,188`) and regressed every prompt (`long9k 44.0 → 36.0`,
    `long15k 47.7 → 47.2`, `code1k 42.9 → 41.5`, `math1k 38.1 → 36.7 tok/s`). Kept `schedutil`.
  - **Live `llama-swap` verification (backup `strata-qwen.json.bak-pre-pf16k-20261122`):**
    cold spawn + `warm` **`130.78 s`** (`53.5 tok/s`, `20/22` = 90.9% accepted); `live_long9k` (9,338t)
    **`1,192.8 tok/s`** prefill (`7.87 s` TTFT) / **`47.1 tok/s`** decode; `live_long15k` (15,027t)
    **`1,344.6 tok/s`** prefill (`11.23 s` TTFT) / **`54.2 tok/s`** decode; `450 / 231 MiB` free VRAM (`64°C / 47°C`);
    `0` file-tier expert reads (`92.78 GiB` RAM complement).
- **2026-11-23 upstream v0.2.20 merge (`923e2df4d`, engine `0.1.66`, 361 upstream commits; backup `backup/pre-0220-20261123` at `821b284b1`):**
  - Merged `origin/main` into `main` (`0faeb1ed0`), resolving 7 conflicts (`cpu.cmake`, `nv_defaults.cpp`,
    `nv_defaults_test.cpp`, `pool.cpp`, `kv_stream.cu`, `prefill.cpp`, `generate.cpp`) plus 2 semantic updates:
    - **`pool.cpp` silent `mode_ == 8` collision:** upstream claimed mode 8 (`range_fn_`) and mode 9 (`prefetch_task`);
      moved opt-in `STRATA_POOL_FUSE_QH=1` to **`mode_ == 10`** and preserved upstream `static_slices_`.
    - **`file_expert_source_test.cpp` update for upstream `#6583` (`307ccd1ba`):** upstream now reserves
      `stage_lend_regions` `{0,1}` before the cold complement tail under bounded RAM budgets; updated bounded budget
      `2 * bytes → 3 * bytes` and asserted `has_resident(0, 1)` + `!has_resident(0, 6)`.
  - **Passed (CUDA `sm_75`, GCC 16.2.1, `source-0220` / `build/strata-0220-opt-v1`, 187/187 targets + local Python):**
    - `PYTHONPATH=terminal python -m unittest serve.test_server.ThinkingBudget` — **26/26 OK**
    - `./build/nv_defaults_test` — **ok**; `./build/adapt_history_test` — **passed**
    - `STRATA_Q8_CPU_PAIR=1 STRATA_POOL_FUSE_QH=1 ./build/native_arithmetic_parity` (mode 10) and `STRATA_POOL_FUSE_QH=0`
      (`STRATA_POOL_DEP=1`) — **4,948,992 finite bitwise comparisons passed** each
    - `STRATA_TSUM=1 STRATA_Q8_LOADX=1 ./build/mmvq_multi_parity` — **148,480 / 148,480 bitwise equal, 0 differ**
    - `./build/file_expert_source_test` (`--rotation-gpu`, `--resident-gpu` 6/6, `--peer-gpu` 6/6) — **PASS**
    - `./build/native_multi_parity` — **0 failures**
    - `STRATA_TSUM=1 STRATA_GR_Q8_PFS=1 STRATA_GR_Q32_G=2 ./build/gr_parity` — **0 failures**
    - `./build/kv_window_parity` — **PASS** (`int8` & `k8v4`, direct & graph; overflow 0, bad 0, stale 0)
  - **Live `llama-swap` verification (backups `source-0217/`, `Strata-Qwen.sh.bak-pre0220-20261123`,
    `strata-qwen.json.bak-pre0220-20261123`):**
    cold spawn + `warm` **`130.81 s`** (`50.9 tok/s`, `20/22` = 90.9% accepted); `live_long9k` (9,338t, 1 chunk)
    **`1,197.6 tok/s`** prefill (`7.85 s` TTFT) / **`45.5 tok/s`** decode (`143/226` acc); `live_long15k` (15,027t,
    1 chunk) **`1,350.3 tok/s`** prefill (`11.18 s` TTFT) / **`51.5 tok/s`** decode (`143/210` acc);
    `591 / 373 MiB` free VRAM (`+141 / +142 MiB` vs v0.2.17; `706 MiB` peer free after load, `62°C / 47°C`);
    `THROTTLE_DELTA=0`; `0` file-tier expert reads (`93.06 GiB` pinned RAM). Not run: HIP, SYCL, Metal builds.
- **2026-11-23 v0.2.19/v0.2.20 `sm_75` Q8_0 kernel & flag audit (`strata-0220-opt-v1`):**
  - **Microbenchmarks (`sm_75` RTX 2080 Ti + Xeon E5-2696 v3 DDR3-1866):**
    - `native_expert_bench` (real Q8_0 shard 4 layer 0, `G=10`, bitwise equal `0 differing`):
      - `T=1`: mode 0 `140.0 µs` vs `STRATA_EXPERT_Q8_V2=1` `119.2 µs` vs **`STRATA_EXP_MODE=8` `110.8 µs`** (−7.0%).
      - `T=2`: mode 0 `212.8 µs` vs `STRATA_EXPERT_Q8_V2=1` `127.2 µs` vs **`STRATA_EXP_MODE=8` `119.4 µs`** (−6.1%).
      - `T=4`: mode 0 `296.3 µs` vs `STRATA_EXPERT_Q8_V2=1` `152.3 µs` vs **`STRATA_EXP_MODE=8` `123.2 µs`** (**−19.1%**, `473 GB/s`).
    - `kq_cpu_bench` (`q8_0/q8_0`, 1 GiB DRAM streaming, 16T / 1T):
      - v0.2.20 `dot_q8_0_q8_0_x4_avx2` (`Q8_CPU_PAIR=0, KQ256=0`): `nt=4` `41.8 / 3.6 GB/s`.
      - `STRATA_Q8_CPU_PAIR=1` alone: `nt=4` `48.0 / 4.6 GB/s`.
      - **`STRATA_Q8_CPU_PAIR=1 + STRATA_KQ256=1`**: `nt=1` `53.6 / 10.8`, `nt=2` `52.3 / 8.7`, `nt=4` **`50.5 / 5.3 GB/s`** (+20.8% vs `dot_x4`, +5.2% 16T / +15.2% 1T vs `Q8_CPU_PAIR` alone).
    - `dense_i8_tc_test` passed on `sm_75` (`Q8_0` `rel_rms=1.15e-07`), `vhead_bitplane_test` skipped (`sm_80+`). In `q8_gemv_bench` (`T=2..5`), `STRATA_Q8_LOADX=1` beat `STRATA_DENSE_I8_TC_MIN_T=2` across every matrix (`head` `T=4`: `1,423.9 vs 2,046.2 µs`; `GDN qkv` `T=4`: `76.0 vs 101.0 µs`).
  - **Rejected from full `sm_86`/`sm_89` stack:** `STRATA_ADAPT_LAG=2` regressed `adapt join` (`0.00 → 0.55–0.75 ms/win`) and conflicted with overlap; `STRATA_DEQUANT_SIDE=1` cost 48 MiB VRAM (`591 → 543 MiB`) with zero prefill gain (`1,130.4 vs 1,130.7 tok/s`); `STRATA_SIDE_MIXER=2` raised `peer wait` (`0.16–0.27 → 0.64–0.93 ms/win`).
  - **Adopted & live-verified (`strata-qwen.json.bak-pre-exp8-kq256-20261123`):** replaced `STRATA_EXPERT_Q8_V2=1` with `STRATA_EXP_MODE=8` and added `STRATA_KQ256=1`.
    - Matched greedy `warm`: `59.88 → 59.29 ms/win` (`CPU 38.56 → 38.17 ms`, `peer wait 0.25 → 0.12 ms`, `48.2 → 48.7 tok/s`).
    - Live `llama-swap` (`temp=1.0`, `xhigh`): `code1k` `47.5 tok/s` (`37.06 ms/win`, `GPU-reach 13.56 ms`, `peer wait 0.13 ms`, `stage 0.01 ms`); `long9k` `1,132.3 pp` (`peer wait 0.11 ms`, `stage 0.01 ms`); `long15k` `1,316.9 pp` / `52.9 dec` (`stage 0.01 ms`); `THROTTLE_DELTA=0`, `0` file-tier reads, `583 / 373 MiB` free VRAM (`706 MiB` free after load).
  - **Also enabled elastic CPU vision (`strata-qwen.json.bak-pre-vision-20261123`):** built `build-vision/bin/strata-vision` (CUDA `sm_75` + native AVX2/FMA tower) + `Pillow 13.0.0`, added `--vision` + `"vision": {"gpu": false, "threads": 18, "max_tokens": 1024, "elastic": true, "elastic_idle_s": 120}` (0 MiB VRAM cost, 0.9 s on-demand load), verified live via API & WebUI.
- **2026-11-26 `zongxinqian/strata-ampere` cherry-pick audit & benchmarks (`strata-0220-opt-v1`, 2× RTX 2080 Ti 22 GB NVLink + Xeon E5-2696 v3 DDR3-1866):**
  - **Implemented & adopted: opt-in persistent cross-request rolling suffix cache (`STRATA_SUFFIX_CACHE=1`):**
    - Ported from `zongxinqian/strata-ampere` (MIT, `c97837249` / `a60ca2164`) into `engine/include/strata/spec/rolling_suffix.hpp`, `engine/include/strata/spec/suffix_drafter.hpp`, `engine/src/spec/suffix_drafter.cpp`, `engine/src/spec/suffix_drafter_test.cpp`, and `engine/src/program/generate.cpp` (`--serve` only, opt-in off by default, filters `kImagePad` on multimodal turns, 262K-token ring-compacted trigram index, ~24 MiB RAM, 0 MiB VRAM).
    - **Passed:** `./build/suffix_drafter_test` (`OK`, including cross-request persistence + ring compaction unit tests) and CUDA `sm_75` build of `strata`. Not run: HIP, SYCL, Metal builds.
    - **Measured (`Qwen3.8-Flash-Next` Q8_0, greedy `temp=0`, default `--lookup-max-t 12`):**
      - `T1_seed_schema` (miss / empty cache): `34.1` vs `33.7 tok/s` control (`0.00 ms/win` overhead).
      - `T2_cross_req_reuse` (independent cross-request dataclass rewrite, no code in prompt): `32.9 tok/s` control (`79` windows, `3.71 tok/win`) → **`33.9 tok/s`** (+3.0% excl. 1-time `T=12` graph capture, `64` windows, `4.58 tok/win`, `85/99` suffix drafts accepted) on first cross-request hit → **`40.6 tok/s`** (+23.4%, `38` windows, `7.71 tok/win`) → **`46.7 tok/s`** (+41.9%, `28` windows, `10.46 tok/win`, `265/266` accepted, `stage 0.04 ms/win`) on warm repeated boilerplate.
      - `T3_novel_prose` (zero overlap): `48.6` vs `48.5 tok/s` control (`stage 0.02 ms/win`, 0% regression).
      - Live `llama-swap` verified (`strata-qwen.json.bak-pre-suffix-20261126`, `strata-0220-opt-v1.bak-pre-suffix-20261126`): `HTTP 200`, `589 / 373 MiB` free VRAM (0 MiB cost), `57°C / 45°C`.
  - **Measured & rejected/skipped:**
    - **`--lookup-chain 4`:** disabled v0.2.20's default `--lookup-max-t 12` (capping windows to `T=8` instead of `T=12`), slowing code edits (`P1`: `31.3` vs `35.7 tok/s`, −12.3%; `P2`: `37.2` vs `38.6 tok/s`, −3.6%). Not enabled.
    - **`STRATA_PREFILL_EQUAL=1`:** on `26,443`-token multi-chunk prompt (`>16384`), `20.09s` (`1,316.4 tok/s`, `13312 + 13131`) vs `20.17s` (`1,310.8 tok/s`, `16384 + 10059`) = `+0.4%` (noise; 2 NVMe file-tier passes dominate). Left off.
    - **PCIe `MaxReadReq=4096B` (`setpci CAP_EXP+0x08.w=511f` vs BIOS `512B` `211f`):** `0` new PCIe AER errors, `0.0%` bandwidth change on Haswell-EP X99 (`MaxPayload=128B` hardware ceiling): single-GPU H2D `12.15` vs `12.17 GB/s`, D2H `13.20` vs `13.20 GB/s`, dual-GPU concurrent H2D `23.25` vs `23.23 GB/s`. Reverted to BIOS `512B`.
- **2026-11-27 Expert cache hit-rate optimization (`strata-0220-opt-v1`, 2× RTX 2080 Ti 22 GB NVLink + Xeon E5-2696 v3 DDR3-1866):**
  - **Root causes identified in live logs + engine code:**
    - `live_gpu_slots` in `generate.cpp` counted only GPU 0 (`2,756` = `11.2% < 25%`) and ignored peer GPU 1 (`4,099`), falsely triggering `low_vram_pin_slots` to hard-pin `689` slots (`25%` of GPU 0) against eviction on top of `STRATA_ADAPT_RANK_PRIOR=4`.
    - Idle VRAM headroom (`589 MiB` free on GPU 0, `373 MiB` free on GPU 1 at 16K prefill peak) left `~121–131` permanent expert slots unused.
    - Hardcoded `--adapt-every 8 --adapt-swaps 24 --peer-adapt-swaps 16` (`decay 0.70`) adapted 4–8× slower than upstream `#4870`'s mid-coverage curve (`every 2, decay 0.92`), while `STRATA_ADAPT_OVERLAP=1` waited only `0.02 ms/win`.
    - `--expert-profile-save` was disabled (reloads discarded adapted state back to Nov 14 `learned.bin`, and `save_profile` only marked primary `host_res` as resident, omitting peer GPU 1).
    - Prefill discarded `m.cnt[0..511]` expert routing counts before decode started.
  - **Code changes (opt-in, default path unchanged when unset):**
    - `engine/include/strata/prefill/prefill.hpp`, `engine/src/prefill/prefill.cpp`, `engine/src/program/generate.cpp`: added `on_layer_routing` hook and opt-in `STRATA_ADAPT_PREFILL=1` (feeds prompt routing counts into `drive.d.usage` and triggers one overlapped `adapt()` round before window 1 on prompts `>=64` tokens); updated `save_profile` (`--expert-profile-save`) to include peer-resident experts alongside primary `host_res`.
  - **Measured (`Qwen3.8-Flash-Next` Q8_0, greedy `temp=0`, 5-prompt topic-switch + 19.5K peak-VRAM suite):**
    - **Control (`2,756 + 4,099 = 6,855` slots, `pin=689`, `adapt 8/24/16/0.70`):**
      - `P1_cold_10k` (12.6K pp): GPU 0 `51.2%` / combined `69.0%`, `41.3 tok/s` (`CPU 38.33 ms/win`, `7.53` CPU exp)
      - `P2_code_switch`: GPU 0 `44.3%` / combined `63.0%`, `42.8 tok/s`
      - `P3_code_followup`: GPU 0 `41.6%` / combined `60.5%`, `41.4 tok/s`
      - `P4_prose_switch`: GPU 0 `44.6%` / combined `63.3%`, `34.2 tok/s`
    - **Arm 1 (`--vram-reserve-mib 400 --peer-reserve-mib 950` → `2,837 + 4,149 = 6,986` slots, `STRATA_CACHE_PIN_FRAC=0`, `--adapt-every 2 --adapt-swaps 48 --peer-adapt-swaps 32 --adapt-decay 0.92`):**
      - `P1_cold_10k`: GPU 0 **`68.1%`** (+16.9 pp) / combined **`81.4%`**, **`48.1 tok/s`** (+16.5%)
      - `P2_code_switch`: GPU 0 **`71.7%`** (+27.4 pp) / combined **`83.0%`**, **`58.6 tok/s`** (+36.9%)
      - `P3_code_followup`: GPU 0 **`77.8%`** (+36.2 pp) / combined **`87.6%`**, **`63.5 tok/s`** (+53.4%)
      - `P4_prose_switch`: GPU 0 **`68.0%`** (+23.4 pp) / combined **`80.5%`**, **`42.9 tok/s`** (+25.4%)
      - `P5_peak_16k_vram` (19.5K pp): passed, `191 / 127 MiB` free VRAM (`stage 0.01 ms/win`, overlap wait `0.21 ms/win`).
    - **Arm 2 (`--vram-reserve-mib 450 --peer-reserve-mib 950` → `2,827 + 4,149 = 6,976` slots + `STRATA_ADAPT_PREFILL=1`):**
      - `P1_cold_10k`: GPU 0 **`69.5%`** (+18.3 pp vs control) / combined **`82.3%`**, **`50.0 tok/s`** (**+21.1%** vs control, `CPU 26.97 ms/win`, `4.64` CPU exp)
      - `P2_code_switch`: **`58.8 tok/s`** (+37.4%); `P4_prose_switch`: **`43.5 tok/s`** (+27.2%); `P5_peak_16k_vram`: `36.9 tok/s`, **`241 / 127 MiB` free VRAM**.
  - **Deployed live (`strata-qwen.json.bak-pre-cacheopt-20261127`, `strata-0220-opt-v1.bak-pre-cacheopt-20261127`):** Arm 2 settings + `--expert-profile / --expert-profile-save learned-live.bin` (seeded from `learned.bin`, saved every 10 min + on QUIT). Passed: CUDA `sm_75` build + live `llama-swap` check. Not run: HIP, SYCL, Metal builds.
  - **Follow-up frontier sweep (rejected vs Arm 2):**
    - **Arm 3 (`--adapt-swaps 96 --peer-adapt-swaps 64 --adapt-min-gain 1.0`, `STRATA_ADAPT_RANK_PRIOR=2.0`, `STRATA_ADAPT_MIN_U=1.5`, 3 prefill rounds):** hit rates climbed (`P1 70.6%`, `P2 76.1%`, `P4 71.4%`), but `96` swaps exceeded the 1-window PCIe 3.0 x16 overlap budget (`adapt overlap` wait `106 ms → 1,824 ms`), slowing decode (`P1 50.0 → 44.6`, `P4 43.5 → 41.5 tok/s`).
    - **Arm 4 (Arm 3 + `--pcie-frac 0.22`):** collided with adaptive swaps on PCIe 0 (`adapt overlap` wait `3,068 ms`, `P1 37.2`, `P2 52.2 tok/s`).
    - **Arm 5 (`48/44` swaps + `prior=2.0`, `min_gain=1.0`, `min_u=1.5`, 3 prefill rounds):** peaked at `67.2 tok/s` (`80.6%` GPU 0 / `89.3%` combined) on sustained same-topic `P3`, but over-evicted general experts on cold/switch prompts and raised overlap wait to `570 ms` (`P1 47.3`, `P2 57.6`, `P4 41.4`, `P5 33.0 tok/s`). Kept Arm 2 live.
- **2026-11-28 upstream v0.2.22 merge (`325255f2f`, engine `0.1.69`, 321 upstream commits from `c23477403`; backup `backup/pre-0222-20261128` at `94bbb790e`):**
  - Resolved 2 conflicts (`engine/src/program/generate.cpp` includes; `terminal/serve/server.py` `pass_limit` + `KEEP_CKPT_KEY`/`picture_allow_s`).
  - **Passed (CUDA `sm_75`, GCC 16.2.1, `source-0222` / `build/strata-0222-opt-v1` + `build-vision/bin/strata-vision` + local Python):**
    - `PYTHONPATH=terminal python -m unittest serve.test_server.ThinkingBudget serve.test_pass2_serve_fixes` — **30/30 OK**
    - `./build/nv_defaults_test`, `./build/adapt_history_test`, `./build/suffix_drafter_test` — **OK**
    - `native_arithmetic_parity` (both `STRATA_POOL_FUSE_QH=1` and `STRATA_POOL_DEP=1`), `mmvq_multi_parity` (`STRATA_TSUM=1 STRATA_Q8_LOADX=1`), `file_expert_source_test` (`--rotation-gpu`, `--resident-gpu`, `--peer-gpu`), `native_multi_parity`, `gr_parity`, `kv_window_parity` — **ALL PASS**
    - **Live `llama-swap` verification (`source-0220/` + `.bak-pre0222-20261128` backups kept):** `engine 0.1.69`, `6,976` GPU slots (`2,827 + 4,149`), `241 / 127 MiB` free VRAM (`58°C / 47°C`), `P1_cold_10k` `1,299.3 pp` / `45.3 dec` (`learned-live.bin`), `P2` `50.1 dec` (`65.3% / 77.5%`), `P3` **`62.8 dec`** (`76.3% / 85.9%`), `stage 0.01–0.02 ms/win`, `adapt overlap` `62.56 ms` across 161 windows (`0.39 ms/win`). Not run: HIP, SYCL, Metal builds.
- **2026-11-28 Multi-turn continuous agent-mode cache hit-rate fix (`STRATA_ADAPT_CONT_KEEP=1` + continuation guard on `STRATA_ADAPT_PREFILL=1`):**
  - **Root cause reproduced on 12-turn agent loop (`750` tok/turn, `~3.1K` tool output/turn, `2.8K → 37K` ctx, `temp=1.0`):** on every incremental turn (`resume > 0`), `AdaptHistory::restart()` multiplied `drive.d.usage *= 0.25` after `≥512`-token replies and `STRATA_ADAPT_PREFILL=1` multiplied by another `0.50` (`0.125×` = `−87.5%` wipe) + overwrote VRAM with raw tool-log prefill experts, keeping GPU 0 hit rate trapped at `63.4–70.7%` (`14–17 swaps/win`, `41.6–46.7 tok/s`).
  - **Fix (`engine/src/program/generate.cpp`, opt-in):** guard `STRATA_ADAPT_PREFILL=1` to run only on cold starts / major resets (`!is_continuation`, where `is_continuation = resume > 0 && (n - resume) <= resume`), and add opt-in `STRATA_ADAPT_CONT_KEEP=1` to keep `AdaptHistory` long-horizon decay (`0.98`) across incremental continuations.
  - **Measured A/B (same 12-turn agent loop on live `llama-swap`, `strata-0222-opt-v1`, backups `.bak-pre-contkeep-20261128`):**
    - `T03` (9K): `68.3% → 73.1%` GPU 0 (`83.1% → 85.7%` comb), `46.3 → 48.7 tok/s`, swaps `13.9 → 6.6/win`
    - `T05` (15K): `70.0% → 73.6%`, `44.2 → 49.0 tok/s` (+10.9%), swaps `14.3 → 7.0/win`
    - `T07` (21K): `63.4% → 71.3%` (+7.9 pp, `79.5% → 84.6%` comb), `44.2 → 46.1 tok/s`, swaps `17.3 → 6.8/win`
    - `T09` (27K): `66.2% → 70.7%` (+4.5 pp), `41.6 → 47.7 tok/s` (+14.7%), swaps `15.1 → 7.3/win`
    - `T10` (31K): `66.3% → 75.9%` (+9.6 pp, `82.2% → 88.0%` comb, `2.28` CPU exp/layer), `43.8 → 51.1 tok/s` (+16.7%), swaps `15.1 → 6.4/win`
    - Total swaps across 12 turns dropped `91,548 → 61,636` (−33%), `0` file-tier reads, KV VRAM hit `99.84%`. Passed: CUDA `sm_75` build + live 12-turn check. Not run: HIP, SYCL, Metal builds.

## 8. Passed locally already (no rig needed)

- 2026-11-11 peer residency: CUDA 13.2, MSVC 14.50, sm_86, Windows, RTX 3070 Laptop 8 GiB. Built the
  CUDA engine library and `file_expert_source_test`, and compiled the modified `generate.cpp` translation
  unit. `file_expert_source_test --resident-gpu`: all six configurations passed, eight exchange rounds
  each, with exact uploaded/evicted bytes. `file_expert_source_test --rotation-gpu`: existing rotation,
  Foresight and replacement regressions passed. These use synthetic weights, not Qwen inference.
  Dual-device execution, Linux/Turing runtime, end-to-end model output and speed remain untested.
  HIP/SYCL builds are also not run; their toolchains are unavailable here.
- `nv_defaults_test`: ok (base 3, MAX 11 entries, off switches, 026, other archs unchanged).
- `native_arithmetic_parity`: 8/8 CTest variants, 4,948,992 finite bitwise comparisons each; a production-
  dispatch probe prints the identical gu+down hash with KQ256 on/off (ggml avx2=1 fma=1 confirmed).
- `native_expert_parity.cpp` edit: compile-checked with MSVC (full run needs the CUDA build).
- GDN kh kernel + parity harness: compiled for sm_75 and sm_86 (nvcc 13.2).
- 2026-11-11: restricted the GDN `=2` architecture exception to sm_75. Full `src/prefill/kernels.cu`
  compiled again for sm_75 and sm_86 with CUDA 13.2/MSVC. Existing float-overflow warnings remain elsewhere
  in the file. `git diff --check` passed. GPU execution is pending; HIP/SYCL toolchains are unavailable here.

## Parked / follow-ups

- First extra capacity test: run `--layer-split auto`, record its boundary, then compare that explicit
  boundary with and without `--trim-stage-weights`. Explicit placement lets both cards omit other layers'
  dense weights, freeing expert-cache slots. Auto with trim can retain the first card's full dense copy.
  Re-tune the boundary only after isolating the trim effect (docs/MULTI_GPU.md, generate.cpp).
- First host-scheduling test: `--aux-cpus auto` vs off. Then compare default workers with 8 and 12 workers,
  keeping the winning auxiliary-thread placement fixed. Record actual placement and DDR3 bandwidth.
  The default already uses physical cores and reserves host/helper capacity (docs/DETAILS.md).
- Drafting test: serial layer split with DFlash2 vs MTP with explicit pipeline windows. CUDA sm_75 is
  admitted but has no measured DFlash2 class in `strata_control/drafting.py`. Explicit DFlash2 needs completed
  stage taps and disables this pipeline. Record accepted tokens per window and first-token latency.
- If multiple requests are a real workload, test batching separately and report both aggregate throughput
  and per-request latency. More GPU activity alone does not establish faster replies.
- The all-cards split engine requires every routed expert in VRAM. Q8's 119.5 GiB of experts exceeds these
  two cards' combined capacity (docs/SPLIT_ENGINE.md). The partial-residency layer/peer paths are relevant here.

- FlashQLA step 2 subgroup port — only if section 4 pays.
- Upstream PR prep: sections 1-2 are default changes without on-rig measurement; they must earn the
  default here or become opt-in first. One problem per PR; area tags; build every backend touched.
- The KQ256 Q8_0 in-engine number is unmeasured — section 5 decides whether it is worth recommending
  on DDR3 boxes.

## 2026-12-01 — AlphaLlama-inspired Turing `sm_75` Q8_0 A/B (v0.2.23 / engine `0.1.70`)

- **CUDA `sm_75` microbench (`fused_gr` Q8_0, 97 calls/win, `STRATA_TSUM=1 STRATA_GR_Q8_PFS=1`):**
  - Live baseline (`gr_up_q8_fast`): `T=1/2/3/4/6` = `33.31 / 37.28 / 41.83 / 51.32 / 67.32 us` (`3.23 / 3.62 / 4.06 / 4.98 / 6.53 ms/win`).
  - Built-in Volta split-v2 (`STRATA_GR_Q8_UP_COLS=16 STRATA_GR_Q8_UP_MODE=2`, `gr_up_q8_split_v2`): `32.30 / 35.97 / 38.86 / 46.30 / 58.19 us` (**−7.1% at T=3, −9.8% at T=4 [−0.49 ms/win], −13.6% at T=6 [−0.89 ms/win]**; `gr_parity` 0 failures). **KEPT.**
  - Clean-room 8-lane sub-warp (`UP_MODE=3`, 80 blocks): `30.44 / 36.13 / 40.81 / 50.74 / 65.22 us` (`gr_parity` 0 failures, but lost to 160-block `split_v2` at `T=2..6`). **REVERTED.**
- **CUDA `sm_75` microbench (FP16-x Split-K Q8_0 dense GEMV vs `STRATA_Q8_LOADX=1` `dp4a`):**
  - `T=4` raw kernel: `2560x2560` `19.87 vs 19.03 us`, `8192x2560` `53.75 vs 50.46 us`, `10240x2560` `65.18 vs 61.23 us`, `2560x6144` `37.39 vs 38.75 us`. Once counting `f32->f16` cast (~2–3 us) vs free `STRATA_QFUSE=1`, breaks even while altering rounding. **SKIPPED.**
- **Live 3-arm paired 6-turn cross-domain greedy A/B (`C++ -> SQL -> Rust -> ZH -> K8s -> CUDA`, 600 tok/turn, `learned-live.bin` frozen):**
  - **Arm A (control):** `53.55 tok/s` agg (`48.9 / 52.0 / 54.7 / 51.1 / 58.9 / 57.1`), `GPUw 16.07 ms`, `CPUw 20.43 ms`, `GPU0 74.7%`, `Comb 85.5%`, `8.8 sw/w`.
  - **Arm B (`+STRATA_GR_Q8_UP_COLS=16 +STRATA_GR_Q8_UP_MODE=2`):** `54.56 tok/s` agg (+1.9%), `GPUw 15.49 ms` (**−0.58 ms/win**), `8.9 sw/w`. **KEPT.**
  - **Arm C (`Arm B + STRATA_ADAPT_MULT_GAIN=1.5` across GPU 0 + peer GPU 1):** **`57.66 tok/s`** agg (**+7.7%**, `48.8 / 54.5 / 56.4 / 60.4 / 62.1 / 67.6`), `GPUw 15.81 ms`, `CPUw 19.90 ms`, **`GPU0 76.0%`** (peak **`81.4%` / `89.7%` comb** on `T4-zh`), `Comb 86.0%`, **`6.6 sw/w`** (`4.4–4.8` steady-state, **−38% swaps**). **KEPT & DEPLOYED.**

## 2026-12-02 to 2026-12-03 — Multi-Round Soak Tests (`strata_soak.py`, live `llama-swap`)

- **2026-12-02 (16 rounds, `v0.2.23` / `cd39936fd`, `--ctx 32000 --rounds 16 --max-tokens 512 --recover`):**
  - **Passed (`SOAK_RC=0`, `8,192` cumulative tokens @ `34–35K` ctx):** zero collapse. Pure decode (`engine.log`): **`49.1 → 72.4 tok/s`** (median **`59.4 tok/s`**, R16 fastest at `72.4 tok/s`); wall-clock R2–16 `48.0–59.7 tok/s` (median `52.7`).
- **2026-12-03 (40 rounds, `v0.2.24` / engine `0.1.72`, `--ctx 32000 --rounds 40 --max-tokens 512 --recover`):**
  - **Passed (zero collapse across all 40 rounds, `19,098` cumulative tokens, context `34,176 → 36,616`):**
    - Authoritative engine decode: min **`46.0`** (R1) / median **`56.3`** / mean **`55.7`** / max **`67.6 tok/s`** (R13).
    - Quartile means flat (no drift): R1–10 **`55.5`**, R11–20 **`57.2`**, R21–30 **`55.1`**, R31–40 **`54.9 tok/s`**.
    - Combined GPU 0+1 VRAM expert hit: **`80.4–87.4%`** (median **`83.4%`**), steady swaps **`3.5–6.5/win`** (R1 warmup `17.4`), `GPU-reach wait` flat `15.33–16.94 ms/win`, KV VRAM hit **`98.53–99.83%`**, **`0` file-tier reads**, end GPU temps `56°C / 51°C`.

## 2026-12-05 — Upstream `v0.2.27` Merge & Medium-Prompt Prefill Optimization (`fc6976a1a`, engine `0.1.74.2`)

- **Upstream merge (`4673770dd`, 1,199 commits from `v0.2.24` through `v0.2.27` `f73230dbd`; rollback branch `backup/pre-upstream-20261205` at `fd6a4df5c`):**
  - Resolved 2 conflicts (`.gitignore`, `engine/src/prefill/prefill.cpp` combining `STRATA_PF_PEER_ROUTED` + `STRATA_PF_PEER_OWN` + `fz_staged` with upstream `#ifdef STRATA_WITH_LOOP` `sidx` indexing); audited 17 auto-merged overlapping files with zero fork clobbers.
  - Built `source-0227/build/strata-0227-opt-v1`, `build-vision/bin/strata-vision`, and 12 unit/parity tests cleanly on CUDA `sm_75` (GCC 16.2.1 / CUDA 13.4.92).
- **Medium-prompt (`65–3,071` token) prefill root cause:**
  - `1–64` new tokens use `read_windows()` (`--short-read 64`, GPU 0 + GPU 1 + CPU pool, fast).
  - `>= 3,072` tokens use `stream_all` (GPU 0 + GPU 1 streaming `STRATA_PF_PEER_STREAM`, fast).
  - **`65–3,071` tokens fell into a dead zone:** `arm_cpu_share` raised `stream_all_min()` to `3,072` assuming CPU offload runs up to 3,072, but `STRATA_PF_PEER_CPU` was off (leaving the 18-core Xeon idle when `--peer-device 1` is active) and `ps_on` (`STRATA_PF_PEER_STREAM`) was gated on `stream_all` (leaving GPU 1's PCIe x16 link idle), stranding medium turns on GPU 0's single `12.1 GB/s` PCIe link (`wait_copy` = `76–85%` of wall time: `2.4–7.8 s`).
- **Worked & deployed (`fc6976a1a`, `engine/src/prefill/prefill.cpp` + `profiles/strata-qwen.json`, binary `strata-0227-opt-v2`, backup `strata-qwen.json.bak-prepfopt-20261205`):**
  - Added opt-in **`STRATA_PF_PEER_STAGED_STREAM`** (unset/0 = off, byte-identical default): extends GPU 1's existing peer staging ring to `!stream_all` chunks after router readback and CPU-share selection, running GPU 0 PCIe, GPU 1 PCIe, and host CPU RAM concurrently per layer.
  - **Winning stack (`F_final`):** `STRATA_PF_PEER_STAGED_STREAM=0.50`, `STRATA_PF_PEER_CPU=1`, `STRATA_PREFILL_CPU_SHARE_NT=32`, `STRATA_PF_PEER_STREAM=0.38`, default `--short-read 64`, default `stream_all_min=3072`.
  - **Full length sweep (`A_baseline` vs `F_final`, `v0.2.27`):**
    - `fresh_64`: `579 → 579 ms` (`0.0%`), `fresh_96`: `2,377 → 861 ms` (**2.76×**), `fresh_128`: `2,688 → 892 ms` (**3.01×**), `fresh_192`: `3,031 → 975 ms` (**3.11×**), `fresh_256`: `3,572 → 1,141 ms` (**3.13×**), `fresh_512`: `4,807 → 1,513 ms` (**3.18×**), `fresh_1024`: `6,106 → 2,079 ms` (**2.94×**), `fresh_1536`: `6,732 → 2,524 ms` (**2.67×**), `fresh_2560`: `7,754 → 3,366 ms` (**2.30×**), `warm_t1` (4K): `5,136 → 4,971 ms` (−3.2%), `warm_t2` (4K + 126t): `3,602 → 1,196 ms` (**3.01×**, decode `47.7 → 55.1 tok/s`), `fresh_8192`: `7,248 → 7,259 ms` (+0.2%).
  - **Same-day non-repetitive source code A/B (`V1_base` vs `V2_full` + 128t warm decode):**
    - `192t` `2,616 → 986 ms` (**2.65×**), `512t` `4,170 → 1,550 ms` (**2.69×**), `1024t` `5,760 → 2,303 ms` (**2.50×**), `1536t` `6,847 → 2,773 ms` (**2.47×**), `2560t` `7,532 → 3,694 ms` (**2.04×**), `warm_4k` `5,817 → 5,632 ms` (`1.03×`), `warm_+192` TTFT `3,603 → 1,190 ms` (**3.03×**), `decode_128t` (`--spec 4`) **`25.5 → 26.5 tok/s`** (+3.9%, zero decode regression), `0` file-tier blobs.
  - **Live `llama-swap` smoke test (`strata-0227-opt-v2`):** fresh `210t` TTFT `1,261 ms` (`47.1 tok/s`), warm `+~150t` `646 ms` (`50.8 tok/s`), fresh `438t` (non-thinking coherent reply check) `1,532 ms` (`48.6 tok/s`), fresh `2,364t` `3,845 ms` (`622.3 pp` / `49.5 dec`), warm `2,406t` (`2,359` reused + `47` read) `492 ms` (`60.5 tok/s`), `0` file-tier blobs, `0` major faults, KV VRAM hit `99.55–99.76%`.
- **Proven NOT working / rejected in the same sweep (do NOT re-test):**
  - **Raising `--short-read` above `64` (`--short-read 96` in Arm D, `--short-read 128` in Arms B/C):** decode-window prefill is slower than `STRATA_PF_PEER_STAGED_STREAM` + `STRATA_PF_PEER_CPU` batched prefill at `96–128` tokens (`fresh_96`: `944–975 ms` windows vs **`861 ms`** batched; `fresh_128`: `1,272–1,283 ms` windows vs **`892 ms`** batched; `warm_t2` +126t: `1,927 ms` windows vs **`1,196 ms`** batched). **REJECTED — keep default `--short-read 64`.**
  - **Lowering `STRATA_PF_STREAM_ALL_MIN` below `3,072` (`1024` in Arm B, `768` in Arm C, `1536` in Arm E):** disables CPU prefill offload (`!stream_all`) and forces `stream_all` over GPU 0 + GPU 1 PCIe only, regressing `1,024–2,560` tokens heavily (`fresh_1024`: `3,182 ms` @ `s1024` vs **`2,079 ms`** @ `s3072`; `fresh_1536`: `4,324 ms` vs **`2,524 ms`**; `fresh_2560`: `4,559–4,751 ms` @ `s1536`/`s1024` vs **`3,366 ms`** @ `s3072`). **REJECTED — keep default `3,072`.**
  - **`STRATA_PF_PEER_STREAM=0.45` (Arm C):** over-allocated GPU 1 on long chunks, slowing `fresh_8192` (`7,248 → 7,767 ms`, −7.2%) and `warm_t1` (`5,136 → 5,266 ms`, −2.5%). **`0.38` won** (`fresh_8192` `7,259 ms` flat, `warm_t1` `4,971 ms` −3.2%). **REJECTED `0.45`.**
  - **`STRATA_PF_PEER_STAGED_STREAM=0.45` (Arm D) vs `0.50` (Arm F):** `0.50` edged out `0.45` across `128–2,560t` (`1024t`: `2,079` vs `2,137 ms`; `1536t`: `2,524` vs `2,547 ms`; `2560t`: `3,366` vs `3,376 ms`) with the same 16-slot ring. **Use `0.50`.**
  - **Config-only `STRATA_PF_PEER_CPU=1` without `STRATA_PF_PEER_STAGED_STREAM` (Arm B):** improved `192–512t` (`3,031 → 1,218 ms`, `4,807 → 1,725 ms`), but still left GPU 1 PCIe idle at `1,024–2,560t` (`3,182 / 4,324 / 4,751 ms` vs **`2,079 / 2,524 / 3,366 ms`** with `STRATA_PF_PEER_STAGED_STREAM=0.50`).
- **Parity & diagnostic notes (save future bisect time):**
  - Default path (`STRATA_PF_PEER_STAGED_STREAM` unset): `0.000000` max logprob delta across `192, 512, 1024, 1536, 2560` vs unmodified `strata-0227-opt-v1`.
  - Pure `STRATA_PF_PEER_STAGED_STREAM=0.50` (without `STRATA_PF_PEER_CPU`): `0/48` layers differ across `mix`/`ids`/`shared`/`Dm`/`bo`, and `0` bytes differ out of `1,638,720` bytes in `STRATA_PREFILL_DUMP_R` vs unmodified `opt-v1` on both repetitive and non-repetitive `2,560`-token prompts.
  - **Synthetic repetitive prompt caveat at `L > 2,048`:** repeating the same paragraph 20× crosses `kTopkMaxCells = 2048` at `L=2560` and triggers **pre-existing** upstream `opt-v1` 1-token `verify` logprob jitter (`-0.285364` vs `-0.741569`) across repeated runs even when prefill `m.R` (`1,638,720` bytes) is 100% bit-identical. Use non-repetitive prompts or `STRATA_PREFILL_DUMP_R` when checking prefill exactness past `2,048` tokens.
  - **Passed:** CUDA `sm_75` build + `sm75_series_test`, `nv_defaults_test`, `native_arithmetic_parity` (4,948,992 bitwise checks), `mmvq_multi_parity`, `native_multi_parity`, `kv_window_parity`, `gr_parity`, `file_expert_source_test --rotation-gpu --resident-gpu --peer-gpu`; local `host-typecheck` + `host-build`. **Not run:** HIP, SYCL, Metal builds.

## 2026-12-05 — Sampling-Path & Suffix / Cache / Prefill 5-Arm A/B (`v0.2.27` / engine `0.1.74.2`)

Tested 4 code patches + 1 existing upstream flag (`STRATA_PEER_HEAD_SPLIT=1`) on the dual RTX 2080 Ti 22 GB rig at the live sampling settings (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`, `seed=42`) plus deterministic greedy isolation (`temperature=0`). Kept only proven wins; reverted all others.

- **Worked & deployed (`STRATA_SUFFIX_DELTA=1` in `engine/src/program/generate.cpp`, binary `strata-0227-opt-v3`, backup `strata-qwen.json.bak-preoptv3-20261205`):**
  - Root cause: under `STRATA_SUFFIX_CACHE=1`, `RollingSuffixSource::commit_turn()` re-committed the full `sfx.history()` on every resumed continuation, churning a 262K ring on long chats (~8–16 turns at 16K–30K context) and evicting earlier code/boilerplate.
  - Opt-in `STRATA_SUFFIX_DELTA=1` (unset = byte-identical upstream path) commits only `h.data() + max(0, min(resume, h.size()) - 3)` (3-token trigram overlap) when `resume > 0 && rolling_sfx->size() > 0`.
  - **Deterministic ring-pressure A/B (`D0` generate 320t C++ `LruCache` → `18×16K` resumed turns = `288K > 262K` ring → `D19` fresh prompt asking for `LruCache` again):**
    - `baseline` (`STRATA_SUFFIX_DELTA=0`): `1` suffix window (`11/11` accepted), `88w`, `avg T 3.99`, **`63.7 tok/s`** (`5,025 ms`).
    - **`STRATA_SUFFIX_DELTA=1`**: **`26` suffix windows (`269/278` = 96.8% accepted)**, `34w`, `avg T 9.79`, **`98.4 tok/s` (`3,253 ms`, +54.5% faster)**.
  - **Sampled ring-pressure A/B (`temp=1.0, top_p=0.95, top_k=20, seed=42`):** `54` suffix windows (`144/149` = 96.6% accepted) vs `0/0` baseline (`DELTA=0`).
- **Proven NOT working / rejected in the same sweep (REVERTED — do NOT re-test):**
  - **`STRATA_PEER_HEAD_SPLIT=1` (existing upstream flag, 0 code):** **OOMs at boot** on dual-2080 Ti 22 GB with `--prefill auto:16384 --vram-reserve-mib 450 --peer-reserve-mib 950` (`prefill peer: the peer's buffers do not fit` + `mtp: the coupled draft sampler's buffers do not fit`). **REJECTED.**
  - **`STRATA_PF_PEER_STAGED_BAL=1` (LPT row+copy load-balanced staged prefill split):** Passed bit-exact `STRATA_PREFILL_DUMP_R` parity (`0` B diff out of `1,638,720` B at `L=2,560`), **but regressed prefill speed across all lengths**: `192t` `195.2` vs `197.1`, `512t` `309.0` vs `313.0`, `2560t` **`650.3` vs `691.7 tok/s` (−6.0%)**, `4096t` **`658.3` vs `768.0 tok/s` (−14.2%)**, `warm_+192t` `176.1` vs `178.6 tok/s` (−1.4%). Staged prefill is PCIe 3.0 x16 DMA-bound (`12.2 GB/s`), so reducing GPU 1's streamed blobs to compensate for GPU 1's `+27` resident experts/layer overloaded GPU 0 DMA (`7,414` vs `7,113` blobs at `2,560t`). Round-robin `STRATA_PF_PEER_STAGED_STREAM=0.50` wins cleanly. **REVERTED.**
  - **`STRATA_SUFFIX_SKIP_MTP=1` (skip MTP steps `1..3` when suffix lookup wins via one-shot `skip_if_first_eq` in `MtpDrafter::draft`):** Passed 384/384 greedy token parity on `C_greedy` and cut `draft` time from `3.76 → 2.19 ms/win` (`−1.57 ms/win`, −41.8%), **but** zeroing `dprob[1..3]` caused `choose_window` to shrink `T` and collapse suffix window width (`avg T 4.86` vs `9.79`, `70w` vs `34w`, `stage 9.73` vs `0.04 ms`), regressing `D19` from **`98.4 → 61.7 tok/s` (−37.3%)**. Because `draft` is only `3.9%` of a `T=12` suffix window (`3.76 / 95.68 ms`), theoretical ceiling is ~1.5%. **REVERTED.**
  - **`STRATA_ADAPT_UNIQUE_WIN` (`1` and `0.25`, distinct-expert-per-window cache usage weighting):** At `temp=1.0, top_p=0.95, top_k=20`, 6-turn cross-domain Phase B (`cpp, sql, rust, zh, k8s, cuda`, 320t/turn):
    - `=1`: `51.83` vs `51.37 tok/s` (+0.9%), combined hit `83.6%` vs `84.3%` (flat/slight drop).
    - `=0.25` (interleaved across 3 runs vs 3 baseline runs): mean `51.79` (`53.71 / 50.05 / 51.61`) vs `50.72 tok/s` (`51.37 / 50.52 / 50.26`, +2.1%, within sampled run-to-run overlap), swaps/win `17.2` vs `18.9` (−9%), **combined GPU 0+1 cache hit rate flat (`83.6%` vs `83.6%`)**. Not strong enough to justify extra cache-path complexity. **REVERTED.**
  - **Deferred / skipped by static audit (not built):** redundant greedy argmax removal in `verify.cpp` (~0.3–0.6 ms/win ceiling, risks GPU 0's `241 MiB` free VRAM with a 2nd graph), multi-phase expert profiles (bounded by 1-window PCIe swap cap `48+32`), 2-chunk fused prefill (OOMs 22 GB VRAM at `16K` chunk).
- **Passed:** CUDA `sm_75` build + `suffix_drafter_test`, `nv_defaults_test`, `native_arithmetic_parity`, `mmvq_multi_parity`, `native_multi_parity`, `kv_window_parity`, `gr_parity`, `file_expert_source_test`. **Not run:** HIP, SYCL, Metal builds.

## 2026-12-05 — Embedded Layer-Streamed GPU Vision (`STRATA_VISION_GPU_STREAM=1`, `strata-0227-opt-v4`)

- **Measured CPU vision baseline (`strata-vision` 18T AVX2, `mmproj-BF16.gguf` 866 MB, 27 layers `D=1152, F=4304, HD=72`, `1920×1080` → `4,032` patches / `1,008` tokens):**
  - Cold load: `1.0 s`. Encode: `6,410–6,854 ms` (`36T` HT flat at `6,724 ms`).
  - Stage breakdown (`STRATA_VIT_PROF=1`): **Attention `2,648.6 ms` (41.3%)**, FFN `up+down` `2,287.6 ms` (35.7%), `ln+qkv` `897.6 ms` (14.0%), `o-proj` `296.0 ms` (4.6%), `rope+KT` `141.2 ms` (2.2%), `post+merger` `74.8 ms` (1.2%), `read+decode+prepare` `44.9 ms` (0.7%), `patch+pos` `15.2 ms` (0.2%).
- **Why CPU BF16 panel reuse & prep optimizations were skipped (audited & rejected before coding):**
  - `vit_cpu.cpp:106-110` (`NR=16, PW=32, target=72`) already runs `mslabs=1` on `qkv` (`npan=108`) and `up` (`npan=135`), and `conv16` on `o`/`down` (`mslabs=2`) is `< 15 ms` (`< 0.3%` ceiling); pre-expanding FP32 doubles DDR3 bandwidth. `read+decode+prepare` is `44.9 ms` (`0.7%`).
  - A separate `strata-vision --gpu` process pays ~`250–350 MiB` CUDA/cuBLAS context overhead and cannot fit in GPU 1's `127 MiB` or GPU 0's `241 MiB` free VRAM.
- **Implemented & deployed (`STRATA_VISION_GPU_STREAM=1` in `engine/include/strata/vision/vit_gpu_stream.hpp`, `engine/src/vision/vit_gpu_stream.cu`, `Prefill::vision_scratch`, `generate.cpp` `VENC` command, `terminal/serve/server.py`, binary `strata-0227-opt-v4`, backup `strata-qwen.json.bak-preoptv4-20261205`):**
  - Embeds `VitGpuStream` directly inside `strata` (NVIDIA CUDA builds only, 100% opt-in, default path byte-identical when unset), reusing `PeerPrefill`'s already-allocated idle GPU 1 `Dm_b[0..1]` scratch (`160 + 160 MiB` at `16K` chunk) with `8 MiB` cuBLAS workspace inside `buf1`, precomputed 2D RoPE cos/sin table, and `847.1 MiB` `K_HF` F16 weights pinned in host RAM (`cudaHostRegisterPortable`) double-buffered over PCIe 3.0 x16 (`s_cp`) overlapped with GPU 1 compute (`s_comp`).
  - **Measured speed & cosine parity vs CPU `strata-vision` (`18T`, `0` permanent expert slots lost, GPU 1 VRAM delta `+18 MiB` for cuBLAS handle only: `127 → 109 MiB` free):**
    - `512×512` (`256t` / `1,024` patches): `1,197 → 87.8 ms` (**13.6×**), cosine `min 0.999890 / mean 0.999998` (`0/256 < 0.99`).
    - `1920×1080` (`1,008t` / `4,032` patches, warm): `6,499 → 352.9 ms` (**18.4×**; `prep 77.7, ln+qkv 23.1, attn 163.8, o 12.5, ffn 51.9, merger 7.7, d2h 4.8 ms`; 1st cold image `1,763.7 ms` incl. `1.31 s` lazy `mmproj` load), cosine `min 0.999879 / mean 0.999999` (`0/1008 < 0.99`).
    - `1080×1920` (`1,008t` / `4,032` patches, warm): `6,972 → 350.3 ms` (**19.9×**), cosine `min 0.999662 / mean 0.999998` (`0/1008 < 0.99`).
  - **Live `llama-swap` HTTP multimodal + `19K` post-`VENC` stress test (`strata-0227-opt-v4`, `0` external `strata-vision` processes spawned):**
    - `IMG1` (cold boot + lazy load + `1080p` + `128t` gen): `137.77 s`, coherent color recognition.
    - `IMG2` (fresh `1080p` warm `VENC` + `1,075t` prefill + `128t` gen): **`5.38 s`** total wall clock.
    - `IMG2_FOLLOWUP` (cached `.sve` + `1,070/1,103` KV reused): **`1.74 s`** (`340 ms` prefill, **`54.9 tok/s`** decode, reply `'Magenta'`).
    - `LONG15K_POST_VENC` (`19,329` prompt tokens, full `16,384` chunk + `2,945` chunk after `VENC`): `18,126 ms` prefill (`1,066.4 tok/s`), `44.1 tok/s` decode, **`0` file-tier blobs**, **`0` major faults**, GPU 0 `227 MiB` free (`60°C`), GPU 1 `109 MiB` free (`51°C`).
  - **Future Phase 2 note:** Warm `1080p` GPU encode spends `163.8 ms` (`46.5%` of `352.6 ms`, `60%` of GPU time) in 3-pass cuBLAS attention (`QK + softmax + PV`); a fused `sm_75` WMMA `HD=72` attention kernel would shave another `~80–100 ms` (`~350 → ~250 ms`).
  - **Passed:** CUDA `sm_75` build (`strata_vit_stream` + `strata-0227-opt-v4`), `python -m py_compile terminal/serve/server.py`, 3-image cosine parity (`0/2,272 < 0.99`), `GENI` + `4K` + live `19K` post-`VENC` stress test, `git diff --check`. **Not run:** HIP, SYCL, Metal builds (`strata_vit_stream` is CUDA-only).


## 2026-12-08 — Zero-SSD-Wear Prompt Persistence, Stability Guardrails & Upstream `v0.2.29` Merge

### 1. Instant Resume Across `llama-swap` Model Swaps (`STRATA_SPILL_ON_SHUTDOWN=1`, `9d77ab797`)
- **Problem:** Unloading a model in `llama-swap` discarded the live KV cache, forcing a full cold re-prefill on the next turn. Writing snapshots to `/mnt/nvme` (Kingston SNVS500G QLC at 72% full) measured only **`16.4 MB/s`** sustained `O_DIRECT` write speed — too slow for clean unload timeouts and unnecessary SSD wear.
- **Solution:** Added opt-in `STRATA_SPILL_ON_SHUTDOWN=1` in `generate.cpp` (parks the active conversation once on `QUIT` if `>= 4096` tokens) and pointed `--conversation-spill-dir` to `/dev/shm/strata-spill` (`4 GiB` cap on the 63 GiB `tmpfs` RAM disk, `--conversation-spill-persist`).
- **Result (22,295-token `Qwen3.8-Flash` chat across full unload + reload):**
  - Cold Turn 1: `17,840 ms` prefill (`1,249.1 tok/s`), `0 MiB` spilled while chatting.
  - Short 26-token side prompt skipped parking (`< 4096` min tokens).
  - Unload flushed `662.8 MiB` to `/dev/shm` in **`399.7 ms`** (**0 bytes** written to SSD).
  - Reload + Turn 2: restored `22,295` tokens in **`441 ms`** (`389 ms` read + `52 ms` live restore); prompt step finished in **`964 ms`** (**18.5× faster** than cold prefill) with exact recall.

### 2. Quality-Preserving Stability & Dispatch Tweaks (`9d77ab797`)
- **Kept:**
  - `STRATA_PREFILL_CPU_SHARE=0`: avoids CPU/GPU float accumulation drift (`mean KL ~0.011`) on 1K–3K prompts.
  - `--vram-reserve-mib 600` (up from `450`): keeps `~396–506 MiB` GPU 0 headroom after CUDA graph capture to prevent NVIDIA driver paging cliffs at 128K–256K context.
  - `STRATA_Q8_NT8=1` (`kq_dots_avx2.cpp`) and `STRATA_PLE_RAM_THP=1` (`ngram.cpp`, used on `Qwen4-Mini` where PLE locks `20.27 GiB` into 2 MiB hugepages in `12.6 s`).
  - `STRATA_PCIE_BY_ROWS=1` (`expert_source.cpp`): picks the highest-row-count misses when PCIe offload is enabled (`+8.6%` avg in 3-prompt A/B, `40.5 → 44.0 tok/s`, lowering CPU `entries/expert` across code, prose, and structured text).
- **Rejected:** `--prefill auto:32768 --peer-prefill-rows 163840` — 28.9K chunk buffers overflowed GPU 1's 950 MiB reserve and disabled peer prefill (`-26.3%` at 47.5K, `-13.8%` at 95K). Kept `--prefill auto:16384`.

### 3. Upstream `v0.2.29` Merge (`0bbb8c1a4`, engine `0.1.77`)
- Merged upstream `v0.2.29` (`3f72fa282`), resolved 7 conflicted files with zero duplicate fork env vars, and rebuilt both `build/strata` (`flash_next`) and `build-q4lite/strata` (`q4_lite`) on `sm_75`.
- **Checks passed:** `suffix_drafter_test`, `nv_defaults_test`, `window_rule_test`, Python `test_qwen4_*` + `test_cache_drop` (`85 passed, 1 skipped`); live cold smoke: `Qwen4-Mini` **`136.3 tok/s`** (`stage 0.03 ms`), `Qwen3.8-Flash` **`45.5 tok/s`** (`stage 0.09 ms`).

## 2026-12-10 — Turing `sm_75` FP16 Tensor-Core Prefill (`b11a0d5df`)

- **Bottlenecks found with `STRATA_PREFILL_TIMING=1`:** On Turing (`sm_75`), BF16 projections (`hc read`) fell back to slow SIMT `magma_sgemmEx` (22% of prefill), QSA block scoring ran FP32 SIMT (15–20%+ at 120K–200K), and GDN recurrence ran FP32 SIMT.
- **Implemented (opt-in, default path unchanged):**
  - `engine/src/kernels/cuda/qsa_select.cu`: lowered `mma_f16_k16` to `2× m16n8k8` + `__floats2half2_rn` on `sm_75`, enabling **`STRATA_SELECT_F16=3`** (Ozaki 3×FP16, 22-bit mantissa) and `=1`.
  - `engine/src/prefill/gdn_tc.cuh` + `kernels.cu`: added single-buffered `sm_75` Ozaki 3×FP16 Tensor-Core GDN scan (`62.5–63.5 KB` SMEM ≤ 64 KB Turing cap), enabling **`STRATA_GDN_TC=1`**.
- **Measured results (2× RTX 2080 Ti, all 50%-depth needles PASS):**
  - **`Qwen4-Mini` (Q8_0, 1M ctx, `--kv int8`):**
    - Matched 35.7K: `4,167.6 → 5,329.3 tok/s` (**+27.9%**; `hc` `173 → 27 ms` [6.4×], `gdn_rec` `39 → 21 ms` [1.86×], `qsa_sel` `134 → 86 ms` at 212K [~1.8×]).
    - Peak 67.6K: **`5,609.6 tok/s`** (**+34.7%**, exceeding 4-bit vLLM on 2× 2080 Ti at `5,354 tok/s`).
    - Long 220K: **`5,355.6 tok/s`** (**+34.4%** vs `3,985.8` baseline at 244K).
  - **`Qwen3.8-Flash` (Q8_0, dual-GPU peer):**
    - Matched 35.7K (`BF16_TC=1 + SELECT_F16=3`): `1,313.2 → 1,644.8 tok/s` (**+25.3%**), decode `46.1 → 61.8 tok/s`.
    - 4× 16K chunks (65K): `1,332.1 → 1,865.4 tok/s` (**+40.0%**); 76K cold prompt reached **`1,930 tok/s`**.
    - `STRATA_GDN_TC=1` was neutral (`1,642.9 tok/s`) on `Qwen3.8-Flash` because GDN overlaps with PCIe peer streaming, so it is enabled on `Qwen4-Mini` only.

## 2026-12-10 — Decode Stability, Linux `io_uring` PLE I/O & CPU Pool Fusion (`c210cb099`)

- **Implemented (opt-in, bit-exact, default path unchanged):**
  - `STRATA_IO_URING=1` (`direct_file.cpp`): raw-syscall Linux `io_uring` backend (zero extra link deps, removes 16 `pread` threads). On the real 51 GB Q8_0 PLE shard (`--direct-only --rows 8000`): **`1,163.5 → 520.0 µs/token` (2.24× faster)**, submit time **`22.41 → 0.71 ms` (31.7× lower)**, `aux_cpus` threads **`23 → 7`**.
  - `STRATA_PLE_CACHE_OPT=1` (`ple_reader.cpp`): 3-bit Clock/frequency `RowCache` + prefill-pollution guard (bulk prompts fill cold ways only and never evict warm decode rows).
  - `STRATA_PLE_PREFETCH_OPT=1` (`ngram.cpp`, `generate.cpp`): 32-slot prefetch window, partial-match reuse, and suffix-cache PLE prefetching.
  - `STRATA_POOL_DEP_FUSE=1` (`pool.hpp`, `pool.cpp`): fuses blockwise L1-hot quantization into `dep_task`, halving 17-thread barriers (`96 → 48/window`) for **−3% to −5%** CPU ms/expert.
  - Extended `STRATA_Q8_CPU_PAIR=1` (`kq_avx2.cpp`) to `nt <= 8`, and cleared `copy_used_` in `verify.cpp` `fetch_dma` once `cudaStreamQuery` completes.
- **Config winners verified & deployed (`strata-qwen.json`):** `--ple-row-cache 8388608` (`1.36 GiB` RAM), `--pcie-frac 0` (eliminates `1.53 ms` `waitB` and DDR3/PCIe contention), plus `STRATA_SIDE_MIXER=2`, `STRATA_GU_SWIGLU=1`, `STRATA_HC_UPMIX=1`, `STRATA_L2_PF=1`, `STRATA_L2_PF_MIB=4`, `STRATA_SH_STREAM=1`, `STRATA_P2P_DECODE_SCATTER=1` (NVLink `NV2`), `STRATA_FUSE_WAIT=2`.
- **Measured A/B & stress results:**
  - Parity: `ple_reader_test --selftest` (default + `IO_URING=1 PLE_CACHE_OPT=1`) **OK**; `native_expert_parity --synthetic q8_0/q8_0` (`DEP_FUSE + PAIR + NT8`) **0 / 36 differ, 0 failures**.
  - Frozen-profile A/B: `GPU-reach wait` `14.60–16.81 → 14.23–15.80 ms/win`, CPU `5.83–6.01 → 5.49–5.74 ms/exp` (−4.5% to −5.8%), NVLink `peer wait` `0.62–0.88 → 0.39–0.60 ms/win` (−35% to −50%), `code` `53.2 → 56.1–56.7 tok/s`, `prose` `58.8 → 62.5 tok/s`, `16K` `53.6 → 61.4 tok/s`.
  - 76K cold-cliff stress test: **`50.9 / 52.5 tok/s`** PASS with `stage = 0.08 / 0.02 ms/win` (prior cliffs were `8.33–144.00 ms/win`).
- **Rejected in the same sweep (left OFF — do NOT re-test):**
  - `STRATA_MTP_PIPE_MINP=1` (`draft +0.6–0.9 ms` on early `min_p` stop).
  - `STRATA_ADAPT_PREFILL_ROUNDS=4` (−3–6% hit rate from evicting decode experts for prompt boilerplate).
  - `--adapt-swaps 96/64` (`+1.2–2.5 ms/win` `adapt_gate_wait`).
  - `STRATA_VERIFY_DEVICE_HITS=1` (disables `ADAPT_OVERLAP`, `+7.6 ms/win`).
  - `STRATA_Q80_ROWS1=1`, `STRATA_NO_MMVQ_ROWS2=1`, `STRATA_ATTN_DAILY=1`, `STRATA_GR_NORM_FAST=1`, `STRATA_GDN_SPLIT=1` (`+0.4–1.1 ms` slower on `sm_75`).
  - `STRATA_Q8_ROW2=1` and `STRATA_PCIE_BALANCE=1` (neutral; DDR3-1866 already saturated).

## 2026-12-10 — 145-Request Coding Session Audit & Shift-Aware Adaptive Cache (`STRATA_ADAPT_SHIFT=1`, `f3e72f5fc`)

- **Real-world failure found in a 145-request (`42K → 203K` context) coding session:**
  - PLE `stage` (`0.02 ms/win`) and KV streaming (`14.7–15.5 ms/win` GPU-reach wait, `95.2–99.4%` VRAM hits up to 203K) were completely flat — zero context cliff.
  - However, **22 of 23 (95.7%)** live `< 22 tok/s` slowdowns (`14–21 tok/s` for 4–11 s, hit rate plunging to `31.5–39.2%`) occurred right after long, suffix-drafted `edit/write` turns (`avgT = 5.9–8.3`), and the same dip happened in reverse mid-request on `thinking → edit`.
  - **Root cause (two bugs in the adaptive policy):**
    1. `d.usage` added `+1.0` per token across wide `T=6–12` suffix windows while decay ran per 2 windows, inflating `edit` scores `3–4×` above `<think>`.
    2. With `STRATA_ADAPT_CONT_KEEP=1` latching decay at `0.98` and `STRATA_ADAPT_MULT_GAIN=1.5`, stale code victims blocked new reasoning experts — leaving **57–72%** of the 48-swap primary budget idle even at `31.5%` hit rate.
  - *(Hardware note: the session also hit Xeon E5-2696 v3 package thermal throttling during back-to-back runs — `4.86–5.20 ms/exp` cool vs `6.50–7.50 ms/exp` heat-soaked — which compounded the miss storms.)*
- **Fix implemented & deployed (`STRATA_ADAPT_SHIFT=1` in `adapt_shift.hpp`, `generate.cpp`, `peer_experts.{hpp,cpp}`):**
  - Token-normalized continuous-time EMA (`d^k`, weight `min(1, (1 - d^k) / (k(1 - d)))`) makes scores invariant to window width `T`.
  - Tracks 2-round smoothed combined GPU0+GPU1 hit rate against a symmetric rolling baseline (`kBaseAlpha = 0.04`). Steady state (`drop <= 5 pp`) keeps full `0.98` decay and `1.5×` hysteresis; on a real phase shift (`5–16+ pp` drop), untouched experts decay down to `0.72/round` while active/shared experts retain full history and `mult_gain` relaxes toward `1.0` on both GPUs. A `6`-round streak cap prevents continuous thrashing on naturally lower-locality wide-`T` code edits.
- **v1 lesson (fixed before deployment):** v1 used an asymmetric EMA (`alpha_up=0.08 / alpha_down=0.015`) that ratcheted `h_base` to `92–94%`, over-triggering recovery (`34/34` rounds) on wide-`T` code edits (`66.7 → 56.1 tok/s`). Switching to symmetric `kBaseAlpha = 0.04`, 2-round `h_short` smoothing, `kStaleFloor = 0.72`, and `kMaxShiftStreak = 6` completely fixed it.
- **Verified v2 paired 6-turn live A/B (`edit ↔ thinking` + steady-state continuation, greedy `temp=0`, frozen profile):**
  - `T2` wide-`T` C++ edit: `58.4 → 61.3 tok/s` (**+2.9 tok/s**, hit `49.1% → 58.2%` [**+9.1 pp**], CPU experts `22.1 → 13.1`, only `6/45` recovery rounds).
  - `T3` `edit → thinking` switch #1: `43.9 → 45.1 tok/s`, hit `54.5% → 64.3%` (**+9.8 pp**), CPU experts `6.2 → 4.1`.
  - `T4` steady `thinking → thinking`: hit `71.6% → 76.2%` (**+4.6 pp**), CPU experts `3.6 → 2.9` (`55.6` vs `55.0 tok/s` with Arm B +4°C warmer).
  - `T6` `edit → thinking` switch #2: **`39.7 → 47.8 tok/s` (+20.4%)**, live min `25.9 → 29.7 tok/s`, hit `50.2% → 60.6%` (**+10.4 pp**).
  - **Aggregate:** `51.34 → 53.01 tok/s` (**+3.25%**) despite Arm B starting 1–4°C warmer on every turn.
- **Passed:** `adapt_shift_test` + `adapt_history_test` (`-Wall -Wextra -Werror`), CUDA `sm_75` builds (`build/strata`, `build-q4lite/strata`), paired live A/B. **Not run:** HIP, SYCL, Metal builds.

## 2026-12-17 — Upstream `v0.2.33` (`0.1.83`) + `NEW-IDEA.md` Lossless Audit (`#2`, `#3`, `#5`) on `turing-unlock`

- **Hardware / baseline state:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink NV2) with `turing-unlock` active (`83 / 77 TFLOPS` FP16 GEMM) + E5-2696 v3 Haswell-EP turbo unlock restored (`dis_ucode_ldr`, `3.3 GHz` all-core AVX2+FMA).
- **`#2` (`STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_Q8GU=1`) — ALREADY ACTIVE BY DEFAULT (no-op):**
  - `engine/include/strata/prefill/own_only_switches.hpp` already sets all three switches on CUDA `STRATA_PF_OWN_ONLY` builds (`build/`, `build-q4lite/`).
  - Baseline logs confirmed `40 of 40 layers` (Qwen4) and `48 of 48 layers` (Qwen3.8) already run on the fused kernels by default.
  - Interleaved A/B matched baseline within noise and bit-matched greedy outputs (`Qwen4`: 4K `2610.5` vs `2583.7 tok/s`, 20K `4927.9` vs `4912.9 tok/s`, decode `154.7 / 164.4` vs `154.6 / 163.9 tok/s`; `Qwen3.8`: 4K `840.4` vs `843.2 tok/s`, 20K `1480.5` vs `1483.8 tok/s`).
- **`#5` (`STRATA_GDN_KEYHEAD=2`) — REJECTED on 68-SM RTX 2080 Ti:**
  - `build/gdn_rec_parity`: bit-exact (`0 failures`, `T=1..4099`).
  - `build/gdn_rec_parity --bench`: `gdn_rec_kh_kernel` vs `gdn_rec_cols_pipe_kernel` was `0.96×` at 2K (`1.92 → 2.01 ms`), `0.98×` at 8K (`7.99 → 8.15 ms`), `1.00×` at 32K (`33.55 → 33.62 ms`) — only beats baseline on `<= 47 SM` GPUs.
  - End-to-end A/B neutral (`Qwen4` 4K/20K `2579.2 / 4916.5` vs `2583.7 / 4912.9`; `Qwen3.8` `843.0 / 1484.6` vs `843.2 / 1483.8`, greedy identical).
- **`#3` (Wiring `dense_i8_tc_prefill` `m8n8k16` into `sm_75` generic dispatch) — REJECTED (prototype reverted):**
  - `build/dense_i8_tc_test`: `DECODE Q8_0..IQ4_XS` (`rel_rms ~1.1e-7`) and `Q8_CPASYNC` parity OK (`multi_mmvq` fails on `sm_75` as expected without `cp.async`).
  - With `turing-unlock` FP16 cuBLAS active, `dense_i8_tc_prefill_kernel` was **2.3×–7.9× slower** per dense projection (`Qwen4` 4096t chunk: `gdn` `41 → 122 ms`, `qsa proj` `20 → 58 ms`, `router+shared` `13 → 53 ms`, `gdn out proj` `12 → 95 ms`; end-to-end **−25.0% at 4K** [`2583.7 → 1939.2 tok/s`], **−26.4% at 20K** [`4912.9 → 3618.0 tok/s`], `greedy_match_4k=False`).
  - `Qwen3.8` regressed **−4.3% at 4K** (`843.2 → 807.1 tok/s`) and **−5.4% at 20K** (`1483.8 → 1403.4 tok/s`, `qsa proj` `369 → 581 ms`, `router+shared` `236 → 921 ms`, `gdn out proj` `266 → 608 ms`).
  - Prototype reverted cleanly; `Qwen3.8` 4K/20K prefill remains dominated by `wait copy` (`54.9%` at 4K, `30.7%` at 20K).
- **Remaining `NEW-IDEA.md` items closed / parked (zero-output-change policy; `NEW-IDEA.md` deleted):**
  - `#1` (LuckySpec verification pruning) & `#7` (`STRATA_ROUTE_TAIL_SKIP`): **Rejected/parked** — lossy/approximate routing changes outputs; incompatible with strict no-output-change policy.
  - `#4` (Non-`cp.async` multi-output Q8 TC): **Parked** — low ROI; single-output `dense_i8_tc_mmvq` already loses to `STRATA_Q8_LOADX=1` at small `T`.
  - `#6` (Ostinato scheduling / upload dedup): **Closed (already covered / N/A)** — Strata already has a unified cross-layer GPU expert cache (`2795` shared slots across all 48 layers), decode CUDA graph capture (`1..12`-token windows), and unique per-chunk cold-expert upload dedup (`prefill.cpp:5532-5572` skips both GPU0 and GPU1 resident experts). Upstream's cross-chunk `STRATA_PREFILL_LAYER_MAJOR=1` explicitly declines `--peer-device` (`prefill.cpp:10480`) and introduces rounding drift (`KL 0.0007–0.009`).
  - `#8` (Fused `sm_75` WMMA vision attention `HD=72`): **Parked / N/A** — both deployed configs run vision on CPU (`"gpu": false, "threads": 18`), and vision does not affect LLM tok/s.

## 2026-12-17 — Exact / Output-Preserving Candidate Sweep (`#1`–`#9`, `v0.2.33` / `0.1.83`, base `ae8234229`)

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink NV2, CUDA 13.5.79, `turing-unlock` active), Xeon E5-2696 v3 (`3.3 GHz`), `Qwen3.8-Flash-Next Q8_0` (`profiles/strata-qwen.json`: `--spec 4 --spec-min-p 0.45 --mtp-window 4096 --kv-resident 32768 --max-context 262144 --kv int8 --peer-device 1`, `STRATA_SPEC_COUPLED=1`, `STRATA_TSUM=1`, `STRATA_GR_Q8_PFS=1`). All engine defaults unchanged.
- **Exactness methodology:** Async adaptive swaps (`STRATA_ADAPT_OVERLAP=1` + `--adapt-every 2`) cause cross-run CPU/GPU residency drift (1-ULP FP order shift across runs); exactness gates therefore ran with frozen expert cache (`--adapt-every 0`, `STRATA_ADAPT_OVERLAP=0`) and verified self-consistency (`base` vs `base_rep`: `10/10` greedy, `4K=True`, `3/4` vs `4/4` on `D4` under deployed `temp=1.0 top_p=0.95 top_k=20 seed=42..45` due to multi-GPU peer reduction). Performance A/B ran with full production adaptive cache ON (`5` rotating interleaved rounds).
- **Bug fix kept in code (`kv_stream.cu`, `kv_stream_parity.cpp`):**
  - Fixed real overflow/stuck-lock bug in `probe_block_fast` / `resolve_body_fast` (`STRATA_KV_STREAM_FAST=1`): bounded `miss_block` writes to `m.n_slots`, rolled refused `-2 → -1` claims back via `atomicCAS`, clamped `need = min(s_nmiss, n)`, and incremented `m.ctl[3]` on `placed < s_nmiss`. Added `overflow_contract` canary + rollback + recovery test (`1536 misses > 1024 slots`) in `kv_stream_parity.cpp`.
- **Parity harnesses PASSED (0 failures):**
  - `rope_table_skip_test`: PASS (0 failures).
  - `gr_parity --selftest`: PASS across default, `STRATA_GR_DOWN_RPW=1`, `=2`, and `STRATA_GR_DOWN_NOSPILL=1`.
  - `kv_stream_parity`: PASS (default + `STRATA_KV_STREAM_FAST=1`) across `int8`/`fp16`/`q4_0`/`k8v4`, ring restore, 8-range lazy host copy, `groups`, and `overflow_contract`.
  - `kv_window_parity`: PASS (default + `STRATA_KV_STREAM_FAST=1`) across `q4_0`/`int8`/`k8v4` direct + graph.
- **Kept opt-in in `strata-qwen.json` (verified wins, defaults unchanged):**
  - **`#6` `STRATA_ROPE_TABLE_SKIP=1` — KEPT:** Startup confirmed `RoPE table omitted (64.0 MiB of VRAM left to the expert cache)`, increasing GPU expert cache **`2795 → 2807` (+12 slots)** and reducing RSS by `~60 MiB`. Fixed-slot (`2795`) exactness matched `base_rep` **`10/10` greedy, `4/4` deployed sampling, `4K=True`**. Over **5 rotating interleaved pairs** (production adapt ON): 4K decode **`44.5 → 46.7 tok/s` (+4.94% median**, won 4/5 pairs: `[+3.2, -0.5, +2.3, +1.9, +1.8]`), 20K decode **`59.5 → 59.5 tok/s` (0.00%)**, 4K/20K prefill **`849.6 → 851.6` (+0.24%) / `1481.5 → 1482.3` (+0.05%)**.
  - **`#7` `STRATA_KV_HOST_LAZY=1` + `STRATA_KV_HOST_SHRINK=1` — KEPT (RAM/startup win, not tok/s):** 100% bit-exact at 48,246 tokens (`match_g=True`, `match_d=True`, `seed=77`) + `kv_stream_parity` lazy pass. Saved **−2.87 GiB** initial pinned RAM (`107,774 → 104,904 MiB` RSS), **`−1.5 s`** load (`130.7 → 129.2 s`), pinned `0.58 GiB` of `3.09 GiB` at 48K, and live-unpinned **`0.39 GiB` (`405 MiB`)** back on follow-up short prompt (`105,361 → 104,956 MiB`). Decode identical (`34.7 / 36.8` vs `34.7 / 36.8 tok/s`).
- **Rejected (left unset in profile; exactness passed unless noted):**
  - **`#1` `STRATA_KV_STREAM_FAST=1`:** Patched & 100% bit-exact at 48K (`match_g=True`, `match_d=True`, `345 MiB` KV RAM reads/req), but neutral on 2× 2080 Ti (`GPU-reach wait −0.01..−0.03 ms/win`, `34.7 / 36.8` vs `34.7 / 36.8 tok/s`, `<0.05%`). Overflow fix kept in engine; flag left unset.
  - **`#2` `STRATA_GR_DOWN_RPW=1|2` & `#8` `STRATA_GR_DOWN_NOSPILL=1`:** Exact (`10/10`, `4/4`, `4K=True`), but failed 5-pair interleaved A/B (`gr_rpw2`: 4K decode `44.5 → 44.2` [`−0.67%`, deltas `[+0.1, -3.3, -0.3, -0.6, +1.4]`], 20K `59.5 → 57.6` [`−3.19%`, deltas `[-7.5, -2.3, +2.0, +2.0, -3.5]`], `wait 14.84 vs 14.95 ms`). `gr_rpw1` and `gr_nospill` trailed `gr_rpw2` in screening.
  - **`#3` `STRATA_MTP_DUAL_STREAM=1`:** Confirmed active (`CUDA0 side-stream overlap`), exact (`10/10`, `4/4`, `4K=True`), rejected (`draft 3.10/3.40/3.41 ms` vs `base 3.10/3.34/3.38 ms` — `0.00..+0.06 ms` slower).
  - **`#4` `STRATA_MTP_COND_GRAPH=1`:** Confirmed active (`CUDA0 conditional graph chain, max_steps=3`), exact (`10/10`, `4/4`, `4K=True`), rejected (`draft 3.11/3.35/3.31 ms` vs `base 3.10/3.34/3.38 ms` — `±0.03 ms`, `<0.1%` of 52 ms window).
  - **`#5` `STRATA_PLE_COMPACT=1` + `STRATA_PLE_COPY_STREAM=1`:** Exact (`10/10`, `4/4`, `4K=True`), neutral (`4K +0.02..+0.19%`, `20K −0.15..−0.39%`; PLE is only `1.3%` of Q8_0 20K prefill).
  - **`#9` `STRATA_EMBED_VRAM=1`:** Placed `644 MiB` in VRAM before expert cache, **stealing 130 GPU expert slots (`2795 → 2665`, −4.7%)**, regressing prefill (`845.1 / 1483.0` vs `849.4 / 1497.9`) and VRAM hits (`6.44` vs `6.79`).
- **Not run:** HIP, SYCL, Metal builds of the `kv_stream.cu` fix; `Qwen4-35B` profile sweep (outside `NEW-IDEA.md` scope). `NEW-IDEA.md` deleted after recording all results.

## 2026-12-19 — Cold Start, GPU Vision (`sm_75` FA + Qwen4 Transient Scratch), Multi-Frame `VENCB` & Video Pipeline (`v0.2.35` / `0.1.85`)

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink NV2, CUDA 13.5.79, `turing-unlock` active), Xeon E5-2696 v3 (`3.3 GHz`), 128 GB DDR3-1866, Kingston SNVS500G NVMe (`1.86 GB/s` sequential `O_DIRECT` ceiling). All new engine features are strictly opt-in; default paths stay byte-identical to `v0.2.35`.
- **Changes implemented:**
  - **Cold start (`STRATA_FAST_LOAD=1`, opt-in):**
    - `engine/src/kernels/ngram.cpp`: `O_DIRECT` aligned-window bounce staging (`2` workers) for `STRATA_PLE_RAM_THP=1` even when GGUF tensor offset is not 4 KiB-aligned.
    - `engine/src/core/expert_source.cpp`: Linux `O_DIRECT` aligned-window reader in `load_experts_gguf` (`<= 4` workers) + 16-thread `ParallelTouch` for paced 1 GiB page-faulting in `pin_cache_complement` (with worker CPU-affinity unpinning). Kept `pin_cache_complement` copy at upstream `batch=32` / `6` threads (testing `batch=64` + `4` threads increased bounce RAM into `zram0` and was reverted).
    - `engine/src/core/peer_experts.cpp` & `engine/src/program/generate.cpp`: file-order `(layer, expert)` batched `copy_blobs` (4 unpinned reader threads, `batch_n=64` double-buffered pinned staging + async `fill_slot`, exact profile-rank slot assignment preserved) for GPU 0 primary and GPU 1 peer cache fills.
  - **Vision & video (`STRATA_VISION_GPU_STREAM=1`, `STRATA_VISION_FA=1`, `STRATA_VISION_SHM=1`, `VENCB`, `video_url`):**
    - `engine/src/prefill/prefill.cpp` & `engine/src/program/generate.cpp`: extended `Prefill::vision_scratch` to owned idle `!borrowed` regions AND added zero-permanent-VRAM transient `cudaMalloc`/`cudaFree` `VitScratchLease` on the GPU with the most free VRAM (`>= 300 MiB` free, keeping `>= 96 MiB` headroom; `cap0=288 MiB` for batch) — unlocks embedded GPU vision on `Qwen4-35B` (`--layer-split 21`) with `0` expert slots lost.
    - `engine/src/vision/vit_gpu_stream.cu`: added fused `sm_75+` FP16→FP32 bidirectional FlashAttention kernel `k_vit_flash_attn_hd72` (`mma.sync.aligned.m16n8k8`, online softmax, `0` shared-memory bank conflicts, `0` bytes `d_S` scratch) gated on `STRATA_VISION_FA=1`.
    - `engine/src/vision/vit_gpu_stream.{hpp,cu}`, `engine/src/program/generate.cpp`, `terminal/serve/server.py`: added `VENCB` multi-frame ViT layer-sharing protocol (`READY ... venc vencb`) that decodes/resizes frames in parallel across unpinned CPU threads, groups same-resolution frames, and streams each of the 27 ViT layers over PCIe once per sub-batch with strictly per-frame attention. Added `STRATA_VISION_SHM=1` (`/dev/shm` temp dir) and parallel PIL normalization in `Vision.encode_all`.
    - `terminal/serve/video.py`, `terminal/serve/frontend.py`, `terminal/serve/server.py`: native `video_url` / `video` / `input_video` support (frame lists, animated GIF/WebP/APNG via Pillow, and MP4/WebM/MKV/MOV/AVI via `ffmpeg` / `av` / `cv2` / `gst-launch-1.0`), expanded to sampled frames and routed through `VENCB` (default cap `STRATA_VIDEO_MAX_FRAMES=16`, `STRATA_VIDEO_FRAME_TOKENS=256`).
- **Measured results (rig, passed):**
  - **Vision FlashAttention (`STRATA_VISION_FA=1` vs `0` cuBLAS 3-pass) parity & speed (`vit_parity` standalone on GPU 1):**
    - `Qwen3.8 mmproj` (`D=2560`, `HD=72`):
      - `1080p` (`1008 tok`, `N=4032`): **`359.7 → 272.7 ms` (`1.32×`, `−24.2%`; attn `163.8 → 77.7 ms`, `2.11×`)**, `max_abs=0.001622`, `rel_rms=1.95e-3`, `cos=0.9999981`.
      - `720p` (`920 tok`, `N=3680`): **`265.3 → 196.2 ms` (`1.35×`, `−26.0%`; attn `135.0 → 66.2 ms`)**, `cos=0.9999982`.
      - `odd 1000×777` (`744 tok`, `N=2976`): **`205.3 → 164.6 ms` (`1.25×`, `−19.8%`)**, `cos=0.9999983`.
      - `512×512` (`256 tok`, `N=1024`): `86.8 → 86.6 ms` (PCIe-bound), `cos=0.9999981`.
      - 16-frame 720p video (`252 tok/frame`): `1×1 FA=0` **`1,702.1 ms`** → `VENCB FA=0` `725.3 ms` → **`VENCB FA=1` `628.1 ms` (`2.71×`)**; frame 15 `1×1 FA=0 vs B_FA0` `max_abs=0.000000`, `cos=1.000000000`; `1×1 FA=0 vs B_FA1` `cos=0.9999975–0.9999985`.
    - `Qwen4 mmproj` (`D=2048`, `HD=72`):
      - `1080p`: **`353.3 → 266.2 ms` (`1.33×`, `−24.6%`)**, `cos=0.9999982`.
      - 16-frame 720p video: `1×1 FA=0` **`1,681.3 ms`** → **`VENCB FA=1` `620.2 ms` (`2.71×`)**, `cos=0.9999971–0.9999986`.
  - **`Qwen4-35B-A3B Q8_0` live engine (`build-q4lite/strata`, `--layer-split 21`):**
    - **Cold start READY (`STRATA_FAST_LOAD=1` + `STRATA_KV_HOST_LAZY=1` + `STRATA_KV_HOST_SHRINK=1`):** **`59.64 s → 45.68 s` (`−13.96 s`, `−23.4%`)** (`PLE 20.27 GiB`: buffered `14.2 s` → `O_DIRECT 11.6 s`; `Arena 31.88 GiB`: `1.56 → 1.69 GiB/s`; `KV host pinned`: `5.16 → 0.08 GiB`). Prefill/decode unchanged (`4104t` `1558 → 1544 ms` [`2634 → 2658 tok/s`], decode `163.2 vs 161.9 tok/s`, `44/47` drafts, `4569` GPU1 slots).
    - **Live 1080p image (`VENC` GPU1 transient scratch, 0 permanent VRAM lost):** CPU `strata-vision` (`18` threads) **`6,020.6 ms`** → live GPU **`258 ms` warm (`23.3×` faster)** / `1,622 ms` cold incl. 860 MiB mmproj lazy load.
    - **Live 16-frame 720p video (`VENCB`, single `B=16` pass on 288 MiB transient scratch, unpinned prep):** **`630 ms` (`636.9 ms` wall, `39.4 ms/frame` — `2.67×` faster than 1×1 GPU, `~38×` faster than CPU)**.
  - **`Qwen3.8-Flash-Next Q8_0` live engine (`build/strata`, `--peer-device 1`):**
    - **Cold start (`STRATA_FAST_LOAD=1`):** `CACHE0` `13.2 → 12.7 s`, `PEER1` `22.6 → 19.2 s` (`−3.4 s`, `−15.0%`), `pin_cache_complement` `57 s` copy (`86 s` total, plus 16-thread `ParallelTouch` on paced path).
    - **Live 1080p image (`VENC`, GPU1 160 MiB idle scratch):** `FA=0` `346.4 ms` → **`FA=1` `259.7 ms` (`1.33×`)**.
    - **Live 16-frame 720p video (`VENCB`, `B=9+7` on 160 MiB idle scratch, unpinned prep):** `1×1 FA=0` `~1,702 ms` → **`VENCB FA=1` `675.3 ms` (`2.52×`, `42.2 ms/frame`)**.
- **Rejected (not deployed):**
  - `STRATA_PF_PEER_STREAM=0.46` vs `0.38` on `Qwen3.8`: 4K `4384 → 4360 ms` (`−0.5%`), 20K **`13630 → 13944 ms` (`−2.3%` slower)** — kept `0.38`.
  - `pin_cache_complement` `batch=64` + `4` threads: pushed bounce RAM into `zram0` (`57 → 132 s`) — reverted to `batch=32` + `6` threads.
- **Deployed to profiles & rig:**
  - `profiles/strata-qwen.json` & rig `strata-qwen.json`: added `STRATA_FAST_LOAD=1`, `STRATA_VISION_FA=1`, `STRATA_VISION_SHM=1`.
  - Rig `strata-qwen4-35b.json`: added `STRATA_FAST_LOAD=1`, `STRATA_KV_HOST_LAZY=1`, `STRATA_KV_HOST_SHRINK=1`, `STRATA_VISION_GPU_STREAM=1`, `STRATA_VISION_FA=1`, `STRATA_VISION_SHM=1`.
- **Validation:**
  - **Passed:** `terminal/serve/test_video_and_vencb.py` + `test_frontend.py` (`29/29` on rig `.venv` with Pillow), `nv_defaults_test`, `adapt_shift_test`, `suffix_drafter_test`, `rope_table_skip_test`, `kv_stream_parity` (default & `FAST=1`), `vit_parity` (Qwen3.8 & Qwen4 mmproj), `build/strata` + `build-q4lite/strata` builds and live smoke/bench runs.
  - **Not run:** HIP, SYCL, Metal builds; live MP4 decode via `ffmpeg` (not installed on rig; animated GIF + frame lists tested via Pillow).

## 2026-12-22 — Qwen4-35B-A3B (`v0.2.37` / `0.1.89`) Pipeline, RoPE Skip & `prefill_pipe` Check

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, CUDA 13.5), `build-q4lite/strata`, `--layer-split 21`, `--max-context 1048576`, `--kv int8`, `--kv-resident 196608`, `--mtp-q4 head`, `STRATA_SPEC_COUPLED=1`, `STRATA_SPEC_GUMBEL=1`, `STRATA_SUFFIX_CACHE=1`.
- **Code changes (`engine/src/program/generate.cpp`, `README.md`):**
  - Wired `propose_suffix` / `rolling_sfx` fallback into the overlapped pipeline loop (`pick_lookup` and `STRATA_PIPELINE_LOOKUP_RUN`), clamped overlapped `A.T` at `max_context` instead of stopping up to 7 tokens early, and added a startup diagnostic when spill flags are set on `--layer-split` (also clarified in `README.md`).
- **Live measurements on dual 2080 Ti:**
  - **`STRATA_ROPE_TABLE_SKIP=1` (DEPLOYED to rig `strata-qwen4-35b.json`):** Freed `256.0 MiB`/card (zero quality change). GPU 0 stayed **100% resident (`5,376/5,376`, zero-doorbell graph, `967 MiB` free)**; GPU 1 jumped **`4,567 → 4,650 / 4,864` (+83 slots, 95.6%; total `10,026 / 10,240 = 97.9%`)**. Decode (`C1`, `max_new=256`): `greedy_code` **`169.9 tok/s`** (`176/240` drafts, `99.2%` hit), sampled `T=1.0` (`top_p=0.95`, `top_k=20`): `samp_reason` **`145.6`**, `samp_code` **`134.1`**, `samp_repeat` **`223.2`** (`146/160` suffix drafts), `samp_prose` **`150.7 tok/s`** (mean **`163.4 tok/s`**, `99.3–99.8%` hit rate). Also removed no-op `STRATA_EXP_MODE=8` (`not covered` on `n_embd 2048, n_ff 512`).
  - **`--pipeline-windows 2` (REJECTED — deadlocks on Qwen4 `sm_75` split):** Hung at `0%` GPU util on 3/3 runs (`toks=22`, `toks=200`, and `toks=25` even with plain `--pipeline-windows 2` and `STRATA_SUFFIX_CACHE=0`), and dropped GPU 0 cache `5,376 → 4,720` (`99.8% → 93.1%` hit rate). Kept `--pipeline-windows 0` + `STRATA_SPEC_COUPLED=1` + `STRATA_SPEC_GUMBEL=1`.
  - **`prefill_pipe` sweep at 4K (`4,241` tok) & 16K (`16,856` tok) (REJECTED — default `0` fastest):**
    - `4K`: `pipe=0` **`2,603.9 tok/s`** (`1,628.7 ms`) vs `512` `2,545.8` vs `1024` `2,557.9` vs `2048` `2,566.9` (`−1.4%` to `−2.2%`).
    - `16K`: `pipe=0` **`4,544.6 tok/s`** (`3,709.0 ms`) vs `512` `4,479.8` vs `1024` `4,534.1` vs `2048` `4,524.7`.
- **Validation:** `build/strata` + `build-q4lite/strata` built on CUDA `sm_75`, `check_no_mmq.py` CLEAN (4,130 & 4,391 device funcs), `check_no_ggml.py --sources` CLEAN (0 problems), live spill-on-split diagnostic confirmed. Not run: HIP/SYCL/Metal.

## 2026-12-22 — Qwen3.8-Flash-Next (`v0.2.37` / `0.1.89`) Medium-Prompt CPU Share, Q8 In-Place, Profile & Config Cleanup

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, CUDA 13.5), `build/strata`, `--peer-device 1` (`2,806` GPU 0 + `4,146` GPU 1 = `6,952 / 24,576` resident), `--prefill auto:16384`, `--kv-resident 32768`, `--max-context 262144`, `--pcie-frac 0`. Xeon `package_throttle_count = 0` (`5.04–5.81 ms/expert`).
- **Medium-prompt prefill A/D/B (`200` to `8,192` fresh tokens, 8-tok greedy check):**
  - **Arm A (`STRATA_PREFILL_CPU_SHARE=0`, floor `1024`):** `200t` `1,995.4 ms` (`100.2`) · `512t` `2,534.3 ms` (`202.0`) · `1,024t` `3,084.8 ms` (`332.0`) · `1,753t` `3,888.7 ms` (`450.8`) · `2,560t` `4,089.0 ms` (`626.1`) · `8,192t` `5,687.0 ms` (`1,440.5 tok/s`).
  - **Arm D (`CPU_SHARE=0`, `STRATA_PREFILL_STREAM_MIN=3072`):** `200t` `1,954.7 ms` (`+2.0%`) · `512t` `2,542.7 ms` (`-0.3%`) · `1,024t` `3,088.0 ms` (`-0.1%`) · `1,753t` `3,606.0 ms` (`+7.3%`) · `2,560t` `4,028.4 ms` (`+1.5%`) · `8,192t` `5,698.1 ms` (`-0.2%`).
  - **Arm B (`CPU_SHARE` ON — upstream default `<= 3,072` tokens, DEPLOYED):** `200t` **`1,031.4 ms` (`193.9 tok/s`, `1.93×`)** · `512t` **`1,307.5 ms` (`391.6 tok/s`, `1.94×`)** · `1,024t` **`1,720.0 ms` (`595.3 tok/s`, `1.79×`)** · `1,753t` **`2,161.4 ms` (`811.0 tok/s`, `1.80×`)** · `2,560t` **`2,602.4 ms` (`983.7 tok/s`, `1.57×`)** · `8,192t` `5,706.7 ms` (`1,435.5 tok/s`, unchanged). All 5 medium prompts (`200–2,560`) matched Arm A 8/8 greedy tokens.
- **`STRATA_Q8_INPLACE=1` + `STRATA_Q8_FAST=1` vs OFF (`STRATA_Q8_LOADX=1`):**
  - `GPU-reach wait` mean across 4 decode prompts (`greedy_code`, `samp_reason`, `samp_code`, `samp_repeat`): **`13.58 ms`** (`A`: `14.54 / 13.59 / 13.82 / 12.31`, `B`: `14.28 / 13.66 / 13.88 / 12.53`) vs **`13.79 ms`** (`D_loadx`: `14.44 / 13.24 / 13.85 / 13.63`). Slightly faster on wide `T=5` suffix-repeat windows (`−1.2 ms`), neutral elsewhere, `+0 MiB` VRAM — **KEPT**.
- **`spec_min_p` per-request sweep (`T=1.0`, 2 prompts × 2 reps):** `0.35` `48.6` · `0.45` `47.1` · `0.55` `50.7 tok/s` (high run-to-run adaptive variance ~10 tok/s — **kept `0.45`**).
- **Config fixes deployed to rig `strata-qwen.json` (`.bak` saved) & `profiles/strata-qwen.json`:**
  - Changed `--conversation-spill-dir` to `/dev/shm/strata-spill-qwen38` (prevents cross-model cleanup under `--conversation-spill-persist`).
  - Removed `STRATA_PREFILL_CPU_SHARE=0` (restoring 1.57–1.94× medium-prompt speedup + re-enabling `STRATA_PF_PEER_CPU=1` / `STRATA_PF_PEER_STAGED_STREAM=0.50`), removed `STRATA_PROFILE_RANK_HEAT=1` (prevents short-session profile drift), and removed no-ops (`STRATA_SPILL_ON_SHUTDOWN`, `STRATA_PCIE_BY_ROWS`, `STRATA_POOL_FUSE_QH`, `STRATA_ROUTE_TAIL_SKIP`).

## 2026-12-22 — Cross-Engine Bit-Identical Speedups (Mistral5-Nano, Qwen3.8-Flash, Qwen4-35B)

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NV2), Xeon E5-2696 v3 (18C/36T, AVX2), CUDA 13.5, GCC 16.2.1.
- **1. Mistral 5 NemoChonk-Nano-95B (`strata-nemochonk`, `UD-Q8_K_XL` / MXFP4, `MTP-3`, `Q8_0` KV, `512K` ctx):**
  - **Code changes (`nc_engine.cu`, `nc_kernels.{cuh,cu}`, `nc_cpu_mxfp4.cpp`, `nc_cpu_mxfp4_avx2.cpp`, `nc_unit_test.cpp`):**
    - MTP KV-only fast path (`run_dsa_kv_only` + `out_h == nullptr` early return in `run_mtp_batch` with dedicated CUDA graph key `0x20000040 | p_id`), `ev_emb_copy` wait/record guarding `h_emb_stage`, and switched all-accepted catchup (`nc_engine.cu:6720`) to pass `nullptr`.
    - Deterministic batched multi-block 11-bit parallel radix Top-K for `T = 1..6` (`k_dsa_*11_batched` + parallel shared-memory sorted merge, `6 × (2180 + max_ctx_aligned4)` scratch) matching `k_dsa_topk_fast` element-by-element (`nc_unit_test`: `exact_diff=0` at `T=1` and `T=4`, `KV=65536`).
    - Dynamic 16-row (64 B cache-line aligned) atomic work-stealing in CPU MXFP4 Phase 1 (`W2`) and all-zero 32-float activation block skip in `nc_mxfp4_gemv_4rows_avx2_impl`.
  - **Live before/after (`task-9449` vs `task-9575`, exact same 16K + 82K prompts, `STRATA_NC_PREFILL_PROF=1`):**
    - `16K greedy`: prefill **`9,837.3 → 9,511.5 ms` (`1,665.5 → 1,722.5 tok/s`, `+3.4%`)**, decode **`69.0 → 73.3 tok/s` (`+6.2%`)**, `mtp=` `122.6 → 64.2 ms/chunk`, **12/12 exact greedy parity**.
    - `82K greedy` (`65,541` new + `16,639` reused): prefill **`46,544.6 → 44,799.4 ms` (`1,408.1 → 1,463.0 tok/s`, `+3.9%`, `−1.75 s`)**, decode **`68.8 → 71.4 tok/s` (`+3.8%`)**, `mtp=` `140.3–142.3 → 61.0–61.2 ms/chunk` (`260`-tok tail `30.2 → 10.2 ms`, `3.0×`), **12/12 exact greedy parity**.
- **2. Qwen3.8-Flash-Next Q8_0 (`build/strata`, `--peer-device 1`):**
  - **Xeon E5 `kq_window_bench` (pre-check):** `BASE` `20.18 ms/window` → `STATIC + PF` **`15.59 / 14.38 / 12.78 ms`** (`−22.7%` to `−36.7%`) vs `PIN (shared-L3) + PF` `17.70 / 16.65 / 15.73 ms` (rejected shared-L3 pin; kept static slices + L3 prefetch).
  - **Code changes (`pool.cpp`, `generate.cpp`, `rolling_suffix.hpp`, `conversation_spill.hpp`, `suffix_drafter_test.cpp`):**
    - Excluded peer-GPU (`GPU 1`) experts from `STRATA_L3_PF` router votes (`q.blob(eid) != nullptr` check + `t->d.peer->has(nl, e)` filter) so Haswell L3 prefetch never wastes bandwidth on GPU-1 experts.
    - Added atomic `RollingSuffixSource::save_file` / `load_file` (`STRSFX01`, `0600`, `O_NOFOLLOW` + UID check) into `spill.dir()/rolling-suffix.bin` and preserved it in `conversation_spill.hpp::adopt_locked()`.
  - **Live A/B on dual 2080 Ti (4 prompts × 256 tok, `package_throttle_count` delta `= 0` across all arms):**
    - **Bit-exact check (`--adapt-every 0`, `STRATA_SUFFIX_CACHE=0`):** `STATIC_FRZ == PF_T6_FRZ` **`True`** (`samp_code` CPU `35.38 → 31.51 ms`, `−10.9%`; `samp_prose` CPU `18.81 → 16.55 ms`, `−12.0%`).
    - **Production config (`BASE` vs `STATIC_ONLY` vs `L3_PF_T4` / `T6` / `T8`):**
      - `BASE`: `42.9 / 39.1 / 43.2 / 48.7` (mean **`43.5 tok/s`**).
      - `STATIC_ONLY`: `55.2 / 51.6 / 50.0 / 59.0` (mean **`54.0 tok/s`**, `+24.1%`).
      - `L3_PF_T4`: `54.1 / 50.7 / 49.8 / 60.4` (mean `53.8 tok/s`).
      - `L3_PF_T8`: `55.8 / 53.3 / 52.9 / 55.0` (mean `54.3 tok/s`).
      - **`L3_PF_T6` (DEPLOYED to rig & `profiles/strata-qwen.json`):** **`59.7 / 53.6 / 55.1 / 61.2 tok/s`** (mean **`57.4 tok/s`**, **`+32.0%` over BASE**, **`+6.5%` over `STATIC_ONLY`**, CPU `24.09 → 20.12 ms/window`).
- **3. Qwen4-35B-A3B Q8_0 (`build-q4lite/strata`, `--layer-split 21`):**
  - **Zero-code switch A/B (4 prompts × 256 tok):**
    - `BASE`: `155.3 / 129.8 / 119.1 / 153.1` (`commit=0.24–0.37 ms`).
    - **`STRATA_SPLIT_COMMIT_ASYNC=1 + STRATA_VERIFY_LAYER_AR=1 + STRATA_P2P_HANDOFF=1` (DEPLOYED to rig `strata-qwen4-35b.json`):** **`156.5 / 136.9 / 126.8 / 153.6 tok/s`** (`+0.8% / +5.5% / +6.5% / +0.3%`, `commit=0.04–0.06 ms`, **greedy parity `True`**).
    - `+ STRATA_SPEC_COST=1` (REJECTED): `156.7 / 124.3 / 127.2 / 147.7 tok/s` (`−4.2%` on reasoning, `−3.5%` on prose, greedy parity `False`).
  - **`--pipeline-windows 2` deadlock root cause & fix (`generate.cpp`):**
    - Watchdog `stall_report` (`STRATA_WATCHDOG_S=6`) proved two ABBA deadlocks on stage 0 (`GPU 0`): (1) `while (chain_kind != 0 && mtp.chain_live())` waited without pumping `B`/`D`, and (2) `pl_apply()` called synchronous `res_upload()` (`cudaMemcpy` + `cudaStreamSynchronize(nullptr)`) while `stage 0 odd` was spinning on GPU 0 waiting for host doorbell 20 (`warmup` reached `199.3 tok/s` before `pl_apply()` hung).
    - Fixed both in `generate.cpp` (`pump0(D)`/`pump0(B)` during `chain_live()`, stage-0 drain before `mtp.prefill` when `mtp_first`, and deferring `pl_apply()` whenever any `PV[st][0/1]->in_flight()`). Rebuilt `build-q4lite/strata` cleanly (`check_no_mmq` CLEAN); **256-tok live PW2 stress & rolling-suffix restart check pending idle GPUs** (`--pipeline-windows` kept at `0` in rig config until verified live).
- **Validation:** `nc_unit_test` (ALL PASS incl. T=1 & T=4 deterministic Top-K `exact_diff=0`), `suffix_drafter_test` (incl. `save_file`/`load_file` roundtrip), `nv_defaults_test`, `adapt_history_test`, `adapt_shift_test`, `check_no_ggml.py --sources` CLEAN, `check_no_mmq.py` CLEAN on all 3 binaries. Not run: HIP, SYCL, Metal builds; live PW2 256-tok re-test after final `pl_apply()` fix.

## 2026-12-23 — Round 3: Turing Kernel Polish, L3-PF Telemetry/L0/GPU, `STRSFX02`, & `PW2` Verification

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NV2), Xeon E5-2696 v3 (18C/36T, AVX2), CUDA 13.5, GCC 16.2.1.
- **Hardware / environment diagnostics:**
  - **GPU memory clocks under CUDA load:** both 2080 Tis run at **`P2 6800 MHz`** (vs `7000 MHz` max, `−2.9%`). Reported only; kernel/driver state left untouched.
  - **`perf` / 2 MB hugepages:** `perf` is not installed (`perf_event_paranoid=2`), so 2 MB hugepage changes were skipped without dTLB walk evidence.
  - **Dead flag cleanup:** removed compiled-out `STRATA_GR_Q32_G=2` (`#if !STRATA_GR_FAST_BUILD` on CUDA) from `profiles/strata-qwen.json`, rig `strata-qwen.json`, and rig `strata-qwen4-35b.json`.
- **1. Mistral 5 NemoChonk-Nano-95B (`build-nemochonk/strata-nemochonk`, `UD-Q8_K_XL` / MXFP4, `Q8_0` KV):**
  - **Code changes (`nc_kquant_kernels.cu`, `nc_kernels.cu`, `nc_unit_test.cpp`):**
    - `launch_kquant_gemv_t`: `R=2` rows/warp for `M <= 4` and `M <= 6` when `N >= 1024` (matches `M == 1` threshold).
    - `k_bf16_gemv_m_r2<OutT, M_CONST>`: 2 rows/warp BF16 GEMV reusing activation loads/unpacks for `M = 2..8, N >= 1024`.
    - `k_dsa_indexer_scores_vec_batched`: single-pass shared-key DSA indexer scorer for `T = 2..6, idx_dim = 128, idx_heads <= 8` (bit-identical to `T=1`, `nc_unit_test`: `bit_diff == 0`).
    - `k_mqa_attn_mqa16<Q8_0/Q4_0>`: unpacks each 8-token KV tile ONCE into conflict-free 16 KiB FP32 SMEM (`float4 k_lo/k_hi/v_lo/v_hi[8][32]` + `s_pos[8]`) instead of 16× per-head unpacking across 16 warps (accelerates both sparse prefill and sparse decode).
    - Expanded `nc_unit_test` with `T = 1, 4, 6` + heavy-tie (`~50%` ties at `KV=65536`) Top-K exactness and batched indexer bit-exact parity.
  - **Live ABBA on dual 2080 Ti (`BASE` vs `CAND`, `--promote 0`, frozen cache):**
    - **Fixed `T=1` (`--mtp-depth 0 --lookup 0`, zero spec variance):**
      - `short_128`: pp `473.2 → 477.9` (`+1.0%`) · dec `77.2 → 77.2` (`+0.1%`).
      - `ctx16k_128`: pp **`1,645.3 → 1,706.1 tok/s` (`+3.70%`)** · dec `72.4 → 72.8` (`+0.47%`).
      - `ctx64k_96`: pp **`1,517.4 → 1,587.0 tok/s` (`+4.59%`)** · dec **`69.3 → 71.5 tok/s` (`+3.18%`)**.
    - **Production `MTP-3 + Lookup-3` (`T=4`):**
      - `short_256`: dec **`116.5 → 125.4 tok/s` (`+7.61%`)**.
      - `ctx16k_256`: pp **`1,636.2 → 1,695.7 tok/s` (`+3.63%`)** · dec **`86.3 → 93.0 tok/s` (`+7.81%`)** (real 18K English prompt prefill ABBA: `1,700.0 → 1,769.6 tok/s`, **`+4.09%`**).
      - `ctx64k_128`: pp **`1,520.8 → 1,577.4 tok/s` (`+3.72%`)** · dec **`78.1 → 85.1 tok/s` (`+8.92%`)**.
- **2. Qwen3.8-Flash-Next Q8_0 (`build/strata`, `--peer-device 1`, frozen cache `--adapt-every 0`, `STRATA_SUFFIX_CACHE=0`):**
  - **Code changes (`pool.{hpp,cpp}`, `native_router.{hpp,cu}`, `stubs.cpp`, `peer_experts.hpp`, `generate.cpp`):**
    - Added exact L3-PF miss hit-rate logging (`strata l3_pf: hit X/Y`), `ExpertPool::prefetch_blobs` / `last_prefetch_picks`, opt-in `STRATA_L3_PF_L0=1` (layer-0 inter-window CPU prefetch using decayed miss heat), and opt-in `STRATA_L3_PF_GPU=1` (non-blocking GPU side-stream `native_l3_pf_guess_bf16`).
  - **Live frozen-cache 256-tok measurements (`2,806` GPU 0 + `4,146` GPU 1 = `6,952 / 24,576`, `greedy_code / samp_reason / samp_code`):**
    - **`BASE_PF0` (dynamic pool):** `52.2 / 45.7 / 54.4 tok/s` (`CPU 37.51 / 36.54 / 17.55 ms/w`).
    - **`CAND_STATIC` (static slices alone):** `50.6 / 40.1 / 54.4 tok/s` (`CPU 40.96 / 42.16 / 18.77 ms/w` — slower than dynamic without prefetch).
    - **`STRATA_L3_PF=1, TOP=6` (CPU L3-PF — CONFIRMED WIN):** **`54.4 / 48.0 / 56.5 tok/s`** (`+4.2% / +5.0% / +3.9%` vs dynamic, `CPU 34.61 / 33.10 / 15.69 ms/w`, `−15.5%` to `−21.5%` CPU vs `STATIC`), exact hit rate **`39.9%` (`40,812 / 102,302`)**, 256-tok greedy parity **`True`**.
    - **`STRATA_L3_PF_L0=1` (DEPLOYED to rig & `profiles/strata-qwen.json`):** **`54.7 / 48.3 / 56.7 tok/s`** (`CPU 34.32 / 32.79 / 15.61 ms/w`, `−0.5%` to `−0.9%` CPU / `+0.6%` tok/s on matched `acc`, `10.0%` layer-0 hits `374/3,724`, zero GPU cost).
    - **`STRATA_L3_PF_GPU=1` (KEPT OPT-IN, NOT DEPLOYED):** GPU side-stream finished before CPU on **`94.3%`** of layers (`16,618 / 17,625`), cutting CPU time another **`−5.5%` to `−7.5%`** (`34.6 → 32.7`, `33.1 → 30.6`, `15.7 → 14.7 ms/w`), but GPU 0 side-stream contention reduced end-to-end tok/s by **`−2.0%`** (`53.3 / 47.0 / 55.4`).
    - **`STRATA_PEER_HEAD_SPLIT=1` (`--peer-reserve-mib 1300`) (REJECTED):** Failed startup (`mtp: the coupled draft sampler's buffers do not fit`) and reduced total GPU experts by `−72` (`+65` on GPU 0, `−137` on GPU 1).
- **3. Qwen4-35B-A3B Q8_0 (`build-q4lite/strata`, `--layer-split 21`):**
  - **`--pipeline-windows 2` deadlock fix VERIFIED 100% HANG-FREE** across all 5 prompts (1,056 tokens + 4K `LAYER_AR` check: `0` re-captures):
    - `PW0` (kept deployed): `greedy_code 224.4`, `samp_reason 121.8`, `samp_code 126.0`, `samp_prose 143.3 tok/s`.
    - `PW2`: `greedy_code 186.1` (`−17.1%`, greedy parity `False` due to GPU0 cache `98% → 94%`), `samp_reason 124.5` (`+2.2%`), `samp_code 136.8` (`+8.5%`), `samp_prose 160.7` (`+12.2%`, **+7.9% mean** on fresh sampled prompts).
    - `PW2 + LAZY_CHAIN + LOOKUP_RUN`: `217.4 / 122.7 / 120.7 / 143.0 tok/s` (neutral/slower).
  - **`STRSFX02` + `STRATA_SUFFIX_CACHE_PATH` (DEPLOYED to rig `strata-qwen4-35b.json`):** upgraded `rolling_suffix.hpp` to `STRSFX02` with `model_fp` + `[0, n_vocab)` validation and tail truncation; verified save→restore across restarts on `--layer-split 21` (`1,004` tokens, `4,048` B, `greedy_code 157.2 → 197.7 tok/s`, `samp_code 120.1 → 152.5 tok/s`).
- **4. Rejected & reverted across all 3 engines:**
  - **IEEE-754 `0x4B400000` `i2f_small` hack (`native_mmvq.cu`, `fused_gr.cu`, `nc_kquant_kernels.cu`, `nc_kernels.cu`):** tested bit-exact (`True`) but regressed Turing `sm_75` (`−0.48%` on Qwen4 `greedy_code`, `−1.5%` on Qwen3.8 `BASE_PF0` vs `CAND_PF0`) because `- 12582912.0f` adds FP32 `FADD` pressure while native `I2F.S32` uses Turing's dedicated XU pipe. Fully reverted; post-revert Qwen4 greedy parity `True` (`162.6 → 163.7 tok/s`) and Qwen3.8 `BASE_T6 == CAND_T6` greedy parity `True`.
- **Validation:** `nc_unit_test` (ALL PASS), `suffix_drafter_test` (`STRSFX02` fingerprint/vocab/truncation PASS), `gr_parity` (0 failures), `native_multi_parity` (0 failures), `check_no_ggml.py --sources` CLEAN (0 problems), `check_no_mmq.py` CLEAN on all 3 binaries (`367`, `4,132`, `4,393` device functions). Not run: HIP, SYCL, Metal builds.

## 2026-12-24 — Upstream `v0.2.41` Merge (`b931c3063`, engine `0.1.93`): Old vs New on the Rig

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink), Xeon E5-2696 v3, CUDA 13.5. Old = fork `4a6e82196` (`0.1.89`), new = the merged tree (`0.1.93`), built in its own folder. Live Runner flags, adaptation frozen (`--adapt-every 0`, `STRATA_SUFFIX_CACHE=0`, `STRATA_ADAPT_PREFILL=0`, `STRATA_ADAPT_BETWEEN_REQUESTS=0`, NemoChonk `--promote 0`), no profile or spill written. All arms in the order old 1 / new 1 / new 2 / old 2.
- **Duplicates resolved in the merge:** upstream's KV overflow guard (`#10738`), NemoChonk elastic-KV reserve borrow (`#10711`) and unified startup pass (`#11036`) replace the fork's own versions; the fork's single-wrap slot index, HTTP picture path and `STRATA_FAST_LOAD` fallback stay. Upstream's then-unused prefix helpers and their test were dropped.
- **1. Qwen3.8-Flash Q8_0 (`build/strata`): 256-token parity `True` on every pair of the 4 runs** (greedy code twice, sampled reasoning and code with seeds `101`/`102`, 16K context).
  - Write tok/s: `greedy_code 38.2 / 36.8 / 38.3 / 38.1`, `samp_reason 32.7 / 33.4 / 32.8 / 32.6`, `samp_code 34.9 / 33.0 / 35.1 / 34.9`, 16K `41.5 / 41.2 / 41.7 / 41.4`. 16K read: `1,313 / 1,313 / 1,320 / 1,318 tok/s`.
  - **Startup `172 / 134 / 123 / 201 s`:** the unified startup pass switches itself on with `--peer-device` and fills GPU 0 while the RAM copy loads. `STRATA_UNIFIED_STARTUP=0` turns it off. Same slots as before (`2,805` + `4,146`).
- **2. Qwen4-35B Q8_0 (`build-q4lite/strata`, `--layer-split 21`): parity `True` on 4 of 5 prompts across all runs.** On the first request after a start, new 1 left the common text at token `115/256` with a different draft count (`165/241` vs `172/227`); new 2 matched both old runs in full.
  - Write tok/s: `greedy_code 149.4 / 139.9 / 150.0 / 149.0`, `samp_reason 168.0 / 168.0 / 167.9 / 166.2`, `samp_code 148.0 / 147.8 / 147.8 / 146.4`, 16K `120.2 / 120.2 / 120.2 / 119.6`. 16K read: `4,422 / 4,415 / 4,390 / 4,383 tok/s`.
- **3. NemoChonk-Nano-95B (`strata-nemochonk`):** text differs between runs of the same build (old 1 vs old 2 too), so parity rests on `nc_unit_test`.
  - Fixed `T=1`, write tok/s: `greedy_code 76.3 / 76.2 / 76.0 / 75.8`, `greedy_prose 70.8 / 70.7 / 70.7 / 70.7`, 16K `72.1 / 72.1 / 71.6 / 71.6`, 67K `70.2 / 70.1 / 70.2 / 70.1`. Read: 16K `1,686 / 1,686 / 1,686 / 1,676`, 67K `1,595 / 1,596 / 1,588 / 1,589 tok/s`.
  - `MTP-3 + Lookup-3` through the server, 5 runs each, old vs new: code `95.0–116.0` vs `80.3–112.4`, prose `82.4–85.2` vs `50.8–82.8`, 16K write `84.3–93.3` vs `78.7–94.9`, 16K read `1,495–1,681` vs `1,496–1,677`. The low new values all come from one run that was slow from start to end; the cause was not found and the three later runs were normal.
- **Live-settings check on the new build:** picture question, tool call and chat all answered on the 3 models; chats restored after a restart on Qwen3.8 (`16,416 / 16,421` tokens kept) and NemoChonk (`15,575 / 15,587`).
- **Validation:** `nc_unit_test` (ALL PASS, both GPUs), `suffix_drafter_test`, `nv_defaults_test`, `adapt_shift_test`, `adapt_history_test`, `gr_parity`, `native_multi_parity`, `kv_stream_parity` (with the overflow contract), `kv_window_parity` all pass; `check_no_ggml.py --sources` 0 problems; `check_no_mmq.py` CLEAN on all 3 binaries (`367`, `4,132`, `4,393` device functions). Not run: HIP, SYCL and Metal builds, 64K+ with drafts, video.

## 2026-12-24 — NemoChonk-Nano-95B Reload, Spill, Vision Reuse & Prefix Diagnostics (`v0.2.41`)

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NV2), Xeon E5-2696 v3, CUDA 13.5, `source-0241/build-nemochonk/strata-nemochonk` (`UD-Q8_K_XL` / MXFP4, `Q8_0` KV, `--mmproj mmproj-BF16.gguf`, `--promote 0`, isolated `/tmp` spill).
- **Code changes (`nc_mmproj.hpp`, `nc_engine.{hpp,cu}`, `nc_main.cpp`, `nc_http_server.hpp`, `nc_unit_test.cpp`):**
  - **Prefix-miss position logging (§3.1):** `reuse_prefix` logs `[nc] prefix-miss: prompt=... reused=... | closest=live|parked len=... first_diff=...` (positions only, never text) on prefix misses. Verified on mutated token 42 (`first_diff=42`).
  - **`NCSPIL04` live-first + async parked spill restore (§3.2):** split live vs parked sections with independent FNV/mix checksums (backward-reads `NCSPIL03`), restores live state before `READY`, loads parked conversations on a background thread (unlinking on thread exit, joining only when parked chats are accessed/saved/unloaded).
    - Live test (8K live + 2–3 parked 20K chats, `547–657 MiB`): restore before `READY` **`425.0 → 115.4 ms`** (`136.4 MiB` live; `520.4 MiB` parked loaded asynchronously in `418.2 ms`); live resume `59.7 ms` (0 wait for parked), parked resume `20,000` tok OK; 1-byte corruption in parked section cleanly discarded parked while preserving `live_C=8,001`.
  - **Probe-before-encode image prefix reuse (§3.3):** added `compute_image_tokens_for_cfg` + `probe_image_file` / `probe_image_url` (`stbi_info_from_memory` + `nc_sha256`), running `reuse_prefix()` before encoding in both `--serve` and HTTP paths and encoding only images past `reused` (strict token-count assertion).
    - Live 18-image test (`512×512`, exceeds `kMaxCachedImages=16`): same-process Turn 2 **`5,752.8 → 103.8 ms` (`55.4×` faster)**; **post-restart Turn 2** (cold LRU, `preload=0`): **`8,499.4 → 105.6 ms` (`80.5×` faster**, `[nc] vision: skipped 18/18 cached prefix image(s)`, 0 mmproj weight loads, 0 ViT encodes).
  - **Opt-in background vision weight preload (§3.4, `STRATA_NC_MMPROJ_PRELOAD=1`, DEPLOYED to rig `strata-nemochonk.json`):** caches `3.11 GiB` FP16 pinned slab in `2,559.0 ms` after `READY`, cutting cold 18-image Turn 1 **`15,157.9 → 11,133.8 ms` (`−4.02 s`)**.
  - **Pinned-arena direct promo DMA + double-buffered async startup H2D (§3.7):** warm model reload ABBA (`BASE` vs `CAND`): **`25.40 s → 23.98 s` (`−1.42 s`, `−5.6%`)**; fixed `T=1` 16K ABBA unchanged (`pp 1,697.4 → 1,695.2 tok/s`, `dec 72.7 → 72.6 tok/s`).
- **`STRATA_NC_PREFILL_PROF=1` at 105K context (§2.3, `chunk=2048`):**
  - `pos=2K`: `tot=1,101.3 ms` (`ev_router=702.5`, `cpu_wait=204.1`, `mtp=58.4`) → `pos=104K`: `tot=1,463.3 ms` (`ev_router=1,153.4`, `cpu_wait=236.1`, `mtp=47.9`).
  - **Ruling on §4 (weighted GPU-1 expert ratio):** MoE phase is `262 ms/chunk` at 104K, of which `cpu_wait` is `236 ms` (`90%`), so GPU 0 MoE finishes behind CPU anyway (<1.5% theoretical upside) — rejected.
  - **Note on §3.6:** `ev_router` grows `+354 ms` from 4K→104K (`+3.5 ms/1K ctx`) inside the 12 DSA layers (`scores` + `topk`); deferring until sub-stage split confirms `topk` share.
- **Validation:** `nc_unit_test` ALL PASS (incl. new `mmproj token probe formula + NCSPIL04 async/split-checksum codec: OK`), `check_no_ggml.py --sources` CLEAN (`0` problems), `check_no_mmq.py` CLEAN (`367` device functions). Not run: HIP, SYCL, Metal builds.

## 2026-12-24 — `STRATA_GPU_FLIP=1`: Random First Card per Server Start (opt-in, DEPLOYED to the 3 rig Runner configs)

- **What it is:** the server (`terminal/serve/server.py`, `gpu_flip`) draws once per start whether the two like cards are shown to the engine as `0,1` or `1,0`. No engine code changed; `--peer-device 1`, `--layer-split 21` and the reserves follow the roles. Off when unset.
- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink), Xeon E5-2696 v3, the live `v0.2.41` binaries and Runner flags from a separate copy of the server, adaptation frozen, no pictures, suffix cache or spill. One start per order with the draw forced, 2 greedy requests of 400 tokens each.

| Model | GPU 0 / GPU 1 mean use, order `0,1` | order `1,0` | Seconds per 400 tokens, `0,1` | `1,0` |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash Q8_0 (`--peer-device 1`) | 97% / 8% | 9% / 97% | 13.5, 13.0 | 13.6, 12.3 |
| Qwen4-35B Q8_0 (`--layer-split 21`) | 34% / 46% | 45% / 36% | 3.0, 2.6 | 3.0, 2.6 |
| NemoChonk-Nano-95B (`--peer-device 1 --peer-direct 1`) | 73% / 22% | 22% / 76% | 4.4, 4.3 | 4.4, 4.4 |

- **Memory use mirrors exactly** (Qwen3.8 `21,634 / 21,892` → `21,892 / 21,634` MiB; Qwen4 `21,046 / 21,240` → `21,240 / 21,046`; NemoChonk `21,622 / 21,660` → `21,660 / 21,622`).
- **Text, order `0,1` vs `1,0`:** Qwen4 identical on both requests. Qwen3.8 identical on the first; on the second the `0,1` start left its own first reply while `1,0` did not. NemoChonk differs, also between two requests of one start.
- **Side effect of the test:** NemoChonk updates its `--expert-profile` file at every unload, so the live profile took in three short test sessions. Pass `--expert-profile` a copy in later tests.
- **Not run:** a load through `llama-swap`, long prompts, pictures, HIP, SYCL and Metal (the flag is CUDA only).

## 2026-12-24 — NemoChonk `STRATA_NC_DSA_TILE64=1`: No Read-Speed Drop Past Half of `--ctx` (opt-in, DEPLOYED to the rig NemoChonk Runner config)

- **Problem:** the DSA indexer scores prompt tokens in groups that share one buffer of `32 × --ctx` scores. Past `--ctx / 2` tokens only 32–63 rows fit, the group is rounded down from 64 to 32, and the Top-K runs 32 blocks on a 68-SM card. In live use at `--ctx 524288`, reads of 2,000+ tokens fell from `1,086 tok/s` (206K–257K) to `762 tok/s` (264K–298K).
- **Change (`nc_engine.cu`, `nc_unit_test.cpp`):** with the switch the buffer holds 64 rows, so the group stays at 64 or more up to `--ctx`. Off when unset. The GDP WY scratch keeps its old size either way. Cost: `128 B` per context token (`64 MiB` at 512K), `11,281 → 11,252` experts in VRAM.
- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink), Xeon E5-2696 v3, CUDA 13.5, base = fork `fd3e8260b`, live Runner flags (`UD-Q8_K_XL`, `--ctx 524288 --chunk 2048 --kv q8_0 --elastic 1`), `--promote 0`, no pictures or conversation cache, a copy of the expert profile. Every start restores the same saved 230K-token state and reads the same text on. Greedy.
- **Unit test (270,336 positions):** one 64-token group picks the same positions in the same order as two 32-token groups; `6.88 → 3.77 ms` (`1.82×`).

| Test | base 1 / cand 1 / cand 2 / base 2, fixed `T=1` | new build, switch off | base 1 / cand 1 / cand 2 / base 2, `MTP-3 + Lookup-3` |
| --- | --- | --- | --- |
| Read 230K–246K, tok/s | 1,000 / 1,131 / 1,126 / 1,099 | 1,127 | 1,097 / 1,015 / 1,126 / 1,106 |
| Read 246K–262K, tok/s | 1,103 / 1,127 / 1,125 / 1,093 | 1,087 | 1,105 / 1,042 / 1,115 / 1,081 |
| **Read 262K–278K, tok/s** | **817 / 1,040 / 1,038 / 801** | 803 | **807 / 962 / 1,042 / 809** |
| 700-token turn at 279K–281K, mean of 3, ms | 961 / 761 / 757 / 968 | 963 | 971 / 788 / 760 / 969 |
| Write at 278K, 128 tokens, tok/s | 63.3 / 63.2 / 63.8 / 63.3 | 63.4 | 62.8 / 37.2 / 65.1 / 64.8 |
| Short prompt write, 256 tokens, tok/s | 73.6 / 73.0 / 60.4 / 73.0 | 73.2 | 91.9 / 90.9 / 91.0 / 95.9 |
| 16K read, tok/s | 1,534 / 1,538 / 1,252 / 1,530 | 1,525 | 1,526 / 1,524 / 1,527 / 1,526 |
| 16K write, 128 tokens, tok/s | 70.6 / 70.6 / 63.9 / 70.8 | 70.5 | 92.1 / 85.0 / 87.5 / 89.9 |

- **Slow spells, cause not found:** three starts ran slow for part of the run: base 1 at its first request (`43.0 tok/s` write), cand 2 at its last two, cand 1 with drafts at its first five. They hit both builds; the two at the start also restored the saved state in `4.6 s` instead of `2.0 s`. Repeating the short and 16K tests (cand 3 / base 3 / cand 4 / base 4, twice per start) gave the same speed for both: short write `73.9–74.2` new vs `73.7–74.2` old, 16K read `1,557–1,562` vs `1,549–1,562`, 16K write `70.4–70.8` vs `70.5–70.9 tok/s`.
- **Text:** all runs agree on every token of the 230K–278K tests and the first two 700-token turns. Later requests differ between runs, also base 1 vs base 2.
- **Validation:** `nc_unit_test` ALL PASS, `check_no_ggml.py --sources` 0 problems, `check_no_mmq.py` CLEAN (`367` device functions). The Qwen builds do not contain these files.
- **Log line added after the A/B:** a prompt of 1,024+ tokens with nothing saved to compare against prints `[nc] prefix-miss: prompt=... reused=0 | no saved chat to compare with`, so a lost saved chat and a changed prompt look different in the log. No effect on the math; unit tests and cleanroom check repeated on the rebuilt engine.
- **Live server check (deployed engine and flags, temporary profile and spill folder):** text and picture question answered; a 4,232-token chat printed the new line once, kept `4,230 / 4,249` tokens on the next turn and `4,247 / 4,259` after a stop and start; changing the system prompt printed `closest=live len=4263 first_diff=8`.
- **Not run:** a load through `llama-swap`, a context above 281K, HIP, SYCL and Metal builds.

## 2026-12-24 — RAM Given Back at Unload: `STRATA_DROP_CACHE_ON_EXIT=1` Fixed, Saved Chats Off (DEPLOYED to all 3 rig Runner configs)

- **Problem:** after an unload the engine was gone (0 locked RAM, both cards at 1 MiB), but NemoChonk's saved chat stayed in `/dev/shm` (`3.9 GiB`) and about `60 GiB` of its model files stayed in the Linux file cache.
- **Fix 1 (`server.py`, `cache_drop.py`):** `STRATA_DROP_CACHE_ON_EXIT=1` only ran when the server was force-quit, ignored the config's `env`, and knew only the first file of a split GGUF. It now runs after every stop and covers all shards, the drafter, PLE and vision files. Off when unset. Upstream has the same bug (`8c80a3ba1` added the switch).
- **Fix 2 (`nc_engine.cu`):** a save that was cut off left `state.bin.tmp.<pid>` in RAM until a reboot. The next start with saving on now removes such files when their process has ended. Seen in the code only, never on the rig.
- **Live configs:** the switch is on for all three. NemoChonk `STRATA_NC_SPILL_ON_SHUTDOWN=0`; its small thinking file was kept through `STRATA_REASONING_SPILL_FILE` until 2026-12-25, when it was turned off too (`0`). Qwen3.8 without `--conversation-spill-persist`.
- **Setup:** 2× RTX 2080 Ti 22 GB, Xeon E5-2696 v3, 125.7 GiB RAM, live engines and flags, copies of the profiles, one short question per start.

| Model | Ready in | Stopped in | File cache loaded → after | Left in `/dev/shm` by the test |
| --- | --- | --- | --- | --- |
| NemoChonk, files still cached | 26 s | 6.1 s | 61.6 → 2.7 GiB | nothing |
| NemoChonk, cache dropped before | **60 s** | 7.4 s | 58.7 → 2.7 GiB | nothing |
| Qwen4-35B, two starts | 52 / 52 s | 1.6 / 1.6 s | 7.7 → 2.4 GiB | nothing |
| Qwen3.8-Flash | 130 s | 9.2 s | 7.5 → 1.7 GiB | nothing |

- **Cost:** a NemoChonk reload takes about `34 s` longer, and a long chat is read again after every unload. The Qwen files were hardly cached before the first Qwen4 start, so its two starts do not show a before/after.
- **Validation:** `nc_unit_test` ALL PASS with a new cleanup test, `serve.test_cache_drop` 5 pass, `check_no_ggml.py --sources` 0 problems, `check_no_mmq.py` CLEAN on `strata-nemochonk`. The Qwen engines were not rebuilt.
- **Not run:** an unload through `llama-swap`, `tools/check`, HIP, SYCL and Metal builds.

## 2026-12-25 — Upstream `v0.2.42` Merge (`64056e7d7`, engine `0.1.94`): Old vs New on the Rig

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink), Xeon E5-2696 v3. Old = the live `0.1.93` binaries, new = the merged tree plus the uncommitted RAM-at-unload work, built in its own folder with the same CMake options. Live Runner flags, adaptation frozen (`--adapt-every 0`, `STRATA_SUFFIX_CACHE=0`, `STRATA_ADAPT_PREFILL=0`, `STRATA_ADAPT_BETWEEN_REQUESTS=0`, NemoChonk `--promote 0`), no profile or chat written. Order old 1 / new 1 / new 2 / old 2.
- **Conflicts:** 20 spots in 7 files. NemoChonk drafting keeps the fork's stop-token and length limits and gains upstream's draft limit for the new thinking stop (`hold=N:ID`). Upstream's `nc_random_seed()` replaces the fork's two copies. The end-of-reply checkpoint still covers pictures and stopped replies, but is skipped at a thinking stop. All 89 fork-only switches are still read.
- **1. Qwen3.8-Flash Q8_0: token parity `True` on all 5 prompts across all 4 runs** (3 greedy, seeds `101`/`102`, up to 16K).
  - Write tok/s: `greedy_code 38.4 / 38.2 / 37.9 / 38.0`, `samp_reason 32.8 / 32.6 / 32.6 / 32.5`, `samp_code 35.1 / 35.0 / 34.7 / 34.8`, 16K `44.2 / 44.1 / 43.9 / 43.8`. 16K read: `1,316 / 1,322 / 1,308 / 1,322 tok/s`. Ready in `129 / 129 / 122 / 122 s`.
- **2. Qwen4-35B Q8_0 (`--layer-split 21`): parity `True` on 4 of 5 prompts across all runs.** New 1 left the common text on the first request after a start, at token `115/256` with `165/241` drafts. The `0.1.93` build did exactly the same in one run of the last merge test; new 2 matched both old runs in full.
  - Write tok/s: `greedy_code 148.5 / 139.9 / 147.6 / 150.0`, `samp_reason 167.4 / 167.3 / 167.3 / 166.4`, `samp_code 147.3 / 147.2 / 147.4 / 146.7`, 16K `123.8 / 123.5 / 123.3 / 122.5`. 16K read: `4,389 / 4,394 / 4,328 / 4,400 tok/s`.
- **3. NemoChonk-Nano-95B:** text differs between runs of the same build, so parity rests on `nc_unit_test`.
  - Fixed `T=1`, write tok/s: `greedy_code 75.2 / 75.2 / 74.9 / 75.1`, `greedy_prose 73.9 / 73.8 / 73.7 / 73.5`, 16K `72.2 / 71.9 / 71.9 / 71.8`, 67K `70.8 / 70.5 / 70.5 / 70.3`. Read: 16K `1,709 / 1,699 / 1,689 / 1,698`, 67K `1,619 / 1,600 / 1,594 / 1,592 tok/s`.
  - `MTP-3 + Lookup-3`, 4 runs each (old 1 / 2 / 3 / 4 vs new 1 / 2 / 3 / 4), write tok/s:

| Prompt | Old | New |
| --- | --- | --- |
| `greedy_code` | 72.7 / 98.6 / 95.3 / 67.0 | 93.2 / 102.8 / 100.2 / 95.2 |
| `greedy_prose` | 63.5 / 97.3 / 96.4 / 64.4 | 97.7 / 96.3 / 98.5 / 96.5 |
| 16K | 79.5 / 85.8 / 85.8 / 79.3 | 85.9 / 80.5 / 86.3 / 84.7 |
| 67K | 70.8 / 88.4 / 76.2 / 66.4 | 73.2 / 76.7 / 88.1 / 71.8 |
| 16K read | 1,583 / 1,692 / 1,691 / 1,582 | 1,697 / 1,575 / 1,702 / 1,695 |
| 67K read | 1,521 / 1,593 / 1,602 / 1,522 | 1,596 / 1,515 / 1,607 / 1,599 |

  - The slow spells seen before showed up again: old 1 and old 4 in all tests, new 2 only at 16K and 67K. The cause is still not known. At 67K the speed also follows how many drafts the text accepts.
- **Live-settings check on the new build (all 3 models, `STRATA_GPU_FLIP=1`):** chat, 16K prompt with a follow-up that reused it, a picture, a 4-frame video, a tool call, and a 60-token thinking limit at `temperature` 0 and 1.0 (thinking ended at `75`–`77` tokens with the closing words) all worked.
- **Validation:** `nc_unit_test` (ALL PASS), `suffix_drafter_test`, `nv_defaults_test`, `adapt_shift_test`, `gr_parity`, `native_multi_parity` pass; `check_no_ggml.py --sources` 0 problems; `check_no_mmq.py` CLEAN on all 3 binaries.
- **Python tests, merged vs pure upstream on the same PC (Python 3.14):** `serve` 3,568 pass, 1 fails and 2 hang, the same on upstream. `tools` 13 fail, the same 13 on upstream. Terminal tests that failed in the first run: 23 vs 21 fail. The 2 extra ones are older fork differences, not from this merge: the `READY` line carries extra words, and `serve/video.py` is not on the test's list of files that may use the network.
- **Not run:** HIP, SYCL and Metal builds, `tools/check` as a whole, the app's own tests, a load through `llama-swap`.
- **Deployed:** all 3 live Runner configs and start scripts point at the new build since 2026-12-25; flags unchanged. Checked: only the 9 path lines differ, every path exists, no missing libraries on the host, all 3 engines report `0.1.94`. The first real load is still open.

## 2026-12-25 — Higher Cache Hit Rates: `STRATA_NC_EXPERT_PLAN=1` (NemoChonk), `STRATA_EXACT_REPLY_IDS=1` (all models), More Chat Slots (Qwen) (opt-in, DEPLOYED)

- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink), Xeon E5-2696 v3, base = live `0.1.94` build, live Runner flags, copies of the learned profiles.

**1. NemoChonk expert cache (`STRATA_NC_EXPERT_PLAN=1`)**

- **Cause:** a growing chat borrows expert VRAM from the end of a pool laid out layer after layer, so whole layers lost all their GPU 0 experts. Every layer also had the same slot count, and the memory of a long chat was not given back when a short chat resumed from a live checkpoint.
- **Change (`nc_engine.cu`, `nc_engine.hpp`, `nc_unit_test.cpp`):** slots per layer follow the learned profile (same total bytes), the pool ends with the least used experts of all layers, a more used expert moves over a less used one before its slot is lent, and a parked long chat gives its memory back and refills the slots.
- **Production drafts (`MTP-3 + Lookup-3`, `--promote 3`), one growing chat, greedy, order cand 1 / base 1 / cand 2 / base 2 (290K only in the first pair, so its short chat follows 290K, in the second pair 150K):**

| Turn | Expert hit, base 1 / 2 | Expert hit, cand 1 / 2 | Read tok/s, base | Read tok/s, cand | Write tok/s, base | Write tok/s, cand |
| --- | --- | --- | --- | --- | --- | --- |
| 12K | 97.71 / 97.63% | 99.17 / 99.12% | 1,654 / 1,656 | 1,720 / 1,734 | 95.3 / 105.4 | 88.5 / 87.7 |
| 12K, +700 tokens | 98.48 / 98.46% | 99.46 / 99.56% | 1,300 / 1,308 | 1,327 / 1,337 | 88.1 / 83.0 | 93.0 / 92.1 |
| 150K | 95.87 / 95.86% | 98.82 / 98.77% | 1,425 / 1,436 | 1,489 / 1,496 | 83.0 / 86.7 | 85.8 / 75.3 |
| 150K, +700 tokens | 96.59 / 96.32% | 99.22 / 98.82% | 1,008 / 1,001 | 1,056 / 1,069 | 77.8 / 76.9 | 83.1 / 80.7 |
| 290K | 93.48% | 98.11% | 1,129 | 1,159 | 73.4 | 74.6 |
| 290K, +700 tokens | 93.94% | 98.99% | 817 | 850 | 82.3 | 91.5 |
| Short chat after it, turn 1 | 93.04 / 95.57% | 97.76 / 98.51% | - | - | 87.4 / 90.9 | 96.7 / 87.7 |
| Short chat after it, turn 2 | 93.71 / 95.87% | 99.19 / 99.16% | - | - | 80.3 / 89.2 | 93.0 / 89.1 |

  - Reading is 2–7% faster in every pair. Writing speed follows how many drafts the text accepts, and the texts differ, so no writing gain is claimed. Time per step: 12K `18.0 / 15.1 ms` base, `16.2 / 17.8 ms` cand.
- **Fixed `T=1`, `--promote 0`, 12K chat (base / new build with the switch off / switch on / base again):** write `70.4 / 72.2 / 72.5 / 72.0 tok/s`, read `1,543 / 1,650 / 1,719 / 1,649 tok/s`, expert hit 12K `97.44 / 96.83 / 98.75 / 97.27%`. In a short chat after it the switch did not help without promotion: turn 1 `87.65 / 89.79 / 87.69 / 89.49%`, turn 2 `93.34 / 95.55 / 88.51 / 92.23%`.
- **Text parity:** cannot be shown. The two base runs left each other after `45 / 16 / 180 / 32 / 5` tokens, the switch-on run after `45 / 16 / 80 / 26 / 5` (against base 1). Experts move between CPU and GPU, as before.

**2. Exact reply tokens (`STRATA_EXACT_REPLY_IDS=1`, server only, all models)**

- **Cause:** a model sometimes writes a text with other tokens than the tokenizer picks. The next prompt then no longer matches and the whole reply is read again.
- **Change (`strata_tokenizer.py`, `server.py`):** the server keeps the ids the model wrote and uses them while the text is the same. A changed reply, or a special token quoted as text, falls back to the normal encoding.
- **Qwen4-35B, tool-using chat, `temperature` 1.0:** live build: a 746-token reply with other tokens was read again (761 tokens read). With the switch: a 1,080-token reply of the same kind was reused (13 tokens read). 3 of 59 replies were of this kind.
- **Qwen3.8:** the same test with the switch: 2 of 27 replies were of this kind (1,636 and 1,391 tokens). Both were reused, the next turns read 17 tokens each. No run without the switch for this test.
- **Pictures (4-turn chat, right answers in every turn):** follow-up turns read 9–12 new tokens on NemoChonk and 18–21 on Qwen3.8.

**3. More parked chats on both Qwen models (existing upstream flags, no code): `--conversation-cache-slots 16 --prompt-cache 12 --prompt-cache-spread`**

- **Cause:** the default keeps 4 parked chats, whatever RAM is free. Eight chats taking turns push each other out, so every turn was read from the start.
- **Eight chats of 5K–8K tokens, one run per arm:**

| Phase | Qwen4 tokens read, default → flags | Time | Qwen3.8 tokens read, default → flags | Time |
| --- | --- | --- | --- | --- |
| Taking turns | 120,496 → 9,644 | 38.9 → 14.7 s | 96,808 → 9,648 | 102.9 → 28.9 s |
| One growing | 26,550 → 15,611 | 14.2 → 12.1 s | 24,883 → 15,611 | 35.4 → 22.0 s |
| History changed 3 steps back | 3,955 → 4,005 | 2.3 → 2.3 s | 3,999 → 3,814 | 6.1 → 6.3 s |
| History changed 7 steps back | 10,351 → 8,368 | 3.4 → 3.2 s | 15,257 → 8,013 | 10.6 → 7.4 s |

  - Evictions `15 → 0` on both. Mean GPU 0 expert hit on Qwen3.8 `62.4 → 69.6%` (fewer long prompts pushing experts out), Qwen4 `99.6%` in both. Write tok/s: Qwen4 `137.2 → 148.7`, Qwen3.8 `48.5 → 48.1`.
  - RAM: Qwen3.8 parked `2.5 → 5.1 GiB`, with 14.5 GiB still available at the lowest point seen. It only helps when more than 4 chats take turns on one loaded model.

**4. What is left**

- **Qwen3.8 experts:** no change made. 6,952 of 24,576 experts fit on the two cards, and the replay above found the learned placement within about 2% of the best static one. Only more VRAM would raise it much.
- **First message after a load:** in the live `llama-swap` log, 1.22 of 2.43 million newly read NemoChonk tokens (912 of 1,958 s). Chats are not kept over an unload on purpose, so this stays.
- **Validation:** `nc_unit_test` ALL PASS with the new `test_expert_plan`; `check_no_ggml.py --sources` 0 problems; `check_no_mmq.py` CLEAN on `strata-nemochonk`; new tests in `test_prompt_encoder.py` and `test_server.py` pass. All `serve` tests, and the 85 `tools` and terminal test files that use the server or the tokenizer, were run on Windows (Python 3.12): every failure is also on the last commit or a Windows file lock that passed on a second run. The docs check fails on 2 items (capabilities page, fork switches missing in the settings register), both older than this change. Config snapshot, 80 tests in parts: 67 pass, 2 need the `textual` package (the same on the last commit), 11 drafter-setup tests did not finish in 9 minutes each.
- **Not run:** a load through `llama-swap`, `tools/check` as a whole, HIP, SYCL and Metal builds.
- **Deployed:** 2026-12-25, on all 3 live models: the tested NemoChonk engine, `server.py`, `strata_tokenizer.py`, `STRATA_EXACT_REPLY_IDS=1` in all 3 configs, `STRATA_NC_EXPERT_PLAN=1` for NemoChonk, the chat slot flags for both Qwen models. Checked by starting each live config once on a spare port (copied profiles, normal card order): a 4-turn picture chat gave right answers and follow-ups read 9–21 new tokens.

## 2026-12-26 — Upstream `v0.2.44` Merge (`464a7bde8`, engine `0.1.96`): Old vs New on the Rig

- **What came in:** 48 commits, 256 files (`0.2.43` and `0.2.44`): the Hy4.1-Flash GGUF engine for all 4 vendors, NemoChonk work in upstream's separate `ncx` / `ncsy` / Metal engines, new download pins.
- **Conflicts:** none. 4 files changed on both sides (`AGENTS.md`, `README.md`, `frontend.py`, `server.py`); every fork line in them is unchanged after the merge.
- **Overlap check:** upstream did not touch the shared Qwen engine code or `nc_engine.cu` / `nc_kernels.cu`; for the 3 live engines only the version line differs. Upstream's new exact parallel Top-K (`ncx_topk_par.cuh`) does the same job as the fork's `k_dsa_*11_batched`, but in the `ncx` engine, so both stay. No duplicate functions, nothing removed.
- **Setup:** 2× RTX 2080 Ti 22 GB (`sm_75`, NVLink), Xeon E5-2696 v3. Old = the live `0.1.94` build, new = the merged tree in its own folder with the same CMake options. Live Runner flags, adaptation frozen as in section 4 of the test guide, copies of the learned profiles. One run per build, not ABBA, because no engine code changed.
- **1. Qwen3.8-Flash Q8_0: token parity `True` on all 5 prompts.** Write tok/s, old / new: `greedy_code 38.1 / 38.2`, `samp_reason 32.6 / 32.8`, `samp_code 34.9 / 35.1`, 16K `44.0 / 44.1`. 16K read `1,318 / 1,318`. Ready in `127 / 123 s`.
- **2. Qwen4-35B Q8_0 (`--layer-split 21`): token parity `True` on all 5 prompts.** Write tok/s: `greedy_code 148.6 / 149.1`, `samp_reason 168.0 / 167.9`, `samp_code 148.2 / 147.8`, 16K `123.7 / 123.7`. 16K read `4,435 / 4,454`. Ready in `51 / 46 s`.
- **3. NemoChonk-Nano-95B, fixed `T=1`:** write tok/s `greedy_code 72.2 / 72.6`, `greedy_prose 73.0 / 72.8`, 16K `72.8 / 72.6`, 67K `70.8 / 70.6`. Read 16K `1,767 / 1,767`, 67K `1,656 / 1,646`. The text differs after 29 to 132 tokens on 3 of 4 prompts, as it does between two runs of one build; `nc_unit_test` covers the kernels.
- **Live-settings check on the new build (all 3 models, `STRATA_GPU_FLIP=1`, card order came out `0,1` each time):** chat, 16K prompt with a follow-up, a follow-up on the model's own reply (10 / 18 / 19 new tokens read for NemoChonk / Qwen4 / Qwen3.8), a picture, a 4-frame video, a tool call and a 60-token thinking limit at `temperature` 0 and 1.0 all worked.
- **Validation:** `nc_unit_test` ALL PASS, `suffix_drafter_test`, `nv_defaults_test`, `adapt_shift_test`, `gr_parity`, `native_multi_parity` pass; `check_no_ggml.py --sources` 0 problems; `check_no_mmq.py` CLEAN on all 3 binaries.
- **Python tests (Windows, Python 3.12, `serve`, `tests/terminal`, `tools`):** about 12,000 pass. Every failure was rerun on the merged tree, the last commit and plain upstream. One is from the fork and older than this merge (`serve/video.py` is not on the test's list of files that may use the network). The others fail on plain upstream too, or passed on the rerun. The docs check fails on the same 2 items as before.
- **Not run:** HIP, SYCL and Metal builds, the test files that need the `textual` package, the config snapshot, the app's own tests, the swapped card order, a load through `llama-swap`.
- **Deployed:** 2026-12-26, all 3 live Runner configs and start scripts point at `source-0244` (`0.1.96`); only the 9 path lines changed from `.bak-0242`.
