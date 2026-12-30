# Wait-for-Rings Latency Analysis — Phase 5E

**Status:** Static control-flow trace of the pinned Strata source (VERIFIED citations) plus
archived-log evidence. No GPU profiling has been performed; the decomposition plan below is
what would produce measured numbers.
**Reference run:** `mtp-spec3-no-suffix-2026-12-08T12-55-10` — 3093 rounds, wait-for-rings
7.871 ms/round, pool 0.266, host 0.031, commit 0.031 ms/round; MTP drafting 1.724 ms/round;
2.65 tokens/round; decode 246.89 tok/s.

## 1. What the timer measures — exact source trace

All paths relative to `Strata/engine/`.

### 1.1 Where timing starts and stops

The printed line comes from `src/program/generate.cpp:26207-26212`:
`ver.ms_wait / rounds`, `ver.ms_pool / rounds`, `ver.ms_host / rounds`, `ver.ms_commit / rounds`.

The accumulators live in `include/strata/core/verify.hpp:505` and are filled inside
`Verifier::run()` (`src/core/verify.cpp:4454`), the per-window verify loop:

1. **Window setup (counted as `ms_host`, not wait):** input staging, PLE row prefetch issue,
   graph launch (`cudaGraphLaunch(exec_t, cs_)` at `verify.cpp:4408` in prelaunch, or inline at
   ~4646). `ms_host += ms_since(t0)` at `verify.cpp:4590`.
2. **Per-layer doorbell loop** (`verify.cpp:4718-4855`, `steps = n_layers * G`): for each step k:
   - `a = Clock::now()` — **wait timing starts** (`verify.cpp:4726`).
   - Spin on the mapped-memory doorbell `while (*seq < want)` with `strata_cpu_pause()`
     (`verify.cpp:4741-4743`). Every 1024 spins a `cudaStreamQuery(cs_)` flush detects a dead
     graph (`verify.cpp:4745-4758`); 20 s timeout with republish grace (#5718, `verify.cpp:4760-4790`).
   - `b = Clock::now()` after `strata_load_fence()` — **wait timing stops** (`verify.cpp:4793-4794`).
   - `ms_wait += (b - a)` (`verify.cpp:4853`).
   - Then the CPU serves this layer's expert misses via the pool callback (`verify.cpp:4811-4813`),
     PLE gather at k==0 (`verify.cpp:4842-4848`, counted as `ms_host`), flags raised;
     `ms_pool += ms_since(b)` (`verify.cpp:4854`).

So **wait-for-rings is host wall-clock time spent spinning on a mapped-memory flag while the
GPU executes the captured window graph**. It is not a CUDA kernel measurement and contains no
CPU expert work (that is `ms_pool`, separately 0.266 ms/round).

### 1.2 What is inside the span

While the host spins, the GPU runs the whole captured verify-window graph for this round:
40 layers of HC read (staged), GDN/QSA mixers, router, routed experts (mode-8 grouped native
kernels), shared expert, combine, plus the Q6_K output head for the window's last row and the
commit-related kernels queued on `cs_`. Interleave branches from SIDE_MIXER=2 run mixer
input-only work on graph branches beside the main chain (`verify.cpp:287`, `verify.hpp:773-777`).

### 1.3 Timer additivity (VERIFIED from accumulation sites)

| Timer | Accumulation sites | Additive with wait? |
|---|---|---|
| `ms_wait` | `verify.cpp:4853` (run loop), `:6309` (batch loop), `:6918` (pipelined) | Baseline |
| `ms_pool` | `verify.cpp:4854`, `:6310`, `:6947` — measured **after** b, i.e. after the wait ends | No overlap with wait; additive |
| `ms_host` | staging `:4590`, PLE gathers `:4570/4579/4711/4847`, prelaunch `:4401` — host work before/between waits | Partially overlapping with GPU execution but not with the spin spans themselves; additive to wait in wall-clock terms only if summed carefully |
| `ms_commit` | `verify.cpp:5364`, `:6375`, `:7025` — commit graph launch + optional sync | Additive |
| MTP drafting | measured in the drafter (`generate.cpp` mtp line), on its own stream between rounds | **Overlaps nothing in the window loop but is sequential per round**: total round time ≈ wait + pool + host + commit + drafting |

Reference arithmetic check (VERIFIED against the log): 7.871 + 0.266 + 0.031 + 0.031 + 1.724
= 9.923 ms/round; 8192 tokens / 3093 rounds = 2.649 tokens/round; 2.649 / 9.923 ms = 267 tok/s
vs measured 246.89 — the residual (~8%) is inter-round host work (proposal bookkeeping, token
emission, adapt-thread joins at `generate.cpp:26100-26160`) not covered by the four window
timers. **Do not treat the four timers as the whole round.**

### 1.4 What wait-for-rings is NOT

- Not CPU expert computation (that is pool; ~3% of the span sum).
- Not PLE I/O (gather_batch is host-timed into ms_host; direct-I/O reads overlap GPU execution).
- Not graph launch overhead alone (launch happens before the first spin; `STRATA_LAUNCH_PROBE`
  exists to measure it — `verify.cpp:4581-4620`).
- Not a single kernel: it is the sum of 40 layer-gated GPU segments plus any GPU idle gaps
  between them (e.g. waiting for CPU-published expert plans via flagA/flagB doorbells,
  `verify.cpp:4828-4837`).

> **Correction (2026-12-09, end-of-day consolidation):** Aggregate CUDA kernel durations and
> host wait times are **not automatically removable critical-path latency**. Kernel durations
> aggregated from a profiler timeline overlap each other and overlap host-side work; summing
> them overstates the span. The additivity claim in §1.3 holds only for the four *window*
> timers measured at their accumulation sites, and §1.3 already warns that they are not the
> whole round. No claim of the form "removing X saves N ms/round" may be made from aggregated
> kernel times alone.
## 2. Candidate components inside the 7.871 ms (HYPOTHESIS until profiled)

| Component | Evidence it exists | How to isolate |
|---|---|---|
| GPU expert compute (320 expert pairs/round across 40 layers, top-8) | mode-8 kernels run every round; GU_SWIGLU fusion active | Nsight Systems kernel timeline; ablation STRATA_EXP_MODE=0 / GU_SWIGLU=0 |
| Dense projections (HC read, GDN/QSA QKV+out, router, head) | staged HC read log line; native Q6_K head log line | Nsight kernel aggregation by name |
| Per-layer doorbell cadence gaps (GPU waits for CPU plan publish) | flagA/flagB protocol at `verify.cpp:4806-4837`; VERIFY_DEVICE_HITS moves planning on-device | Compare with STRATA_VERIFY_DEVICE_HITS=0 (expect worse) and all-resident graph (zero-doorbell, currently not engaged) |
| Graph launch + WDDM submission latency | `cudaGraphLaunch` per round; Windows WDDM reserve line in log | STRATA_LAUNCH_PROBE=1 first-12-window probe output |
| Inter-stream dependencies (copy stream, PLE copy stream) | PLE_COPY_STREAM switch; `copy_` stream syncs at `verify.cpp:4866-4869` | Nsight stream view |
| Adaptive tier copies landing | ADAPT_LAG=2 gate before launch (`verify.cpp:4594-4596,4404-4406`) | ablating ADAPT_LAG changes determinism; observe via tier-swap line timing |

## 3. Existing instrumentation (no code changes required for round 1)

The engine already ships the needed decomposition hooks; all are off by default and preserve
numerical behavior:

| Hook | What it gives | Cost |
|---|---|---|
| `STRATA_VERIFY_PROFILE=1` (+`STRATA_SPEC_T_CYCLE`) | Per-window-width GPU stage times via device stamps (`verify.cpp:1370`, `profile_by_t_report` at `:3759`, kProfPer=34 stamps/layer) | Device stamp reads; bench-only per source comments |
| `STRATA_VERIFY_TRACE=1` | Host+GPU handshake breadcrumb ring (#649): WINDOW, LAUNCHED, RANG, SERVED events with microsecond timestamps (`verify.cpp:361,651,1353`) | Ring buffer writes; diagnostic mode |
| `STRATA_LAUNCH_PROBE=1` | First 12 windows: launch-call duration, whether a layer rang before the call returned, free VRAM at launch (`verify.cpp:4581-4620`) | Bounded to 12 windows |
| `STRATA_ROUTE_STATS` | Routed experts per window width (`generate.cpp:26199-26200`) | Counters only |
| Nsight Systems capture | Full timeline: kernel durations, gaps, stream concurrency, graph node execution | Profiler overhead; use short MaxNew |

**Decision (VERIFIED against mission constraints):** no new instrumentation code is added in
Phase 5. The existing hooks plus Nsight cover the decomposition; adding NVTX/CUDA-event
instrumentation to the pinned upstream tree would violate the unmodified-build provenance and
is unnecessary for round 1. If a later phase needs finer granularity, the correct place is an
Inferion-side instrumented build in a separate build directory (per mission §6), not edits to
the pinned tree.

## 4. Profiling plan to decompose the span (maintainer execution)

1. **Baseline + trace correlation** (`run-baseline-profile.ps1 -Nsys`, MaxNew 512-2048):
   align engine timing lines with the nsys timeline; extract per-round GPU busy vs idle inside
   the window span using `extract-profile-results.ps1` kernel aggregation.
2. **Stage split** (`STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=1` baseline run): per-T stage
   times identify whether expert, dense or head stages dominate; compare T=3 windows vs T=1.
3. **Doorbell cadence** (`STRATA_VERIFY_TRACE=1`, short run): RANG event spacing shows whether
   layers arrive evenly (GPU-bound) or in bursts with gaps (host/plan-bound).
4. **Launch overhead** (`STRATA_LAUNCH_PROBE=1`): quantifies cudaGraphLaunch + first-ring latency.
5. **Targeted ncu** (`run-ncu-profile.ps1` after step 1 identifies kernel names): roofline for
   the top expert and dense kernels; confirms memory-bound vs compute-bound (feeds the
   tensor-core hypothesis H-A3-1).
6. **Ablation cross-check** (`run-ablation.ps1 -Tiers 1,2`): each switch's tok/s delta bounds
   its contribution to the span from the other side.

Expected outputs: `benchmarks/results/profiling/<run>/` directories with engine.log,
engine-metrics.json, nsys traces/stats, run-metadata.json; aggregated via
`extract-profile-results.ps1 -OutputJson`.

## 5. Answers to the Phase 5E questions

- **Where timing starts/stops:** per layer-step, around the mapped-flag spin
  (`verify.cpp:4726` → `:4794`, accumulated `:4853`). VERIFIED.
- **CPU waiting:** the entire span is CPU spinning (`strata_cpu_pause` loop). VERIFIED.
- **CUDA event waiting:** none inside the span; only periodic `cudaStreamQuery` health flushes
  every ~2 ms (`verify.cpp:4745-4751`). VERIFIED.
- **GPU execution:** the captured window graph for all 40 layers runs concurrently with the
  spin. VERIFIED (graph launch precedes the loop; doorbells are rung by the graph).
- **CUDA Graph launches:** one per round (plus commit graph, timed separately as ms_commit).
  VERIFIED (`verify.cpp:4408/4646`, `:5336`).
- **Inter-stream dependencies:** copy stream and PLE copy stream exist; syncs occur at window
  end (`verify.cpp:4865-4869`) and inside PLE paths. VERIFIED structure; impact pending profile.
- **Synchronization:** mapped-memory doorbells (seq/flagA/flagB), atomic fences, WDDM flush
  queries. VERIFIED.
- **Expert computation:** CPU misses only in ms_pool (0.266); GPU experts inside the span.
  VERIFIED split.
- **Dense projections / memory transfers:** inside the span on GPU; PLE host gathers in ms_host.
  VERIFIED placement.
- **Potential idle gaps:** possible at plan-publish boundaries; STRATA_VERIFY_TRACE spacing
  will show them. HYPOTHESIS pending measurement.
- **Overlapping categories:** the four window timers are sequential per round; MTP drafting is
  sequential between rounds; ~8% of round time is outside all five timers (arithmetic above).
  VERIFIED arithmetic from the reference log.