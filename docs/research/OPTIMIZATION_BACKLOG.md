# Ranked Optimization Backlog — Phase 5G

**Status:** ranking after the static source audit. Every entry is HYPOTHESIS until measured;
no throughput projections are made by multiplying unrelated kernel speedups. Estimates use
Amdahl-style reasoning against the reference run's measured latency budget, with assumptions
stated explicitly.

## Reference latency budget (VERIFIED from the archived long-coding log)

Per round (T=3 window, MTP K2/spec 3, no suffix):

| Component | ms/round | Share of round |
|---|---:|---:|
| Wait for rings (GPU window execution + doorbell cadence) | 7.871 | 79.3% |
| MTP drafting | 1.724 | 17.4% |
| CPU pool (expert misses) | 0.266 | 2.7% |
| Host staging/PLE | 0.031 | 0.3% |
| Commit | 0.031 | 0.3% |
| Residual inter-round host work (derived) | ~0.8 | ~8% of total round |
| **Total round** | **~9.92** | 100% |

Tokens/round: 2.65. Decode: 246.89 tok/s. Target: 300 tok/s (+21.5%).

**Amdahl constraint:** eliminating a component entirely yields at most its share of the round.
Reaching 300 tok/s requires reducing total round time by ~17.7% (from 9.92 to ~8.16 ms at
constant tokens/round) OR increasing tokens/round by ~21.5% at constant round time, or a
combination. No single switch in the ablation matrix is documented upstream as worth more than
a few percent; the target therefore requires either several simultaneous wins or a structural
change (e.g. engaging the all-resident zero-doorbell graph, or raising draft acceptance).

## Ranking criteria

1. Measured relevance to the actual runtime (is the path hot in the reference log?)
2. Potential critical-path impact (share of the 7.871 ms wait-for-rings span)
3. Existing upstream implementation quality (already optimized vs known gap)
4. Hardware compatibility (SM86-safe)
5. Numerical risk (bit-exact vs rounding-level vs behavioral)
6. Engineering complexity and dependencies
7. Ease of isolated benchmarking (single switch? harness exists?)

## Ranked candidates

### R1 — Verify-window GPU stage decomposition and targeted fusion (wait-for-rings)

- **Category:** CUDA Graph scheduling / MoE fusion / persistent execution investigation.
- **Why first:** 79.3% of round time is inside wait-for-rings. Until the span is decomposed
  (Phase 5D/5E plan), every other ranking is guesswork. The engine already ships
  `STRATA_VERIFY_PROFILE`, `STRATA_VERIFY_TRACE`, `STRATA_LAUNCH_PROBE` for this.
- **Upstream quality:** high — the window graph is mature, SM86-tuned, with per-layer doorbells.
- **Risk/complexity:** measurement-only first; any kernel change is medium-high complexity.
- **Benchmark ease:** excellent — existing scripts + ablation matrix.
- **Expected impact:** unknown until measured; this is the information-gathering step that
  makes all later estimates real. **HYPOTHESIS.**

### R2 — All-resident zero-doorbell graph experiment

- **Category:** CUDA Graph scheduling / expert residency.
- **Rationale (VERIFIED source, HYPOTHESIS impact):** Strata supports a zero-doorbell graph when
  every layer's experts are resident (`verify.cpp:1494-1506,1558-1560`); the reference run is at
  9622/10240 with ~618 pairs off-GPU, so it never engages. If doorbell cadence contributes
  measurably to the 7.871 ms span (R1 will tell), shrinking the working set or raising residency
  could remove host participation per layer — the same architectural win qwengine's design
  embodies (Q1 in the candidate inventory).
- **Risk:** low numerical risk (same kernels, different scheduling); behavioral risk if reduced
  context changes output. Complexity: low-medium (configuration + measurement, no new kernels).
- **Benchmark ease:** excellent — engine flag `STRATA_VERIFY_ALL_RESIDENT` plus existing harness.

### R3 — Draft-quality improvement (MTP depth/acceptance)

- **Category:** MTP drafting / speculative verification.
- **Rationale (VERIFIED baseline):** 2.65 tokens/round at 82.5% acceptance. Raising tokens/round
  is an orthogonal lever to round-time reduction: +21.5% tokens/round alone reaches 300 tok/s at
  constant round time. K3-K5 were tested in Phase 3 and did not help; the remaining levers are
  draft confidence thresholds, suffix/MTP mixing (best measured hybrid was 248.48), and future
  DFlash2 comparison (Q3).
- **Risk:** behavioral (output changes); no kernel work required for threshold sweeps.
- **Benchmark ease:** excellent — CLI flags only.

### R4 — Fused expert path ablation-guided tuning (GU_SWIGLU / EXP_MODE / LFUSE)

- **Category:** MoE fusion.
- **Rationale:** these switches execute every decode round and are already in the binary; their
  individual contribution on THIS hardware/workload is unmeasured (upstream deltas were on
  A4000/3060). The ablation matrix quantifies them; if one regresses on the 3090, disabling it
  is a free win; if all contribute, the fusion stack is validated and R1 focuses elsewhere.
- **Risk:** low (bit-exact or rounding-level per upstream notes); complexity: trivial (env vars).
- **Benchmark ease:** excellent — `run-ablation.ps1 -Tiers 1`.
### R6 — Native quantized GEMV/MMVQ replacement (Inferion kernel lab)

- **Category:** Native quantized GEMV/MMVQ.
- **Rationale:** the production engine already uses SM86-measured MMVQ IL tables; the Inferion
  lab kernels are slower research artifacts (FP16 warp kernel hits 91% of peak BW on one shape,
  quantized variants far below). Replacing upstream kernels with lab kernels is NOT supported by
  any current evidence and would violate upstream-first governance unless profiling shows a
  specific gap. **Deprioritized deliberately.**
- **Risk:** high numerical risk; complexity: high; benchmark ease: poor (integration required).

### R7 — Output head optimization

- **Category:** Output head.
- **Rationale:** the native Q6_K head (417 MB) runs once per window inside the span; its share
  is unknown. Vocab 248320 × 8192 is large but it is one projection per round, not per layer.
  Only pursue if R1 shows the head stage significant in `profile_by_t_report`.
- **Risk/complexity:** medium; benchmark ease: poor without a harness.

### R8 — Reduced CPU synchronization / persistent execution

- **Category:** Reduced CPU synchronization / persistent execution.
- **Rationale:** the host spin-waits per layer; persistent kernels or fully device-driven
  scheduling could remove residual host latency. However the doorbell design already minimizes
  host work (pool is 2.7%), and R2 addresses the structural version. Only pursue after R1/R2.
- **Risk:** high complexity; SM86 has no PDL, limiting overlap techniques.

### R9 — Improved weight layout

- **Category:** Improved weight layout.
- **Rationale:** EXP_MODE=8 is already the tuned grouped layout; qwengine's NVFP4 layouts are
  Blackwell-bound. No SM86-specific layout gap is identified by any current evidence.
  **Deprioritized.**

### R10 — Heterogeneous multi-GPU

- **Category:** (future Phase 8).
- **Rationale:** see `HETEROGENEOUS_GPU_ARCHITECTURE.md`. Gated behind single-GPU profiling and
  ablation completion plus topology measurement. Not a Phase 5/6 lever.

## Explicit non-multiplication statement

The upstream documentation's per-switch deltas (e.g. GU_SWIGLU -0.8/-1.4%, QSA_ROWS -33% on one
kernel at T=4) must NOT be multiplied to estimate total inference speed. Each delta applies to a
different base (whole-decode vs one kernel call at one window width). The only valid estimation
method for this project is: measure the component's share of the round (R1), apply the measured
component-level improvement, and re-measure end-to-end. All impact statements above are
HYPOTHESIS until that loop completes.

## Recommended execution order for the maintainer

1. `detect-profiling-tools.ps1` (CPU-only, any time).
2. `run-baseline-profile.ps1 -Nsys -MaxNew 2048` (R1 data).
3. Baseline runs with `STRATA_VERIFY_PROFILE=1 STRATA_SPEC_T_CYCLE=1` and
   `STRATA_VERIFY_TRACE=1` (short MaxNew) — R1 decomposition.
4. `run-ablation.ps1 -Tiers 1` then `-Tiers 2` (R4, R5 quantification).
5. All-resident experiment (R2) once residency configuration is understood.
6. Draft threshold sweep (R3) with the existing short-coding harness.
7. Only then revisit R6-R9 with measured evidence.

### R5 — QSA / GDN kernel-path switches (QSA_ROWS, ATTN_DAILY, SIDE_MIXER, GR_UP75)

- **Category:** GDN and QSA fusion / hyper-connection projections.
- **Rationale:** 10 QSA + 30 GDN layers run inside the window; upstream measurements show
  QSA_ROWS -33% at T=4 on RTX 3060 (SM86) for block_scores specifically. Whether block_scores is
  a meaningful fraction of the 7.871 ms span is unknown (R1 answers this). SIDE_MIXER changes
  graph branch structure and is bit-exact per upstream notes.
- **Risk:** low-medium; complexity: trivial for switches, high for new kernels.
- **Benchmark ease:** excellent.