# Sprint 02 — Candidate Gate Evaluation

**Status:** Complete systematic evaluation of six candidates against mandatory gates.

> **Correction pass (2026-12-09, end-of-day consolidation).** Several claims in this report
> were later found to be overstated. They are corrected inline and summarised in
> [Corrections](#corrections-2026-12-09). The gate verdicts are unchanged; the wording is not.

## Executive Summary

**All six candidates fail at least one mandatory gate in their current state.**

The production baseline runs at 9508/10240 expert slots resident (92.85%), leaving 732 expert
pairs that are not resident. This prevents the all-resident zero-doorbell graph from engaging,
which was the most promising optimization candidate.

> **Correction:** "732 expert pairs requiring CPU/PCIe execution per round" is wrong. A missing
> cache slot is a *residency* fact, not a count of per-round CPU expert executions. The engine
> reports CPU expert load separately, as `CPU experts <distinct> / <routed> per layer`, and at
> the 2026-12-09 baseline that figure was a small fraction per layer — not 732 per round.

> **Correction:** Cache occupancy is not a routing-weighted hit rate. `9508/10240` slots resident
> says nothing about what fraction of *routed* expert rows hit the cache, because slots are not
> weighted by routing frequency. No hit-rate claim may be derived from slot counts.

No optimization can be delivered under the acceptance criteria without either:
1. **Configuration change** that forces full residency (risky VRAM behavior)
2. **New kernel implementation** that is out of scope for this sprint
3. **Maintainer decision** to proceed with a lower-confidence experimental path

---

## Candidate-by-Candidate Gate Analysis

### Candidate 1: Fully Resident CUDA Graph Execution (STRATA_VERIFY_ALL_RESIDENT)

| Gate | Status | Evidence |
|---|---|---|
| **Production Path** | ✅ PASS | `verify.cpp:1494-1506,1558-1560` — compiled into production, flag checked at runtime |
| **Novelty** | ❌ FAIL | Feature already implemented and **enabled by default** (`v_ar == nullptr || atoi(v_ar) != 0` at line 1496). Production runs without `STRATA_VERIFY_ALL_RESIDENT=0`. |
| **Compatibility** | ✅ PASS | SM86 supported, no architecture-specific code |
| **Correctness** | ✅ PASS | Same kernels, different scheduling; numerical risk documented as low |
| **Performance** | ❌ FAIL | **Cannot engage in production configuration.** Production runs at 9508/10240 slots (732 experts not resident). The residency check at lines 1498-1505 iterates all (layer, expert) pairs and sets `all_resident_ = false` if any pair has `h_res[l * n_expert + e] < 0`. **VERIFIED:** Baseline log shows "732 of 10240 experts are not on it" and "9508 resident experts" — the all-resident graph is declined, and production runs the doorbell graph. |

**Decisive Evidence:**
- Baseline log: `strata verify: window up to 3 tokens, 41.5 MiB of device buffers` — **no** "(100% VRAM resident: zero-doorbell graph)" suffix
- Code at `verify.cpp:1507-1508`: logs "all-resident graph selected" only when `all_ok == true`; production logs "declined" instead
- 732 expert pairs require CPU/PCIe, preventing residency

---

### Candidate 2: Verification Scheduling, Mapped-Memory Doorbells, Host/Device Synchronization

| Gate | Status | Evidence |
|---|---|---|
| **Production Path** | ✅ PASS | `verify.cpp` is the core production path; 79.3% of round time |
| **Novelty** | ⚠️ UNCLEAR | Would require identifying a specific suboptimization vs upstream's mature implementation |
| **Compatibility** | ✅ PASS | SM86 supported |
| **Correctness** | ⚠️ UNCLEAR | Doorbell design is critical for correctness; changes risk expert state consistency |
| **Performance** | ⚠️ UNCLEAR | **No specific optimization identified.** The 7.871 ms wait-for-rings span is already optimized with per-layer doorbells. Would require Phase 5D/5E decomposition to identify a concrete target. |

**Decisive Evidence:**
- `OPTIMIZATION_BACKLOG.md:43-53` (R1) classifies this as "measurement-only first" and acknowledges "unknown until measured"
- Upstream implementation is documented as "mature, SM86-tuned, with per-layer doorbells"
- No specific latency reduction mechanism identified without profiling decomposition

**Conclusion:** **REJECTED** — fails Novelty Gate (no specific new optimization identified) and Performance Gate (impact is speculative, not measurable without prior profiling work).

---

### Candidate 3: Fused MoE Expert Execution

| Gate | Status | Evidence |
|---|---|---|
| **Production Path** | ✅ PASS | `native_moe.hpp`, `expert.hpp` — fused paths already in production |
| **Novelty** | ❌ FAIL | Fused expert execution already implemented: `STRATA_OWN_CPU_QUANT`, `STRATA_NATIVE_EXPERTS`, `fused_gr.hpp`, expert grouping at `mtp.cpp:586-591` |
| **Compatibility** | ✅ PASS | SM86 supported |
| **Correctness** | ⚠️ UNCLEAR | Multiple fusion levels (GU_SWIGLU, EXP_MODE, LFUSE) with complex interactions |
| **Performance** | ⚠️ UNCLEAR | Upstream ablation matrix exists but no SM86-specific measurement. `OPTIMIZATION_BACKLOG.md:79-86` (R4) lists this as "unmeasured on THIS hardware/workload" |
---

### Candidate 4: Serial MTP Chain Execution (chain_launch, chain_extend)

| Gate | Status | Evidence |
|---|---|---|
| **Production Path** | ✅ PASS | `mtp.cpp` — draft chain execution |
| **Novelty** | ⚠️ UNCLEAR | Chain already pipelined via `prepare_chain` (`mtp.cpp:2098`), pre-captures `T = 1..max_t_` |
| **Compatibility** | ✅ PASS | SM86 supported |
| **Correctness** | ⚠️ UNCLEAR | Chain steps are dependent; changes risk K/V consistency |
| **Performance** | ⚠️ UNCLEAR | 1.731 ms/round for 2.65 tokens/round. `SPRINT01B` attributes this to the **serial chain steps**. |

> **Correction:** The measured 1.731 ms/round is an *observed* figure, **not a theoretical lower
> bound** on MTP drafting cost. It was measured with a specific window width, expert cache size
> and generated token sequence, and it includes per-round host overhead. Calling it a floor
> overstates the evidence: a faster implementation has not been ruled out by this measurement.
> What *is* supported is the weaker claim that the cost is dominated by dependent chain steps.

**Decisive Evidence:**
- `SPRINT01B_PRODUCTION_TAIL_REFRESH.md:76-78`: "The 1.731 ms/round... is dominated by the serial chain steps, each a dependent graph launch with its own 512-expert read. That cost is inherent to autoregressive drafting."
- Chain already pre-captured and pipelined; no specific inefficiency identified
- Drafting is bounded by `max_steps = min(max_t_ - 1, max_drafts_, max_cells - (p + a))` at line 1902

**Conclusion:** **REJECTED** — fails the Performance Gate on available evidence (no identified
implementation gap; the cost is attributed to dependent chain steps) and lacks Novelty (already
pipelined). The rejection rests on the absence of an identified target, **not** on a proven lower
bound. See the correction above.

---

### Candidate 5: Dense Q8 Projection Optimization

| Gate | Status | Evidence |
|---|---|---|
| **Production Path** | ✅ PASS | `mtp.cpp:276-286`, `native_q8_0_sm60_*` kernels |
| **Novelty** | ⚠️ UNCLEAR | Q8 optimizations exist: `STRATA_MTP_Q8_SM60` flag (`mtp.cpp:110-116`), Pascal GEMV path |
| **Compatibility** | ✅ PASS | SM86 supported, SM60 backward-compat path exists |
| **Correctness** | ✅ PASS | Rounding differences documented; "the drafts differ in rounding only: the replies do not depend on the drafts" |
| **Performance** | ⚠️ UNCLEAR | No evidence of a specific dense Q8 bottleneck in MTP. The 111 MiB dense blob is read once per round, not per layer. |

**Decisive Evidence:**
- `STRATA_MTP_Q8_SM60` already provides opt-in Q8 optimization (`mtp.cpp:494-510`)
- No profiling evidence that dense Q8 projections are a critical path bottleneck
- MTP VRAM footprint is 536 MiB total (state.json), with experts dominating

**Conclusion:** **REJECTED** — lacks Performance Gate evidence (no identified bottleneck) and Novelty is unclear (optimization already exists as an option).

---

### Candidate 6: Adaptive Speculative Width and Verification Scheduling

| Gate | Status | Evidence |
|---|---|---|
| **Production Path** | ✅ PASS | Speculation window controlled at runtime |
| **Novelty** | ⚠️ UNCLEAR | `drafting.py:319-323` implements adaptive `CONF_STEPS` based on expert cache slots |
| **Compatibility** | ✅ PASS | SM86 supported |
| **Correctness** | ✅ PASS | Behavioral tuning, no numerical risk |
| **Performance** | ⚠️ UNCLEAR | Baseline already at `--spec 3` with 82.7% acceptance. Raising window increases per-round cost. Lowering window reduces tokens/round. |

**Decisive Evidence:**
- `drafting.py:310-323` documents adaptive width based on VRAM/cache configuration
- Current production uses `--spec 3` (state.json line 47)
---

## Root Cause: Expert Residency Constraint

The fundamental blocker for Candidate 1 (the most promising path) is:

**Production Configuration:**
- Total expert pairs: 10240
- Expert cache slots: 9508 (reduced from 9842 by VRAM safety policy)
- Non-resident experts: 732 (7.15% of total)

**All-Resident Requirement:**
```cpp
// verify.cpp:1498-1505
for (int64_t l = lb_; l < le_ && all_ok; ++l) {
    for (int64_t e = 0; e < g.n_expert; ++e) {
        if (hits.h_res[l * g.n_expert + e] < 0) {
            all_ok = false;  // Any non-resident expert disables all-resident graph
            break;
        }
    }
}
```

**Why 732 Experts Are Not Resident:**
1. **VRAM Safety Margin:** 1280 MiB reserved for WDDM paging prevention
2. **Post-Cache Allocation:** 192 MiB reserved for buffers allocated after expert cache
3. **Draft Head Overhead:** 2 MiB for draft head structure
4. **MTP Private State:** ~536 MiB total for MTP layer

**How the reserve is changed — verified 2026-12-09:**
- `STRATA_WDDM_VRAM_FLOOR=<N>` sets a **floor** on the engine's own reserve policy. It did **not**
  reduce the actual reserve: the run with `STRATA_WDDM_VRAM_FLOOR=1024` still logged
  `keeping 1280 MiB VRAM reserve` and still reserved 1280 MiB.
- `--vram-reserve-mib N` **does** override the default policy. The engine states this explicitly
  in the same log line. It is the only supported way to change the reserve, and any such run must
  be labelled as a non-default configuration.

**Forced Full Residency Would Require:**
- Increasing expert cache from 9508 → 10240 slots (+732 slots × ~1.81 MiB/slot ≈ +1.33 GiB)
- Reducing VRAM reserve or post-cache allocation
- **Risk:** WDDM memory paging to host RAM (defeats optimization purpose)

**Verification:** The baseline log explicitly shows the engine's auto-policy reduced cache size for safety, not a misconfiguration.

---

## Conclusion and Recommendations

### Sprint 02 Outcome: **BLOCKED**

No candidate passes all mandatory gates with current evidence. The most promising path (Candidate 1: all-resident zero-doorbell graph) is already implemented but cannot engage at the production expert cache size of 9508/10240.

### Required Maintainer Decisions

To proceed with optimization, one of the following must be decided:

**Option A: Accept VRAM Risk for Full Residency**
- Increase expert cache to 10240 slots via `--expert-cache 10240` or manual VRAM budget adjustment
- Monitor for WDDM paging behavior on RTX 3090 24GB
- If stable, benchmark all-resident vs doorbell graph
- **Risk:** Medium-high (paging would negate gains)
- **Effort:** Low (configuration change, no code)

**Option B: Accept Doorbell Graph as Production Baseline**
- Proceed with R1 decomposition (Phase 5D/5E) to identify specific wait-for-rings suboptimizations
- This is a multi-sprint investigation, not a single-sprint deliverable
- **Risk:** Low (measurement-only, no correctness risk)
- **Effort:** High (requires GPU profiling, analysis, iteration)

**Option C: Implement Custom Residency Strategy**
- Investigate partial-residency hybrid graphs (some layers all-resident, others doorbell)
- This requires new kernel/scheduling code
- **Risk:** High (correctness complexity, new failure modes)
- **Effort:** Very high (multi-sprint implementation)

### Recommended Next Action

**Request maintainer decision on Option A** (accept VRAM risk for full residency) as the only path to a production acceleration deliverable within the sprint timeline.

If Option A is approved:
1. Create experimental branch from 1543000
2. Modify expert cache policy to allocate 10240 slots
3. Verify all-resident graph engages (check for "100% VRAM resident: zero-doorbell graph" in logs)
4. Run CPU-only validation
5. Prepare A/B benchmark commands for maintainer GPU execution
6. Monitor VRAM stability closely during benchmarking

If Option A is rejected, Sprint 02 concludes with a blocker report and pivots to Option B (profiling-first approach) in Sprint 03.

---

## Evidence Index

| Claim | Classification | Evidence |
|---|---|---|
| Production runs at 9508/10240 expert slots | **VERIFIED** | `benchmarks/results/profiling/baseline-mtp_2026-12-08T21-59-38/engine.log` and `benchmarks/state.json` |
| All-resident graph requires 100% residency | **VERIFIED** | `verify.cpp:1498-1505` residency check loop |
| 732 experts are not resident | **VERIFIED** | Baseline log: "732 of 10240 experts are not on it" |
| All-resident graph declined in production | **VERIFIED** | Baseline log lacks "(100% VRAM resident: zero-doorbell graph)" suffix |
| Expert cache reduced for VRAM safety | **VERIFIED** | Baseline log: "shrinking the expert cache" and "1280 MiB VRAM reserve" |
| Tail Refresh already implemented | **VERIFIED** | `SPRINT01B_PRODUCTION_TAIL_REFRESH.md` and `mtp.cpp:1897` |
| `STRATA_WDDM_VRAM_FLOOR=1024` does not lower the reserve | **VERIFIED** | 2026-12-09 run B3 kept `keeping 1280 MiB VRAM reserve` |
| `--vram-reserve-mib N` overrides the reserve policy | **VERIFIED** | Engine log line: "explicit --vram-reserve-mib N overrides" |
| Chain steps dominate MTP round cost | **ESTIMATED** | `SPRINT01B:77` analysis of 1.731 ms/round vs 2.65 tokens/round |
| Full residency requires ~1.33 GiB additional VRAM | **ESTIMATED** | Calculated from 732 slots × 1.81 MiB/slot (16.71 GiB / 9508 slots) |
| WDDM paging risk if cache increased | **HYPOTHESIS** | Derived from `engine.log` WDDM reserve policy; not tested |
| Missing slots equal per-round CPU expert executions | **FAILED** | Contradicted by the separate `CPU experts ... per layer` metric |
| Slot occupancy is a routing-weighted hit rate | **FAILED** | Slots are unweighted; no hit rate is derivable |
| 1.731 ms/round is a theoretical lower bound | **FAILED** | Single observed measurement, not a bound |
| Aggregate kernel/host times are removable critical-path latency | **FAILED** | Overlapping and host-side intervals are not additive on the critical path |
| Production catch-up trimming ≡ Q4Lite Tail Refresh | **FAILED** | Different operations; see `SPRINT01B_PRODUCTION_TAIL_REFRESH.md` |
| Full expert residency is achievable and helps | **NOT TESTED** | Never measured with default safeguards |
| Zero-doorbell graph performance | **NOT TESTED** | Graph never activated in any archived log |

---

## Corrections (2026-12-09)

Explicit corrections applied during the end-of-day consolidation. The gate verdicts are unchanged;
the supporting wording was overstated.

| # | Earlier claim | Corrected statement |
|---|---|---|
| 1 | Missing expert-cache slots are equivalent to CPU expert executions per round | They are not. Missing slots are a residency fact. The engine reports CPU expert load separately as `CPU experts <distinct> / <routed> per layer`. |
| 2 | Cache occupancy is a cache hit rate | It is not. Cache occupancy is unweighted slot count; a routing-weighted hit rate was never measured. |
| 3 | MTP's measured 1.731 ms/round is a theoretical lower bound | It is a single observed measurement under specific conditions, not a bound on achievable performance. |
| 4 | Aggregate CUDA kernel durations and host wait times sum to removable critical-path latency | They do not. Aggregate and host-wait intervals overlap and include host gaps; they are not automatically additive on the critical path. |
| 5 | Production catch-up trimming and Q4Lite Tail Refresh are strictly identical operations | They are not strictly identical. Production trims via `T = a + 1`; the Q4Lite path had no equivalent trim. The redundancy conclusion stands, but the equivalence claim does not. |
| 6 | `STRATA_WDDM_VRAM_FLOOR=1024` reduces the VRAM reserve | It did not. The 2026-12-09 B3 run retained the full 1280 MiB reserve. Only `--vram-reserve-mib N` overrides the policy. |
| 7 | Tail Refresh should be pursued further | Tail Refresh remains **rejected** for the current sprint: additionally skipping *accepted* cells has no demonstrated safe performance benefit and risks drafter K/V correctness. |

### Status of the open questions

- **Full expert residency** (10240/10240 slots) with the default memory safeguards: **NOT TESTED**.
- **Zero-doorbell all-resident graph performance**: **NOT TESTED**.
- **Graph A/B at matched context**: **NOT TESTED**.

The repaired harness `scripts/experiments/sprint02b-manual-tests.ps1` covers these as discrete,
explicitly selected experiments (`ZeroDoorbell`, `GraphControl`/`GraphResident`); it does not run
them automatically.

---

**Sprint 02 Evaluation Complete.**  
**Date:** 2026-12-09  
**Base Commit:** 1543000  
**Production Baseline:** 246.52 tok/s @ 9508/10240 expert slots
- **No specific adaptive strategy identified** that would improve the 2.65 tokens/round vs 10.75 ms round time tradeoff

**Conclusion:** **REJECTED** — fails Performance Gate (no identified improvement over current fixed `--spec 3`) and Novelty is unclear (adaptive logic already exists).

**Decisive Evidence:**
- Code inspection shows fused kernels already present and active
- No source evidence of an unimplemented fusion opportunity
- Ablation switches exist but are configuration, not implementation

**Conclusion:** **REJECTED** — fails Novelty Gate (already implemented).
**Conclusion:** **REJECTED** — fails Novelty Gate (already implemented) and Performance Gate (cannot engage at current expert cache size).