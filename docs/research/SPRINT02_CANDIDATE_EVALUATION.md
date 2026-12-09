# Sprint 02 — Candidate Gate Evaluation

**Status:** Complete systematic evaluation of six candidates against mandatory gates.

## Executive Summary

**All six candidates fail at least one mandatory gate in their current state.**

The production baseline runs at 9508/10240 expert slots resident (92.85%), with 732 expert pairs requiring CPU/PCIe execution per round. This prevents the all-resident zero-doorbell graph from engaging, which was the most promising optimization candidate.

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
| **Performance** | ⚠️ UNCLEAR | 1.731 ms/round for 2.65 tokens/round is **inherent to autoregressive drafting**. `SPRINT01B` report (line 77) states "the 1.731 ms/round of MTP drafting in the baseline is dominated by the **serial chain steps**... That cost is inherent to autoregressive drafting, not to catch-up breadth." |

**Decisive Evidence:**
- `SPRINT01B_PRODUCTION_TAIL_REFRESH.md:76-78`: "The 1.731 ms/round... is dominated by the serial chain steps, each a dependent graph launch with its own 512-expert read. That cost is inherent to autoregressive drafting."
- Chain already pre-captured and pipelined; no specific inefficiency identified
- Drafting is bounded by `max_steps = min(max_t_ - 1, max_drafts_, max_cells - (p + a))` at line 1902

**Conclusion:** **REJECTED** — fails Performance Gate (cost is inherent to the algorithm, not an implementation gap) and lacks Novelty (already pipelined).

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
| Chain steps dominate MTP cost | **ESTIMATED** | `SPRINT01B:77` analysis of 1.731 ms/round vs 2.65 tokens/round |
| Full residency requires ~1.33 GiB additional VRAM | **ESTIMATED** | Calculated from 732 slots × 1.81 MiB/slot (16.71 GiB / 9508 slots) |
| WDDM paging risk if cache increased | **HYPOTHESIS** | Derived from `engine.log` WDDM reserve policy; not tested |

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