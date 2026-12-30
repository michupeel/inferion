# Inferion Roadmap

## Phase 0 — CUDA Kernel Research (Historical)

**Status:** Completed (research branch `research/ampere-kernel-lab`)

### Objectives
- Implement and validate FP16, Q8_0, Q4_K, Q6_K, IQ4_XS, and NVFP4 GEMV kernels for SM86
- Establish numerical correctness against FP64 reference calculations
- Build kernel lab benchmark infrastructure with CPU-only validation gates

### Deliverables
- Five quantized GEMV kernel implementations (`src/kernels/sm86/gemv_*.cuh`)
- Kernel lab benchmark executables (FP16, quantized, diagnostic)
- CPU-only numerical correctness framework (13 unit tests, all passing)
- GGML reference parity test infrastructure

### Current Status
- **VERIFIED:** All kernels compile for SM86, CPU validation passes
- **GPU_VALIDATION_PENDING:** Zero-error anomaly in IQ4_XS/NVFP4 requires GPU diagnostic
- **NOT INTEGRATED:** Kernels are research artifacts, not used in production inference path

---

## Phase 1 — Native Model Inference (Completed)

**Status:** Completed (milestone `milestone/first-inference-sm86`)

### Objectives
- Achieve first native Qwen4-35B-A3B inference on RTX 3090
- Validate model loading, tokenization, EOS handling
- Establish baseline decode throughput

### Verified Results
- **Baseline decode:** 150.33 tok/s (84-token prompt, 1024 tokens generated)
- **Prefill:** 658.49 tok/s (84 tokens in 127.6 ms)
- **Status:** COHERENT_CODE_GENERATION_PASS

---

## Phase 2 — Performance Baseline (Completed)

**Status:** Completed (branch `research/sm86-performance-baseline`)

### Objectives
- Establish foundational performance measurements
- Document short coding benchmark protocol
- Record non-representative historical results for research preservation

### Verified Results
- **Baseline:** 150.33 tok/s (no MTP, suffix enabled)
- **Non-representative:** 307 tok/s (suffix-only, repetitive sequence beyond EOS — preserved as research evidence, not advertised as achievement)

---

## Phase 3 — Native MTP (Completed)

**Status:** Completed (branch `research/sm86-native-mtp`)

### Objectives
- Integrate native Multi-Token Prediction (MTP) artifact
- Validate MTP runtime activity and draft acceptance
- Sweep draft depth configurations (K1–K5, spec=2–6)
- Measure long coding throughput (8192 tokens, 16384 context)

### Verified Results

**Short Coding Benchmark (1024 tokens):**
| Configuration | Decode tok/s |
|---|---:|
| No MTP, suffix enabled | 150.33 |
| MTP K1, spec=2 | 233.56 |
| MTP K2, spec=3 | 247.30 |

**Long Coding Benchmark (8192 tokens):**
| Configuration | Decode tok/s | Drafts Accepted/Proposed |
|---|---:|---:|
| No MTP, suffix enabled | 182.78 | 2511/5108 |
| MTP K2 + suffix | 248.48 | 5127/6201 |
| MTP K2, no suffix (mean) | 247.56 | — |

**Key Findings:**
- Best measured long coding throughput: **248.48 tok/s**
- Best improvement over baseline: **~35.94%**
- K2 is currently the strongest measured draft configuration

### Limitations
- Functional correctness NOT established
- No controlled quality parity study
- Status: COHERENT_LONG_CODE_GENERATION_PASS

---

## Phase 3.1 — Native MTP Width Sweep (Checkpoint, 2026-12-29)

**Status:** Completed as a research checkpoint (branch
`perf/production-mtp-tail-refresh`). This does not close Phase 6; the
Ampere → Blackwell → heterogeneous sequence is unchanged.

### Verified Results

Updated native IQ4_NL MTP from the December 28 Unsloth Dynamic v3.5
revision, 8192 generated tokens, context 16384, greedy, suffix drafting
disabled, automatic expert cache:

| Spec | Decode tok/s | Acceptance |
|---:|---:|---:|
| 2 | 227.06 | 0.963 |
| 3 | 264.37 | 0.929 |
| 4 | 285.67 | 0.880 |
| 5 | 280.34 | 0.813 |
| 6 | 296.50 | 0.787 |

Spec 6 confirmations: 290.40 and 290.30 tok/s. Three-run mean: **292.40
tok/s** (range 290.30–296.50). Short A/B probes showed the updated MTP
raised draft acceptance (0.898 vs. 0.805) at unchanged short-run
throughput (~195 tok/s). The 19.33% improvement over the historical
248.48 tok/s record is **not** attributable to the MTP update alone
(wider window, updated artifact, display move, and variance changed
together).

### Limitations
- The 300 tok/s target remains unachieved.
- Spec 7–8 are permitted by the production CLI cap (8) by static analysis
  but remain **NOT TESTED** at runtime.
- The short-run throughput discrepancy versus December 9 is unresolved.
- Functional correctness NOT established; numerical parity NOT TESTED.

---

## Phase 4 — Repository Consolidation (Current)

**Status:** In Progress (branch `docs/repository-consolidation-phase4`)

### Objectives
- Consolidate repository into professional, reproducible open-source project
- Complete upstream component inventory and licensing audit
- Create canonical documentation (README, ROADMAP, benchmarks methodology)
- Fix benchmark infrastructure issues
- Establish provenance tracking for all imported components

### Deliverables
- Professional README.md with accurate status and capabilities — **complete**
- Canonical ROADMAP.md (this document) — **complete**
- Updated CHANGELOG.md reflecting actual state — **complete**
- Shared production log parser (`scripts/parse_engine_log.py`) — **complete**, integrated into
  `run-inference.ps1` and `benchmark-inference.ps1`; 38 unit tests plus 16 end-to-end cases
- Benchmark methodology documentation (`benchmarks/README.md`) — **complete**
- Upstream component inventory (`docs/research/UPSTREAM_COMPONENT_INVENTORY.md`) — **complete**,
  revisions verified against local clones, licenses read from source
- Canonical CUDA research index (`docs/research/CUDA_RESEARCH_INDEX.md`) — **complete**
- Consolidated machine-readable run records
  (`benchmarks/results/consolidated_runs.json`) — **complete**, all 15 measured runs preserved
- Cleaned scripts (remove hardcoded paths, fix quoting) — **complete**; no tracked file contains a
  user-profile path, credential or token

### Outstanding items carried forward
These are explicitly **not** resolved by Phase 4 and require resources not available to the
development agent:
- GPU diagnostic for the IQ4_XS/NVFP4 zero-error anomaly (requires maintainer GPU execution)
- Determining which PR #8149 optimizations execute in the production binary (Phase 5 static analysis)
- Corrected benchmark dispatch for warp/unfused variants and batched workloads

---

## Phase 5 — Upstream Research & CUDA Profiling

**Status:** In Progress (branch `research/upstream-cuda-profiling`)

### Completed (CPU-only work)
- Deep upstream subsystem comparison (`docs/research/UPSTREAM_SUBSYSTEM_COMPARISON.md`)
- PR #8149 active-path matrix with switch attribution correction
  (`docs/research/PR8149_ACTIVE_PATH_MATRIX.md`): the 19 runtime speed switches predate the
  PR branch; PR #8149's own contributions are the IL MMVQ tables, DFlash2 geometry/wide-verify,
  prompt-attention specialization and prefill fusions.
- Qwengine integration candidate inventory (`docs/research/QWENENGINE_INTEGRATION_CANDIDATES.md`)
- Wait-for-rings control-flow analysis (`docs/research/WAIT_FOR_RINGS_ANALYSIS.md`)
- Profiling infrastructure (`scripts/profiling/`): tool detection, baseline profile, Nsight
  Systems capture, targeted Nsight Compute, result extraction, ablation runner
- SM86 ablation matrix (`benchmarks/ablation/sm86_ablation_matrix.json`, 22 experiments)
- Phase 5F adversarial/model-relevant fixture validation
  (`tests/quantization/test_phase5f_fixtures.cpp`, CPU-verified; found and documented an MSVC
  misevaluation in a single-expression random term)
- Functional coding benchmark suite with isolated evaluation
  (`benchmarks/coding/`, `scripts/coding-benchmark/evaluate_generated.py`)
- Ranked optimization backlog (`docs/research/OPTIMIZATION_BACKLOG.md`)
- Heterogeneous GPU architecture comparison (`docs/research/HETEROGENEOUS_GPU_ARCHITECTURE.md`)
- Maintainer execution guide (`docs/research/PHASE5_MAINTAINER_GUIDE.md`)

### Pending (maintainer GPU execution)
- Nsight Systems / Nsight Compute captures and wait-for-rings decomposition
- Ablation matrix execution (tiers 1-2, group runs, full-stack control)
- IQ4_XS/NVFP4 sentinel diagnostic and MMVQ parity validation
- Coding benchmark baseline generation run

### Investigation Targets
- Verify-window critical path, wait-for-rings latency
- CUDA kernel launch overhead, expert dispatch
- GDN and QSA execution, MoE projections
- Native quantized GEMV/MMVQ, MTP drafting
- PLE interactions, memory bandwidth and occupancy
- CUDA Graph execution

---

## Phase 6 — Inferion Native Performance Optimizations

**Status:** Planned

### Objectives
- Integrate and adapt the best proven upstream implementations
- Develop original optimizations where profiling establishes measurable bottlenecks
- Target **300 actual fresh tokens/s** on representative coding workloads using a single RTX 3090

### Baseline Configuration
- **Reference:** MTP spec 6, no suffix (2026-12-29 checkpoint: 296.50 tok/s
  peak, 292.40 tok/s three-run mean; historical reference K2 without suffix:
  247.56 tok/s mean)
- **Target:** 300 tok/s (~1.2% above the current best, but the current best
  combines confounded changes; controlled improvement is still required)

---

## Phase 7 — Inferion Autotuner

**Status:** Planned

Automatically select optimal runtime parameters: MTP depth, draft confidence thresholds, expert cache policy, kernel implementations, prefill parameters, memory allocation strategies, hardware-specific settings.

---

## Phase 8 — Heterogeneous Multi-GPU

**Status:** Planned

RTX 3090 + RTX 5060 Ti. Investigate: remote expert execution, dedicated drafter GPU, expert cache expansion, layer splitting, asynchronous execution, communication overlap, Blackwell-specific implementations, PCIe topology-aware scheduling.

---

## Phase 9 — High Quality & Long Context

**Status:** Planned

Q5/Q6 support, context lengths up to 512K, PLE optimization, KV streaming, memory efficiency, long-context correctness. Distinguish short-context Q4 performance from Q6 and 512K results.

---

## Phase 10 — Production Agent Backend

**Status:** Planned

OpenAI-compatible API, streaming, tool calling, conversation state, prefix caching, cancellation, Cline/OpenCode integration, realistic multi-turn coding agent benchmarks.

---

## Current Priority

**Active Phase:** Phase 5 — Upstream Research & CUDA Profiling (CPU work complete; GPU execution pending)

**Next Technical Experiments (maintainer, after stopping the development backend):**
1. Nsight Systems baseline capture and wait-for-rings decomposition (Phase 5D/5E plan)
2. SM86 ablation matrix tiers 1-2 and full-stack control (Phase 5B methodology)
3. IQ4_XS/NVFP4 sentinel diagnostic and MMVQ parity validation (Phase 5F)
4. Coding benchmark baseline generation run (functional correctness measurement)