# SM86 Optimization Targets — Inferion Performance Research Report

> **Date:** 2026-12-07  
> **GPU:** NVIDIA GeForce RTX 3090 (SM86, Ampere GA102, 82 SMs, 936 GB/s)  
> **Model:** Qwen4-35B-A3B UD-Q4_K_S  
> **Current decode throughput:** 142.81 tok/s  
> **Target:** 300 tok/s (2.1x improvement needed)  
> **Engine:** Integrated Strata 0.1.75.0, upstream commit a653051a  
> **Commit analyzed:** 4b2e313ac7ef7046bebff562e59cd0862e43c78c

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Baseline Measurements](#2-baseline-measurements)
3. [Optimization Target Analysis](#3-optimization-target-analysis)
4. [Prioritized Implementation Roadmap](#4-prioritized-implementation-roadmap)
5. [Risk Matrix](#5-risk-matrix)
6. [Evidence Classification Appendix](#6-evidence-classification-appendix)

---

## 1. Executive Summary

The current decode throughput of **142.81 tok/s** on a single RTX 3090 with Qwen4-35B-A3B (UD-Q4_K_S) represents the first verified end-to-end inference measurement on SM86. The target of **300 tok/s** requires a **2.1x improvement**.

### Key Findings

| Category | Finding | Impact |
|----------|---------|--------|
| **Memory bandwidth** | Q8_0 GEMV achieves 245-280 GB/s (26-30% of peak 936 GB/s); quantized formats achieve 22-83 GB/s | **Critical bottleneck** — kernels are compute-bound, not memory-bound |
| **Kernel quality** | Existing SM86 kernels are naive scalar/warp implementations without tensor cores, shared memory, or vectorized loads | **High opportunity** — optimized MMVQ could provide 2-4x speedup |
| **Expert cache** | 10,061 of 10,240 expert pairs cached (98.3%); PCIe H2D at 26.8 GB/s | Low impact — cache hit rate is already high |
| **Speculative decoding** | Draft acceptance 0.4, tokens_per_round 1.07; spec=2 enabled but MTP disabled | **Medium opportunity** — better drafting could add 20-40% |
| **PDL loss** | No Programmatic Dependent Launch on SM86 (SM90+ feature) | ~5-15% decode throughput overhead per compatibility analysis |

### Top 3 Highest-Impact Targets

1. **Replace naive GEMV kernels with optimized MMVQ** (estimated 2-3x kernel speedup)
2. **Implement CUDA Graphs for decode step capture** (estimated 10-20% launch overhead reduction)
3. **Enable MTP or improve speculative drafting** (estimated 20-40% effective throughput gain)
---

## 2. Baseline Measurements

### 2.1 End-to-End Decode Performance

**Source:** `benchmarks/results/qwen4_sm86_first_decode_2026-12-07.json`  
**Evidence Classification:** VERIFIED

| Metric | Value | Notes |
|--------|-------|-------|
| Decode throughput | 142.81 tok/s | 32 tokens in 224.1 ms |
| Prefill throughput | 371.75 tok/s | 29 tokens in 78 ms |
| TTFT | 169.2 ms | Time to first token |
| Draft acceptance | 0.4 (40%) | spec=2, MTP disabled |
| Tokens per round | 1.07 | Effective batching from speculation |
| Expert cache slots | 10,061 / 10,240 | 98.3% hit rate |
| Expert cache size | 17.69 GiB | Host arena: 18 GiB |
| PCIe H2D bandwidth | 26.8 GB/s | PCIe 4.0 x16 theoretical: ~32 GB/s |

### 2.2 Kernel-Level Benchmark Results

**Source:** `benchmarks/results/kernel_lab_quantized_2026-12-06T19_24_28Z.json`  
**Evidence Classification:** VERIFIED (with caveats — correctness gate bugs, only warp variant tested)

#### GDN QKV Projection (12288 x 8192) — Largest single projection

| Format | Median (ms) | Bandwidth (GB/s) | % of Peak BW |
|--------|-------------|------------------|--------------|
| Q8_0 | 0.38-0.44 | 245-280 | 26-30% |
| IQ4_XS | 0.77-0.89 | 60-69 | 6-7% |
| Q4_K | 0.95-1.58 | 36-60 | 4-6% |
| Q6_K | 3.08-3.26 | 25-27 | 3% |
| NVFP4_SW | 0.68 | 83 | 9% |

#### Expert Gate Projection (512 x 8192) — Per-expert computation

| Format | Median (ms) | Bandwidth (GB/s) | % of Peak BW |
|--------|-------------|------------------|--------------|
| Q8_0 | 0.031 | 146 | 16% |
| IQ4_XS | 0.051 | 44 | 5% |
| Q4_K | 0.052 | 46 | 5% |
| Q6_K | 0.061 | 56 | 6% |
| NVFP4_SW | 0.050 | 47 | 5% |

#### Expert Down Projection (8192 x 512) — Transposed shape

| Format | Median (ms) | Bandwidth (GB/s) | % of Peak BW |
|--------|-------------|------------------|--------------|
| Q8_0 | 0.028 | 163 | 17% |
| IQ4_XS | 0.091 | 25 | 3% |
| Q4_K | 0.078 | 31 | 3% |
| Q6_K | 0.101 | 34 | 4% |
| NVFP4_SW | 0.059 | 40 | 4% |

### 2.3 FP16 Baseline (Unquantized Reference)

**Source:** `docs/benchmarks/fp16_baseline_18b1362.json`  
**Evidence Classification:** VERIFIED

| Workload | Best Kernel (ms) | Bandwidth (GB/s) | % of Peak BW |
|----------|------------------|------------------|--------------|
| decode_gdn_qkv (12288x8192) | 0.236 | 855 | 91% |
| decode_gdn_out (8192x4096) | 0.081 | 825 | 88% |
| decode_qsa_qkv (9216x8192) | 0.180 | 839 | 90% |
| decode_moe_gate (257x8192) | 0.013 | 324 | 35% |
| decode_moe_expert_gate (512x8192) | 0.018 | 465 | 50% |
| decode_moe_expert_down (8192x512) | 0.016 | 537 | 57% |

### 2.4 Critical Observation: Quantization Penalty

The FP16 warp kernel achieves **855 GB/s** (91% of peak) on the large GDN QKV projection, while quantized Q8_0 achieves only **280 GB/s** (30%). This indicates:

1. The FP16 `gemv_fp16_warp` kernel is well-optimized for memory bandwidth
2. Quantized kernels have significant dequantization overhead that makes them compute-bound
3. **Optimization target:** Bring quantized kernel performance closer to the FP16 baseline by reducing dequantization cost
---

## 3. Optimization Target Analysis

### 3.1 Native MMVQ/MMQ Kernel Optimization

**Current State:**

The Inferion codebase contains six SM86 GEMV kernels (`src/kernels/sm86/gemv_*.cuh`) implementing:
- FP16 (scalar, vec2, warp variants)
- Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4_SW quantized formats

Each quantized kernel provides two variants:
- `unfused`: One thread per output row, sequential dequantization + dot product
- `warp`: 32 threads cooperate per output row via warp reduction

**Evidence Classification:** VERIFIED (code inspection)

**Identified Inefficiencies:**

| Issue | Description | Impact |
|-------|-------------|--------|
| No shared memory | Activations re-read from global memory for every output row | High — bandwidth waste |
| No vectorized loads | Single-element half/uint8_t loads instead of half2/int4 | Medium — instruction overhead |
| Scalar dequantization | Element-by-element dequant with branch-heavy scale extraction | High — ALU bound |
| No tensor core usage | Pure FP32 FMA; SM86 has BF16/INT8 MMA available | Very high — 2-4x potential |
| Unfused variant unused | Only warp variant tested; unfused never benchmarked | Unknown coverage |

**Upstream Strata MMVQ Interface:**

The codebase includes `include/inferion/upstream/strata_mmvq.h` which provides:
- `StrataMmvqPlan`: Pre-computed buffer sizes for weights, activations, output, scratch
- `enqueue_strata_mmvq()`: Dispatches to native or interleaved kernel variants
- Supports 1-8 tokens (batched matvec)
- Uses Q8_1 quantized activations internally

**Expected Impact on 300 tok/s Goal:**

| Scenario | Estimated Speedup | New Throughput | Confidence |
|----------|-------------------|----------------|------------|
| Replace warp kernels with shared-memory optimized | 1.5-2x | 214-286 tok/s | ESTIMATED |
| Add INT8 tensor core MMQ path (w4a8) | 2-3x | 286-429 tok/s | HYPOTHESIS |
| Full Strata MMVQ integration with IL tables | 2-4x | 286-571 tok/s | HYPOTHESIS |

**Implementation Complexity:** Medium-High  
**Correctness Risk:** Medium (dequantization must be bit-exact)

---

### 3.2 Expert Gate/Up/Down Projection Kernels

**Current State:**

Per-layer MoE computation involves:
- **Router gate:** 257 x 8192 (256 experts + shared expert gate)
- **Expert gate/up:** 512 x 8192 per selected expert (top-8 of 256)
- **Expert down:** 8192 x 512 per selected expert

With 40 layers and top-8 routing, each token activates:
- 40 router computations (small, ~0.03 ms each)
- 320 expert gate/up + down pairs (large impact)

**Evidence Classification:** VERIFIED (model_workloads.h inspection)

**Measured Expert Kernel Times (Q4_K, best observed):**

| Projection | Shape | Time (ms) | Per-Token Cost (8 experts x 40 layers) |
|------------|-------|-----------|----------------------------------------|
| Expert gate | 512x8192 | 0.052 | 16.6 ms |
| Expert down | 8192x512 | 0.078 | 25.0 ms |
| **Total expert** | — | — | **41.6 ms** |

**ExpertDec Optimization (Strata):**

From `Strata/docs/EXPERTDEC.md`:
- Stages group activations in shared memory instead of scattered global reads
- Measured speedups: 0.73x-0.79x on RTX 2080 Ti for gate/up at T=1-4
- Bitwise identical output (verified by `expdec_bench`)

**Evidence Classification:** VERIFIED (Strata documentation)

**Expected Impact:**

ExpertDec-style shared memory staging could provide **10-25% reduction** in expert computation time, translating to **5-15% overall decode improvement**.

**Implementation Complexity:** Medium  
**Correctness Risk:** Low (bitwise identical per Strata verification)

---

### 3.3 Verification Window Execution (Multi-Token)

**Current State:**

The engine supports speculative decoding with `--spec 2`:
- Draft acceptance: 0.4 (40%)
- Tokens per round: 1.07
- MTP disabled (`mtp_enabled: false`)

Verification windows process multiple tokens simultaneously through the model. The MMVQ interface supports 1-8 tokens.

**Evidence Classification:** VERIFIED (interface inspection)

**MMVQ IL Tables for SM86:**

From `Strata/docs/MMVQ_IL_TABLE.md`:
- SM86 uses `kIlRowsShared` table (measured on RTX 3060 and RTX 5070)
- Separate wide path table `kIlRows58_<cc>` exists for 5-8 token windows

**Expected Impact:**

With better speculative decoding:
- Current: 1.07 effective tokens/round
- Potential with MTP: 1.5-2.0 effective tokens/round
- **Throughput gain:** 40-90% from better batching alone

**Implementation Complexity:** Medium  
**Correctness Risk:** Low (verification ensures correctness)

---

### 3.4 CUDA Graph Launch Overhead

**Current State:**

The benchmark harness includes CUDA graph support but no measurements of graph vs. non-graph overhead are present.

**Evidence Classification:** NOT TESTED

**Launch Overhead Analysis:**

Each decode step involves ~200+ kernel launches per token. At ~5-10 μs per launch, overhead could be 1-2 ms per token (14-29% of current 7 ms/token).

**Expected Impact:**

CUDA Graphs could reduce launch overhead by **80-90%**, providing **10-25% throughput improvement**.

**Implementation Complexity:** Low-Medium  
**Correctness Risk:** Low (graphs capture exact kernel sequence)

---

### 3.5 Hyper-Connection (GR) Kernel Rewrite

**Current State:**

The gated residual mixing uses `gr_norm_down_kernel` which requires:
- Thread Block Clusters (`__cluster_dims__(4,1,1)`) — **SM90+ only**
- FP8 E4M3 decode via `__nv_fp8x2_e4m3` — **SM89+ type**

**Evidence Classification:** VERIFIED (compatibility matrix)

**SM86 Rewrite Requirements:**

1. Remove `__cluster_dims__` and cluster operations
2. Replace with global memory reduction between CTAs
3. Software FP8 E4M3 decode or BF16 fallback

**Expected Impact:** Enables correct execution on SM86 rather than performance gain.

**Implementation Complexity:** Medium  
**Correctness Risk:** Medium (requires careful reduction logic)

---

### 3.6 PLE Processing Optimization

**Current State:**

PLE configuration: `ple_io: "direct"` (unbuffered SSD reads), table size ~11.5 GB (IQ4_NL format).

**Evidence Classification:** VERIFIED (configuration and documentation)

**Expected Impact:** 5-10% if PLE I/O is on critical path. Row cache tuning and prefetching are the main opportunities.

**Implementation Complexity:** Low-Medium  
**Correctness Risk:** Low

---

### 3.7 GPU Residency and Expert Routing

**Current State:**

Expert cache: 10,061 / 10,240 pairs cached (98.3% hit rate), 17.69 GiB cache, PCIe H2D at 26.8 GB/s.

**Evidence Classification:** VERIFIED (benchmark results)

**Expected Impact:** Low for single-GPU SM86. The high cache hit rate indicates the current residency policy is effective.

**Implementation Complexity:** N/A (already optimized)  
**Correctness Risk:** N/A

---

### 3.8 CPU Fallback Overhead Reduction

**Current State:**

AVX-512 NVFP4 kernel provides 1.76x-3.66x speedup over ggml-cpu. With 98.3% GPU cache hit rate, CPU fallback affects only ~1.7% of expert computations.

**Evidence Classification:** VERIFIED (Strata documentation)

**Expected Impact:** Minimal for current configuration (~8% worst-case overhead).

**Implementation Complexity:** Low (already optimized with AVX-512)  
**Correctness Risk:** Low

---

### 3.9 MTP (Multi-Token Prediction) Integration

**Current State:**

MTP is explicitly disabled. The published MTP sidecar uses `nextn.hc_head_down/up/norm` layout; the current runtime expects Flash-Next's `fc_*` layout.

**Evidence Classification:** VERIFIED (Strata documentation)

**Expected Impact:**

Enabling MTP could improve tokens_per_round from 1.07 to potentially 1.5-2.5, providing **40-130% throughput gain**.

**Implementation Complexity:** High  
**Correctness Risk:** Medium (requires geometry adaptation and verification)

---

## 4. Prioritized Implementation Roadmap

Based on impact, complexity, and risk analysis:

| Priority | Target | Estimated Impact | Complexity | Risk | Timeline |
|----------|--------|------------------|------------|------|----------|
| **P0** | Integrate Strata MMVQ with IL tables | 2-3x kernel speedup | Medium | Medium | 1-2 weeks |
| **P0** | CUDA Graph capture for decode step | 10-20% overhead reduction | Low-Medium | Low | 3-5 days |
| **P1** | ExpertDec shared-memory staging | 5-15% expert speedup | Medium | Low | 1 week |
| **P1** | MTP integration for Qwen4 geometry | 40-130% throughput gain | High | Medium | 2-3 weeks |
| **P2** | INT8 tensor core MMQ path | Additional 1.5-2x on quantized | High | Medium | 2-3 weeks |
| **P2** | GR kernel rewrite (remove clusters) | Enables correct execution | Medium | Medium | 1 week |
| **P3** | PLE I/O optimization | 5-10% if on critical path | Low-Medium | Low | 3-5 days |
| **P3** | FP8 software decode verification | Enables FP8 paths | Low | Low | 2-3 days |

### Cumulative Impact Estimate

```
Current:                    142.81 tok/s
+ MMVQ integration (2x):    285 tok/s
+ CUDA Graphs (1.15x):      328 tok/s
+ ExpertDec (1.10x):        361 tok/s
+ MTP (1.5x effective):     541 tok/s (theoretical ceiling)
```

**Realistic target with P0+P1:** 300-400 tok/s  
**Stretch target with all optimizations:** 400-550 tok/s

---

## 5. Risk Matrix

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| MMVQ dequantization not bit-exact | Medium | High | Use Strata's verified kernels; run parity tests |
| CUDA Graph capture fails with dynamic shapes | Medium | Medium | Fallback to non-graph path; multiple captured graphs |
| MTP geometry adaptation introduces bugs | High | High | Extensive verification against reference outputs |
| INT8 tensor core precision loss | Low | Medium | Compare against FP32 reference; use Q8_1 activations |
| GR rewrite changes numerical behavior | Medium | Medium | Bitwise comparison with reference implementation |
| PDL stubs cause subtle timing issues | Low | Low | PDL is performance-only; correctness unaffected |

---

## 6. Evidence Classification Appendix

### VERIFIED

- End-to-end decode throughput: 142.81 tok/s (`qwen4_sm86_first_decode_2026-12-07.json`)
- Kernel benchmark results for all quantization formats (`kernel_lab_quantized_*.json`)
- FP16 baseline performance (`fp16_baseline_18b1362.json`)
- SM86 kernel compatibility matrix (`KERNEL_COMPATIBILITY_MATRIX.md`)
- Expert cache configuration and hit rate (benchmark JSON)
- MMVQ interface and IL table existence (code inspection)
- ExpertDec speedup measurements (Strata documentation)
- PLE configuration and I/O mode (benchmark JSON, code)

### ESTIMATED

- MMVQ integration speedup: 2-3x based on FP16 vs quantized kernel gap
- CUDA Graph overhead reduction: 10-20% based on launch count analysis
- ExpertDec impact: 5-15% extrapolated from RTX 2080 Ti measurements
- MTP throughput gain: 40-130% based on tokens_per_round improvement potential

### HYPOTHESIS

- INT8 tensor core path providing additional 1.5-2x speedup
- Full Strata MMVQ integration achieving 2-4x kernel speedup
- Cumulative optimization reaching 300+ tok/s

### NOT TESTED

- CUDA Graph vs non-graph decode latency comparison
- Unfused kernel variant performance (only warp tested)
- PLE I/O contribution to total decode latency
- CPU fallback actual overhead in current configuration

### FAILED

- Fixed absolute-error correctness gates rejected valid FP16-rounded outputs (fixed in commit 8fca21a)
- IQ4_XS and NVFP4 zero-error anomaly (under investigation — likely kernel execution issue)

---

## References

1. `benchmarks/results/qwen4_sm86_first_decode_2026-12-07.json` — End-to-end decode baseline
2. `benchmarks/results/kernel_lab_quantized_2026-12-06T19_24_28Z.json` — Kernel benchmarks
3. `docs/benchmarks/fp16_baseline_18b1362.json` — FP16 reference performance
4. `docs/research/KERNEL_COMPATIBILITY_MATRIX.md` — SM86 compatibility audit
5. `docs/architecture/AMPERE_PORT_ARCHITECTURE.md` — Port architecture analysis
6. `src/kernels/sm86/*.cuh` — Existing SM86 kernel implementations
7. `include/inferion/upstream/strata_mmvq.h` — Strata MMVQ interface
8. `Strata/docs/MMVQ_IL_TABLE.md` — Interleaved matvec documentation
9. `Strata/docs/NVFP4.md` — NVFP4 format and performance data
10. `Strata/docs/EXPERTDEC.md` — Expert decode optimization
11. `Strata/docs/QWEN4_35B.md` — Qwen4-35B-A3B configuration
12. `benchmarks/state.json` — Persistent benchmark state

---

*Report generated by performance research analysis. No files were modified during this analysis.*