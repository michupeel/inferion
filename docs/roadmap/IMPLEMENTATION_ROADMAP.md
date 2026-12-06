# Implementation Roadmap — Phased QWENGINE Port to SM86 (RTX 3090) + SM120 (RTX 5060 Ti)

> **Status:** Discovery — implementation roadmap  
> **Date:** 2025-07  
> **Convention:** Verified findings ✅; hypotheses 🔶  
> **Sources:** `DISCOVERY.md`, `AMPERE_PORT_ARCHITECTURE.md`, `KERNEL_COMPATIBILITY_MATRIX.md`, `STRATA_PR8149_ANALYSIS.md`, `VRAM_BUDGET.md`

---

## Table of Contents

1. [Phase Overview](#1-phase-overview)
2. [Phase 0: Environment Setup](#2-phase-0-environment-setup)
3. [Phase 1: Minimal Viable Port (MVP)](#3-phase-1-minimal-viable-port-mvp)
4. [Phase 2: Performance Optimization](#4-phase-2-performance-optimization)
5. [Phase 3: Speculative Decoding](#5-phase-3-speculative-decoding)
6. [Phase 4: Multi-GPU](#6-phase-4-multi-gpu)
7. [Phase 5: Validation and Tuning](#7-phase-5-validation-and-tuning)
8. [Risk and Dependencies Matrix](#8-risk-and-dependencies-matrix)
9. [Timeline Summary](#9-timeline-summary)

---

## 1. Phase Overview

```
Phase 0 ──→ Phase 1 ──→ Phase 2 ──→ Phase 3 ──→ Phase 4 ──→ Phase 5
Setup      MVP        Perf       SpecDec    MultiGPU   Validation
(2 days)   (10-15d)   (8-12d)    (5-8d)     (6-10d)    (5-7d)
```

| Phase | Goal | Estimated Time | Dependencies | Risk |
|---|---|---|---|---|
| 0 | Build environment | 2 days | — | 🟢 Low |
| 1 | Model runs, correct output | 10–15 days | Phase 0 | 🔴 High |
| 2 | Performance optimization | 8–12 days | Phase 1 | 🟡 Medium |
| 3 | Speculative decoding | 5–8 days | Phase 1 | 🟡 Medium |
| 4 | Multi-GPU layer split | 6–10 days | Phases 1–2 | 🟢 Low |
| 5 | Full validation | 5–7 days | All | 🟢 Low |

**Total estimate:** ~36–54 working days (8–12 weeks)

---

## 2. Phase 0: Environment Setup

### 2.1 Goal

Verify that the build environment is correctly configured for both target architectures. **No code changes.**

### 2.2 Tasks

| # | Task | Verification |
|---|---|---|
| 0.1 | Check CUDA toolkit version — SM86 + SM120 support required | `nvcc --version` ≥ 12.0 |
| 0.2 | Build test kernel for `sm_86` and `sm_120a` | Compilation without errors |
| 0.3 | Verify `<cuda_fp8.h>` availability on SM86 | ✅ Critical — `KERNEL_COMPATIBILITY_MATRIX.md`, "Blocker 5" (lines 378–381) |
| 0.4 | Verify `<cuda_fp4.h>` availability on SM86 | Expected absence — Blackwell-only types |
| 0.5 | Run a simple BF16 MMA kernel on both GPUs | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (SM80+) |
| 0.6 | Measure baseline memory and bandwidth of both GPUs | `nvidia-smi`, simple memcpy benchmark |

### 2.3 Verification Test: `<cuda_fp8.h>` on SM86

```cpp
// test_fp8_sm86.cu — compile: nvcc -arch=sm_86 test_fp8_sm86.cu
#include <cuda_fp8.h>
__global__ void test() {
    __nv_fp8_e4m3 val;
    float f = 1.0f;
    val.__x = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
}
```

✅ **Expected:** If it compiles — software fallback is available in CUDA 12+.  
🔶 **Hypothesis:** `<cuda_fp8.h>` may work on SM86 as software emulation (`KERNEL_COMPATIBILITY_MATRIX.md`, section 5, line 95: 🔶 NEEDS INVESTIGATION).
---

## 3. Phase 1: Minimal Viable Port (MVP)

### 3.1 Goal

Get Qwen4-35B-A3B model running on SM86 with **correct output** — prioritized over performance. Based on the hybrid architecture (Option C) from `AMPERE_PORT_ARCHITECTURE.md`, section 7.1.

### 3.2 Tasks (Critical Order)

| # | Task | File / Location | Difficulty | Estimate |
|---|---|---|---|---|
| 1.1 | Remove hard-coded SM120 check from CMakeLists.txt | `qwengine/CMakeLists.txt`, lines 9–13 | Low | 0.5d |
| 1.2 | Add SM86 to `CMAKE_CUDA_ARCHITECTURES` | `qwengine/CMakeLists.txt`, line 7 | Low | 0.5d |
| 1.3 | Create `pdl_sm86.cuh` with no-op stubs | New file based on `KERNEL_COMPATIBILITY_MATRIX.md`, lines 321–344 | Low | 1d |
| 1.4 | Replace include `pdl.cuh` → `pdl_sm86.cuh` for SM86 | All `.cu` files with PDL usage | Low | 1d |
| 1.5 | Exclude `fp8_a8_mma.cuh` from SM86 compilation | `qwengine/src/kernels/linear/fp8/fp8_a8_mma.cuh` | Medium | 0.5d |
| 1.6 | Enable `fp8_a16_gemm_mma.cuh` as primary fallback | ✅ Best candidate (`KERNEL_COMPATIBILITY_MATRIX.md`, section 6e) | Medium | 1d |
| 1.7 | Software NVFP4 decode (LUT-based E2M1→BF16) | `qwengine/src/kernels/moe/moe_decode.cu`, lines 106–138 | **High** | 5–7d |
| 1.8 | Software E2M1 encode (FP32→E2M1 quantization) | `qwengine/src/kernels/linear/quantize.cu`, line 63 | High | 2–3d |
| 1.9 | Rewrite `gr_norm_down_kernel` without `__cluster_dims__` | `qwengine/src/kernels/gr/gr.cu`, line 190 | Medium | 3–5d |
| 1.10 | Exclude K8V4 KV-cache format (requires `<cuda_fp4.h>`) | `qwengine/src/kernels/qsa/nvfp4_group16_codec.cuh`, lines 122–172 | Low | 0.5d |
| 1.11 | Verify basic generation works | `qwengine --model-dir ... --prompt "Hello" --max-new 64` | Medium | 1d |

### 3.3 Critical Task Details

#### Tasks 1.1–1.2: CMakeLists.txt Modification

✅ **Source:** `qwengine/CMakeLists.txt`, lines 6–13 — hard-coded `"120a"` with `FATAL_ERROR` if different architecture.  
**Change:** Add `86` to the architecture list, modify validation to accept `"86;120a"` or `"86"`.

#### Task 1.3: PDL No-op Stubs

✅ **Template source:** `KERNEL_COMPATIBILITY_MATRIX.md`, lines 321–344 — complete `pdl_sm86.cuh` template.  
✅ **Correctness impact:** Zero — PDL is a performance optimization (`KERNEL_COMPATIBILITY_MATRIX.md`, line 352).

#### Task 1.7: Software NVFP4 Decode

✅ **Blocker source:** `qwengine/src/kernels/moe/moe_decode.cu`:
- `bf16x2_from_e2m1x4()` — lines 106–117: `cvt.rn.bf16x2.e2m1x2` (SM100+)
- `decode_nvfp4()` — lines 122–138

✅ **Feasibility proof:** `Strata/docs/NVFP4.md`, lines 176–179 — software decode gives identical results.  
✅ **Precision:** `w4a8` = 0.53% error vs FP64 (`NVFP4.md`, line 91), KL mean 0.0018 (line 109).

#### Task 1.9: gr_norm_down_kernel Without Clusters

✅ **Blocker source:** `qwengine/src/kernels/gr/gr.cu`, line 190 — `__cluster_dims__(4,1,1)` + cluster ops (SM90+).  
**Solution:** Global memory reduction between CTAs.

### 3.4 Dependencies

- **Requires:** Phase 0 completed
- **Critical path:** Task 1.7 — without it the model cannot generate correct tokens from NVFP4 experts

### 3.5 Risks

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| Software NVFP4 decode produces incorrect results | Medium | Critical | Parity test vs Strata `w4a8`; fallback GGUF Q8_0 |
| `<cuda_fp8.h>` does not work on SM86 | 🔶 Unknown | High | Software FP8 decode; `--dense bf16` mode |
| VRAM overflow on RTX 3090 (24 GB) | Medium | Critical | Expert cache tuning; PLE mmap; GGUF Q4_K_M |

### 3.6 Success Criteria

- ✅ Model loads and generates tokens on SM86
- ✅ Greedy output is logically coherent (manual inspection)
- ✅ KL divergence vs reference ≤ 0.005
---

## 4. Phase 2: Performance Optimization

### 4.1 Goal

Optimize throughput and latency of the SM86 port by leveraging existing Strata PR #8149 components.

### 4.2 Tasks

| # | Task | Source | Difficulty | Estimate | Impact |
|---|---|---|---|---|---|
| 2.1 | MMVQ IL tables SM86 | `Strata/engine/src/kernels/cuda/native_mmvq.cu`, lines 4030–4037 (`kIlRows_861`) | Medium | 3d | +1–4% decode projections |
| 2.2 | Fused QSA attention output gate + FP16 epilogue | Commit `a19e29c38` — SM80+ | Low | 1d | ~20 μs per window |
| 2.3 | Expert cache optimization for 24GB VRAM | `VRAM_BUDGET.md`, section 4.1 | Medium | 2–3d | Better hit rate |
| 2.4 | PLE table mmap strategy with prefetching | `qwengine/src/io/ple_store.cpp`; `README.md`, line 13 | Medium | 2d | PLE latency reduction |
| 2.5 | QSA_ROWS optimization (queries in registers) | `Strata/docs/QSAROWS.md` — -33% at T=4 on RTX 3060 | Low | 1–2d | -33% block_scores |
| 2.6 | Benchmark and profiling after optimizations | `qwengine-bench`, `qwengine-profile` | Low | 1d | — |

### 4.3 Key Details

**PLE table mmap:** ✅ PLE table (19.07 GiB) will not fit on RTX 3090. Leverage existing `mmap` mechanism + multi-threaded worker pool + 8-row prefetch (`QWENGINE_PLE_PREWARM`).  
🔶 DDR5 bandwidth on Ryzen 7 7700 (~50 GB/s) is sufficient: 2048 B/token × ~400 tok/s = ~0.8 MB/s — negligibly small relative to bandwidth.

**MMVQ IL:** ✅ `kIlRows_861` measured on RTX 3090 (82 SMs). Bitwise identical with plain kernels (`MMVQ_IL_TABLE.md`).

### 4.4 Success Criteria

- ✅ Decode throughput ≥ 200 tok/s (without speculative decoding)
- ✅ Step latency T=1 ≤ 5,000 μs
- ✅ VRAM usage ≤ 23 GiB at 32K context

---

## 5. Phase 3: Speculative Decoding

### 5.1 Goal

Port speculative decoding (DFlash2 and MTP) to SM86, maintaining bit-exact greedy parity.

### 5.2 Tasks

| # | Task | Source | Difficulty | Estimate |
|---|---|---|---|---|
| 3.1 | Port DFlash2 drafter (BF16) | `qwengine/src/kernels/dflash/dflash.h`, lines 25–44; ✅ COMPATIBLE (`KERNEL_COMPATIBILITY_MATRIX.md`, section 10) | Low | 1–2d |
| 3.2 | Software FP8 decode for DFlash2 supplement | `dflash_score_supplement_fp8_kernel` — `__nv_fp8x2_e4m3` (SM89+), line 184 | Medium | 2d |
| 3.3 | MTP draft layer | `qwengine/src/kernels/mtp/mtp.cu` — ✅ COMPATIBLE, PDL stubs | Low | 1d |
| 3.4 | Correctness verification (greedy parity) | diff = 0 between `--spec none` and `--spec auto` | Medium | 1–2d |
| 3.5 | Benchmark acceptance rates and throughput gains | `qwengine-bench --spec auto -r 3` | Low | 1d |

### 5.3 Key Observations

✅ **DFlash2 is portable to SM86** (`DISCOVERY.md`, section 5.2) — uses exclusively BF16, no Blackwell instructions.  
✅ **CUDA-graph capturable launchers** (`dflash.h`, lines 1–13) — eliminate kernel launch overhead without PDL.  
Only exception: `dflash_score_supplement_fp8_kernel` (lines 775–849) — requires software FP8 decode.

### 5.4 Success Criteria

- ✅ Bit-exact greedy parity: diff = 0
- ✅ DFlash2 acceptance rate ≥ 3.0 a/r
---

## 6. Phase 4: Multi-GPU

### 6.1 Goal

Implement layer split between RTX 3090 (SM86) and RTX 5060 Ti (SM120).

### 6.2 Tasks

| # | Task | Difficulty | Estimate |
|---|---|---|---|
| 4.1 | Multi-GPU layer split configuration | Medium | 2–3d |
| 4.2 | Expert cache distribution per GPU | Medium | 2d |
| 4.3 | Activation transfer over PCIe (no P2P) | Low | 1–2d |
| 4.4 | Multi-GPU throughput benchmark | Low | 1d |
| 4.5 | Layer split optimization | Medium | 1–2d |

### 6.3 Proposed Layer Split

✅ **Source:** `VRAM_BUDGET.md`, sections 5.1–5.2:

| GPU | Layers | Weights | KV cache (32K) | Expert cache | Total |
|---|---|---|---|---|---|
| RTX 3090 (24 GB) | 0–23 (24 layers) | ~12 GiB | ~0.2 GiB | ~5 GiB | ~20.2 GiB ✅ |
| RTX 5060 Ti (16 GB) | 24–39 (16 layers) | ~8 GiB | ~0.12 GiB | ~3.5 GiB | ~13.0 GiB ✅ |

### 6.4 Proof of Concept Without P2P

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 91–116 — 2× V100: 101.7 tok/s chat decode via PCIe layer split.  
✅ **Overhead:** ~4 KiB per layer boundary × PCIe Gen4 x16 (~32 GB/s) = ~0.1 μs (`VRAM_BUDGET.md`, section 5.4).

### 6.5 Success Criteria

- ✅ Model runs on dual-GPU with layer split
- ✅ Decode throughput ≥ 80 tok/s
- ✅ VRAM headroom ≥ 2 GiB on both GPUs
- ✅ Numerical correctness identical to single-GPU

---

## 7. Phase 5: Validation and Tuning

### 7.1 Goal

Full correctness validation, edge case tuning, documentation, and packaging.

### 7.2 Tasks

| # | Task | Difficulty | Estimate |
|---|---|---|---|
| 5.1 | Full numerical test suite (see `BENCHMARK_PROTOCOL.md`) | Medium | 2–3d |
| 5.2 | Performance tuning: kernel fusion, memory layout | High | 2–3d |
| 5.3 | Edge case testing: long contexts (128K+), various batch sizes | Medium | 1–2d |
| 5.4 | Documentation and packaging | Low | 1d |

### 7.3 Validation Tests

| Category | Tests | Threshold |
|---|---|---|
| Correctness | Greedy parity, KL divergence, top-1 agreement | Exact / ≤0.005 / ≥95% |
| Strata parity | mmvq_il_parity, gdn_harness, qsa_rows_bench | Bitwise / FP64 oracle |
| Performance | Decode tok/s, step latency, VRAM usage | ≥200 tok/s / ≤5000 μs / ≤23 GiB |
| Edge cases | Needle-in-haystack 4K/16K/32K, 256K context | All PASS |

### 7.4 Success Criteria

- ✅ All numerical tests PASS
- ✅ Needle-in-haystack 100% (12/12 sanity checks)
---

## 8. Risk and Dependencies Matrix

### 8.1 Key Risks from Discovery

| # | Risk | Source | Severity | Phase | Mitigation |
|---|---|---|---|---|---|
| R1 | NVFP4 software decode performance on SM86 | `KERNEL_COMPATIBILITY_MATRIX.md`, section 3 | 🔴 Critical | 1 | ✅ Proof: Strata achieves 89% DRAM BW (`NVFP4.md`, line 270) — software is not the bottleneck |
| R2 | PLE table (19.07 GiB) does not fit in VRAM | `qwengine/README.md`, line 13; `VRAM_BUDGET.md` section 2.3 | 🔴 Critical | 1–2 | mmap + DDR5 prefetch; existing mechanism (`QWENGINE_PLE_PREWARM`) |
| R3 | PDL removal → 5–15% throughput loss | `KERNEL_COMPATIBILITY_MATRIX.md`, line 350 | 🟡 Medium | 1 | CUDA graphs eliminate launch overhead; no impact on correctness |
| R4 | Thread Block Clusters removal from `gr_norm_down_kernel` | `qwengine/src/kernels/gr/gr.cu`, line 190 | 🟡 Medium | 1 | Global memory reduction; 🔶 ~10–20% slowdown estimate |
| R5 | `cuda_fp8.h` / `cuda_fp4.h` type availability on SM86 | `KERNEL_COMPATIBILITY_MATRIX.md`, "Blocker 5" | 🟡 Medium | 0–1 | Phase 0 verifies; fallback: software decode |
| R6 | VRAM overflow RTX 3090 with long context | `VRAM_BUDGET.md`, section 4.1 | 🟡 Medium | 2–4 | Expert cache tuning; KV quantization; multi-GPU |

### 8.2 Dependencies Between Phases

```
Phase 0 ─────────────────────────────────────────────┐
                                                      │
Phase 1 ──┬──→ Phase 2 ──┬──→ Phase 3 ──┐            │
          │              │              ├──→ Phase 4 ──┼──→ Phase 5
          │              └──────────────┘              │
          └────────────────────────────────────────────┘
```

- **Phase 2** and **Phase 3** can be partially parallel (different modules)
- **Phase 4** requires stable single-GPU (Phases 1+2)
- **Phase 5** requires all preceding phases

### 8.3 Fallback Strategies

| Scenario | Fallback |
|---|---|
| Software NVFP4 decode unachievable | GGUF Q4_K_M + llama.cpp backend (Option D, `AMPERE_PORT_ARCHITECTURE.md` section 5) |
| VRAM overflow on RTX 3090 | Multi-GPU layer split (Phase 4 becomes mandatory) |
| `<cuda_fp8.h>` does not work | Software FP8 decode; or `--dense bf16` mode |
| DFlash2 not portable | MTP speculative decoding only; or no speculation |

---

## 9. Timeline Summary

| Week | Phase | Milestones |
|---|---|---|
| 1 | 0 + start 1 | Environment verified; CMakeLists modified; PDL stubs ready |
| 2–3 | 1 | Software NVFP4 decode implemented; `gr_norm_down_kernel` rewritten |
| 3–4 | 1 (completion) | Model generates correct tokens on SM86; KL divergence ≤ 0.005 |
| 4–5 | 2 | MMVQ tables, QSA_ROWS, expert cache tuning, PLE mmap |
| 5–6 | 3 | DFlash2 ported; greedy parity verified; acceptance rates measured |
| 6–7 | 4 | Dual-GPU layer split working; throughput ~100 tok/s |
| 7–8 | 5 | Full validation PASS; documentation ready |

---

> **Document generated based on source code audit of `qwengine/` and `Strata/`.**  
> All line citations verified by file reading.  
> Hypotheses marked 🔶 require further verification before implementation.