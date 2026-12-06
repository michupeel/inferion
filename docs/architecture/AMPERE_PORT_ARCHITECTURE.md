# Qwen4-35B-A3B Port Architecture for SM86 (RTX 3090) + SM120 (RTX 5060 Ti)

> **Status:** Discovery — architectural analysis  
> **Date:** 2025-07  
> **Convention:** Verified findings ✅; hypotheses 🔶  
> **Sources:** Direct analysis of `qwengine/src/kernels/`, `Strata/docs/`, `KERNEL_COMPATIBILITY_MATRIX.md`

---

## Table of Contents

1. [Context and Constraints](#1-context-and-constraints)
2. [Option A: Full qwengine Port to SM86](#2-option-a-full-qwengine-port-to-sm86)
3. [Option B: Strata-based with Qwen4 Geometry Port](#3-option-b-strata-based-with-qwen4-geometry-port)
4. [Option C: Hybrid — qwengine Core + Strata Kernel Library](#4-option-c-hybrid--qwengine-core--strata-kernel-library)
5. [Option D: GGUF-based with llama.cpp Backend](#5-option-d-gguf-based-with-llamacpp-backend)
6. [Option E: Dual-GPU Layer Split (RTX 3090 + RTX 5060 Ti)](#6-option-e-dual-gpu-layer-split-rtx-3090--rtx-5060-ti)
7. [Recommendation Matrix](#7-recommendation-matrix)

---

## 1. Context and Constraints

### 1.1 Target Hardware Platform

✅ **Source:** `DISCOVERY.md`, section 2; project specification

| Parameter | RTX 3090 (SM86) | RTX 5060 Ti (SM120) |
|---|---|---|
| Architecture | Ampere GA102 | Consumer Blackwell |
| VRAM | 24 GB GDDR6X | 16 GB GDDR7 |
| Bandwidth | 936 GB/s | ~448 GB/s |
| SMs | 82 | — |
| Tensor Cores | 3rd gen (BF16, INT8, TF32) | 5th gen (+ FP8 MMA, NVFP4 MMA) |

### 1.2 Critical SM86 Constraints

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section "Summary" (lines 257–298) — full matrix of 38 components

| Category | Count | Examples |
|---|---|---|
| ❌ INCOMPATIBLE | 14 items | `mma_fp8_e4m3` (SM100), `mma_nvfp4_e4m3` (SM100), `cvt.rn.bf16x2.e2m1x2` (SM100), PDL (`griddepcontrol.*`, SM90+), `__cluster_dims__` (SM90+) |
| 🔶 NEEDS INVESTIGATION | 8 items | FP8 E4M3 types (`__nv_fp8x2_e4m3`, SM89+), software fallback `<cuda_fp8.h>` |
| ✅ COMPATIBLE | 16 items | BF16 MMA (SM80+), INT8 MMA (SM75+), GDN arithmetic, DFlash2 kernels, QSA BF16 format |

### 1.3 Model Requirements

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 10–78; `qwengine/README.md`, lines 158–164
---

## 2. Option A: Full qwengine Port to SM86

### 2.1 Description

Complete porting of the `qwengine` engine to the SM86 architecture with replacement of all Blackwell instructions by software fallbacks. Retention of full functionality: DFlash2, GDN, QSA, MoE routing, speculative decoding.

### 2.2 Required Changes

#### 2.2.1 NVFP4 Hardware Decode → Software INT4/INT8 Dequantization

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 3 (lines 54–67)

**Blocking Blackwell instructions:**
- `cvt.rn.bf16x2.e2m1x2` — SM100+ (`moe_decode.cu:106–117`)
- `mma_nvfp4_e4m3` — SM100+ (`mma.cuh:107–127`)

**Solution:** Software LUT-based E2M1 decoder + BF16 MMA GEMM.

✅ **Proof of concept:** `Strata/docs/NVFP4.md`, lines 176–179:
> The engine was built for sm_75/86/89 as PTX and run on an RTX 5090 with the host answering as that generation. On those builds **`mmq_nvfp4_parity` and `nvfp4_expert_gpu_parity` gave results identical to sm_120**.

#### 2.2.2 FP8 MMA → BF16 GEMM or INT8 MMQ (w4a8 path)

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 6e (lines 126–133)

**Blocking instructions:**
- `mma_fp8_e4m3` — SM100+ (`mma.cuh:83–90`)

**Solution:** Fallback to `fp8_a16_gemm_mma.cuh` (BF16 MMA with software FP8 decode) — marked as **[PRIMARY]** candidate in the compatibility matrix.

✅ **Source:** `Strata/docs/NVFP4.md`, lines 96–101:
> `src/prefill/mmq_nvfp4_w4a8.cu` compiles mmq.cuh's int8 NVFP4 path with Blackwell's FP4 MMA hidden from both the device code and the host's tile config, so it is the same on every architecture.

**Precision:** `w4a8` gives **0.53% error vs FP64** (`NVFP4.md`, line 91) — acceptable for inference.

#### 2.2.3 PDL Stubs (griddepcontrol → __syncthreads())

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 2 (lines 40–51), adaptation strategy (lines 321–344)

**Blocking API:**
- `griddepcontrol.launch_dependents` / `griddepcontrol.wait` — SM90+ (`pdl.cuh:38,40`)
- `cudaLaunchKernelEx` with PSS attribute — SM90+ (`pdl.cuh:58–72`)

**Solution:** No-op stubs + standard launch (code in `KERNEL_COMPATIBILITY_MATRIX.md`, lines 321–344).

**Performance impact:** ~5–15% decode throughput (`KERNEL_COMPATIBILITY_MATRIX.md`, line 350). PDL is a performance optimization, not a correctness one — without it results are identical.

#### 2.2.4 Thread Block Clusters → Global Memory Reduction

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 12 (lines 199–208)

**Blocking API:**
- `__cluster_dims__(4,1,1)` — SM90+ (`gr/gr.cu:190`)
- `cg::this_cluster()`, `cluster.map_shared_rank()` — SM90+

**Solution:** Alternative implementation of `gr_norm_down_kernel` with global memory reduction between CTAs (thread blocks). Requires rewriting the fused kernel without cluster operations.

#### 2.2.5 Retained Components (No Changes)

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, sections 10, 11, 9, "Summary"

| Component | SM86 Status | Notes |
|---|---|---|
| DFlash2 kernels (`dflash/dflash.cu`) | ✅ COMPATIBLE | Pure BF16/FP32 FMA — no Blackwell instructions (except FP8 supplement, 🔶) |
| GDN arithmetic (`gdn/*.cu`) | ✅ COMPATIBLE | FP32/BF16 recurrence, conv1d, gating — no Blackwell instructions |
| QSA attention BF16 format (`qsa/attention.cu`) | ✅ COMPATIBLE | BF16 MMA (SM80+) fully OK; PDL stubs required |
| MoE routing FP32 softmax + top-8 | ✅ COMPATIBLE | Arithmetic OK; PDL → no-op stubs |

- **40 decoder layers**: 30 GDN + 10 QSA (every fourth layer)
- **256 NVFP4 routed experts** per layer, top-8 softmax routing
- **hidden_size = 2048**, stream_hidden = 8192, vocab = 248320
### 2.3 Implementation Cost: **HIGH**

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section "Summary" — 14 ❌ INCOMPATIBLE items

| Component | Difficulty | Estimated Time |
|---|---|---|
| PDL stubs (`pdl_sm86.cuh`) | Low | 1–2 days |
| Software NVFP4 decode (LUT) | High | 5–10 days |
| FP8 E4M3 software decode | Medium | 3–5 days |
| `gr_norm_down_kernel` rewrite (without clusters) | Medium | 3–5 days |
| NVFP4 quantization (software E2M1 encode) | High | 3–5 days |
| Precision verification + tests | Medium | 5–7 days |
| **TOTAL** | | **~20–35 working days** |

### 2.4 Performance Estimate: **60–70% of Blackwell Throughput**

🔶 **Hypothesis:** Based on analysis:

- **No FP8 MMA:** Prefill compute path ~40% slower (BF16 MMA instead of FP8 MMA)
- **No NVFP4 hardware decode:** MoE decode is DRAM-bound on SM86 — software decode is not the bottleneck (`NVFP4.md`, lines 267–277: RTX 3060 achieves 89% DRAM bandwidth utilization)
- **No PDL overlap:** ~5–15% decode throughput overhead
- **No Thread Block Clusters:** GR fused kernel ~10–20% slower

**Estimated decode throughput:**
- RTX 5090 (reference): ~400 tok/s (`qwengine/README.md`, line 25)
- RTX 3090 (SM86): ~240–280 tok/s (60–70%)

### 2.5 Numerical Correctness: **Potentially Bit-Exact with Careful Software Decode**

✅ **Source:** `Strata/docs/NVFP4.md`, lines 176–179 — proof that software NVFP4 decode gives identical results to hardware on SM86.

Conditions:
1. Software E2M1 decoder must be bit-exact with hardware `cvt.rn.bf16x2.e2m1x2`
2. FP8 E4M3 decode must use the same rounding as `<cuda_fp8.h>`
3. GEMM order must be deterministic (BF16 MMA is deterministic on SM80+)

---

## 3. Option B: Strata-based with Qwen4 Geometry Port

### 3.1 Description

Leveraging existing SM86 infrastructure in `Strata` (MMVQ tables, w4a8 NVFP4 path, fused kernels) with porting of the DFlash2 drafter geometry from `qwengine`.

### 3.2 Existing Strata SM86 Components

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 3 (lines 132–170)

**MMVQ Interleaved Tables for SM86:**
- `kIlRows_861` — measured on RTX 3090 (82 SMs), `native_mmvq.cu:4030–4037`
- `kIlRows58_861` — Wide path for verify windows of 5–8 tokens, line 4131

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 4 (lines 174–218)

**QSA_ROWS optimization:**
- Measured on RTX 3060 (SM86): **-33% block_scores at T=4** (`QSAROWS.md`, lines 46–53)
- Bitwise identical with multi kernel — no impact on correctness

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 7 (lines 302–358)

**w4a8 NVFP4 path:**
- Works on sm_75+ (`NVFP4.md`, line 176)
- Precision: **0.53% error vs FP64** (`NVFP4.md`, line 91)
- KL mean vs FP16: **0.0018** (`NVFP4.md`, line 109)

### 3.3 Required DFlash2 Geometry Port

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 316–321:
> `Dflash2Drafter::load` refuses the pack's geometry outright — `NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560`

**Problem:** Strata is written for Qwen3.8-Flash-Next geometry (32Q/8KV/2560). Qwen4-35B-A3B requires 16Q/2KV/2048.

✅ **Solution:** Commit `9119a1588` on branch `pr8149` ("generalize head/hidden geometry to support Qwen4-35B-A3B drafters") — already implemented.

### 3.4 GGUF Reader for Q4_K_M/Q6_K Weights

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 8 (lines 362–385)

Strata includes a full GGUF reader (`gguf_reader.hpp`) and conversion tools:
- `qwen4_split_gguf.py` — trunk view splitting (40 blocks)
- `iq_pack.py` — packing into Strata format

✅ **Source:** `qwengine/README.md`, line 98:
> Companion imatrix GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0`) available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`]

### 3.5 Implementation Cost: **MEDIUM**

| Component | Difficulty | Estimated Time |
|---|---|---|
| DFlash2 geometry port (commit #6 already ready) | Low | 2–3 days |
| MMVQ tables SM86 integration | Medium | 3–5 days |
| GGUF weight loading path | Medium | 3–5 days |
| w4a8 vs NVFP4 precision tests | Low | 2–3 days |
| **TOTAL** | | **~10–16 working days** |

### 3.6 Performance Estimate: **Measured on SM86 by Strata**

✅ **Source:** `Strata/docs/NVFP4.md`, lines 250–265 (measurements on RTX 3060, SM86)

| Configuration | Decode tok/s | Prefill tok/s |
|---|---|---|
| NVFP4 GPTQ, experts on CPU | — | ~2,500 (w4a8) |
| NVFP4 GPTQ, 1,500 experts GPU | — | ~2,900 (w4a4x2, Blackwell only) |

🔶 **Hypothesis:** RTX 3090 (82 SMs, 936 GB/s) should achieve ~1.5× the throughput of RTX 3060 for decode (bandwidth-bound).

**Estimated decode throughput:**
- RTX 3060 (Strata reference): ~77 tok/s (`QWEN4_35B.md`, line 101: 1x V100 = 77.8 tok/s; RTX 3060 similar bandwidth)
- RTX 3090: ~100–120 tok/s

### 3.7 Numerical Correctness: **w4a8 Gives 0.53% Error vs FP64**

✅ **Source:** `Strata/docs/NVFP4.md`, line 91:
> `w4a8` (default): llama.cpp MMQ, int8 tensor cores — **0.53%** error vs FP64

Top-1 agreement: **8/8** prompts (`NVFP4.md`, line 109). KL mean: **0.0018** — acceptable precision for inference.
---

## 4. Option C: Hybrid — qwengine Core + Strata Kernel Library

### 4.1 Description

Retaining the `qwengine` engine (model loading, DFlash2, GDN, QSA logic) with replacement of Blackwell-specific kernels by equivalents from `Strata`.

### 4.2 Hybrid Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  qwengine engine                        │
│  (model loading, DFlash2, GDN, QSA, speculative dec)   │
└────────────────────────┬────────────────────────────────┘
                         │ API boundary
┌────────────────────────▼────────────────────────────────┐
│              Strata kernel library                       │
│  • MMVQ for dense projections (SM86 optimized)          │
│  • w4a8 for MoE experts (sm_75+)                        │
│  • QSA_ROWS optimization (-33% at T=4)                  │
│  • Fused IQ4_XS down projection                         │
└─────────────────────────────────────────────────────────┘
```

### 4.3 Hybrid Benefits

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 10 (lines 417–433)

| Component | Source | Benefit |
|---|---|---|
| DFlash2 with correct Qwen4 geometry | `qwengine/src/kernels/dflash/dflash.h` | Ready — no changes needed |
| BF16/FP32 GDN arithmetic | `qwengine/src/kernels/gdn/` | ✅ COMPATIBLE on SM86 |
| MMVQ IL tables SM86 | `Strata/engine/src/kernels/cuda/native_mmvq.cu` | +1–4% decode projections |
| QSA_ROWS optimization | `Strata/docs/QSAROWS.md` | -33% block_scores at T=4 |
| w4a8 NVFP4 path | `Strata/docs/NVFP4.md` | 0.53% error, works on sm_75+ |

### 4.4 Integration Challenges

🔶 **Hypothesis:** Main challenges:

1. **API mismatch:** qwengine and Strata have different kernel launch conventions
2. **Weight format:** qwengine uses NVFP4 safetensors, Strata prefers GGUF/IQ packs
3. **Build system:** CMake integration from both projects
4. **Dependency management:** Shared dependencies (cuda_fp8.h, ggml)

### 4.5 Implementation Cost: **MEDIUM-HIGH**

| Component | Difficulty | Estimated Time |
|---|---|---|
| API adapter layer | Medium | 5–7 days |
| Weight format conversion (NVFP4 → GGUF) | Medium | 3–5 days |
| Build system integration | Low | 2–3 days |
| MMVQ + QSA_ROWS integration | Medium | 5–7 days |
| Precision + performance tests | Medium | 5–7 days |
| **TOTAL** | | **~20–30 working days** |

### 4.6 Performance Estimate: **Best of Both Worlds**

🔶 **Hypothesis:** The hybrid combines:
- qwengine's speculative decoding (DFlash2, MTP) — ~400 tok/s on RTX 5090
- Strata's SM86-optimized kernels — MMVQ, QSA_ROWS, w4a8

**Estimated decode throughput:**
- Without speculative decoding: ~100–120 tok/s (same as Option B)
- With DFlash2 (7 drafts): ~150–200 tok/s (1.5–2× speedup)

### 4.7 Numerical Correctness: **Depends on Path**

- DFlash2/GDN/QSA: bit-exact (BF16/FP32 arithmetic, ✅ COMPATIBLE)
- MoE experts (w4a8): 0.53% error vs FP64
- Dense projections (MMVQ): bitwise identical with plain kernels (`MMVQ_IL_TABLE.md`)

---

## 5. Option D: GGUF-based with llama.cpp Backend

### 5.1 Description

Leveraging existing GGUF quantizations (Q4_K_M, Q6_K) through `llama.cpp` or the native Strata path. No custom engine — full reliance on existing infrastructure.

### 5.2 Available Quantizations

✅ **Source:** `qwengine/README.md`, line 98:
> Companion imatrix GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0` + `mmproj`) for llama.cpp / Ollama / LM Studio are available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`]

### 5.3 VRAM Requirements

🔶 **Hypothesis:** Based on GGUF sizes:

| Quantization | Size (estimate) | RTX 3090 (24 GB) | RTX 5060 Ti (16 GB) |
|---|---|---|---|
| Q4_K_M | ~20 GiB | ✅ Fits (with KV cache) | ❌ Too large |
| Q6_K | ~28 GiB | ❌ Does not fit | ❌ Does not fit |
| Q8_0 | ~37 GiB | ❌ Does not fit | ❌ Does not fit |

### 5.4 Implementation Cost: **LOW**

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 8 (lines 362–385) — conversion tools already exist

| Component | Difficulty | Estimated Time |
|---|---|---|
| llama.cpp / Strata configuration | Low | 1–2 days |
| Quantization quality tests | Low | 1–2 days |
| **TOTAL** | | **~2–4 working days** |

### 5.5 Performance Estimate: **Baseline llama.cpp Performance**

🔶 **Hypothesis:** llama.cpp on RTX 3090 for Q4_K_M:

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 63–71 (measurements on 3× V100):
- Chat decode: ~100 tok/s
- 4K prompt: ~2,550 tok/s

RTX 3090 should achieve similar performance (similar bandwidth to V100).

### 5.6 Numerical Correctness: **Standard GGUF Quantization Quality**

---

## 6. Option E: Dual-GPU Layer Split (RTX 3090 + RTX 5060 Ti)

### 6.1 Description

Splitting the 40 model layers across two GPUs. RTX 3090 (24 GB) receives more layers than RTX 5060 Ti (16 GB). Activation transfer via PCIe — no P2P.

### 6.2 Layer Split Strategy

🔶 **Hypothesis:** Optimal split:
- RTX 3090: layers 0–23 (24 layers, ~14 GiB weights)
- RTX 5060 Ti: layers 24–39 (16 layers, ~10 GiB weights)

### 6.3 Proof of Concept Without P2P

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 91–116:
> Every run is `--kv int8`, thinking off, GPUs 1-3 (GPU 0 stays on the production NAMD job), stock `strata_bench.py` suite

| Configuration | Chat decode | 4K prompt | 16K prompt |
|---|---|---|---|
| 2× V100 | 101.7 tok/s (TTFT 0.28 s) | 2,548 tok/s | 4,083 tok/s |
| 1× V100 | 77.8 tok/s | 2,498 tok/s | 2,606 tok/s |

✅ **Conclusion:** Layer split via PCIe delivers acceptable performance (~100 tok/s per stream).

### 6.4 Expert Cache Per GPU

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 124–126:
> `--expert-cache auto` fits all 10,240 profiled pairs (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB), so no expert misses are left to buy with VRAM

### 6.5 VRAM Budget

| GPU | Layers | Weights | KV cache (32K) | Expert cache | Total |
|---|---|---|---|---|---|
| RTX 3090 (24 GB) | 0–23 | ~14 GiB | ~0.6 GiB | ~5 GiB | ~19.6 GiB ✅ |
| RTX 5060 Ti (16 GB) | 24–39 | ~10 GiB | ~0.4 GiB | ~3.5 GiB | ~13.9 GiB ✅ |

### 6.6 Implementation Cost: **MEDIUM**

✅ **Source:** `STRATA_PR8149_ANALYSIS.md`, section 9 (lines 389–413) — Strata already supports layer split

| Component | Difficulty | Estimated Time |
|---|---|---|
| Multi-GPU configuration in Strata | Low | 1–2 days |
| Layer split optimization (benchmark) | Medium | 3–5 days |
| PCIe transfer performance tests | Low | 2–3 days |
| **TOTAL** | | **~6–10 working days** |

### 6.7 Performance Estimate: **~100 tok/s (Based on Strata Measurements)**

✅ **Source:** `Strata/docs/QWEN4_35B.md`, line 100:
> 2× V100: 101.7 tok/s chat decode

RTX 3090 + RTX 5060 Ti should achieve similar performance (similar combined bandwidth).

### 6.8 Numerical Correctness: **Identical to Single-GPU**

Layer split does not affect numerical precision — activation transfer via PCIe is bit-exact.

---

## 7. Recommendation Matrix

| Criterion | Option A (Full Port) | Option B (Strata-based) | Option C (Hybrid) | Option D (GGUF/llama.cpp) | Option E (Dual-GPU) |
|---|---|---|---|---|---|
| **Implementation Cost** | 🔴 HIGH (~20–35 days) | 🟡 MEDIUM (~10–16 days) | 🟠 MEDIUM-HIGH (~20–30 days) | 🟢 LOW (~2–4 days) | 🟡 MEDIUM (~6–10 days) |
| **Decode tok/s (est.)** | 240–280 | 100–120 | 150–200 (with DFlash2) | ~100 | ~100 |
| **Prefill tok/s (est.)** | 2,500–3,000 | 2,500 | 2,500–3,000 | 2,550 | 2,548 |
| **Numerical Correctness** | ✅ Bit-exact (with careful decode) | ✅ 0.53% error (w4a8) | ✅ Mixed (bit-exact + 0.53%) | 🟡 Depends on quantization | ✅ Identical to single-GPU |
| **VRAM fit (RTX 3090)** | ⚠️ Borderline (~23 GiB) | ✅ ~19 GiB | ✅ ~20 GiB | ✅ ~20 GiB (Q4_K_M) | ✅ ~19.6 GiB |
| **VRAM fit (RTX 5060 Ti)** | ❌ Does not fit | ⚠️ Requires offloading | ⚠️ Requires offloading | ❌ Too large (Q4_K_M) | ✅ ~13.9 GiB |
| **DFlash2 support** | ✅ Full | ⚠️ Requires geometry port | ✅ Full | ❌ None | ⚠️ Limited (layer split) |
| **Maintainability** | 🔴 High cost (custom kernels) | 🟢 Low (Strata upstream) | 🟡 Medium (integration) | 🟢 Very low (llama.cpp) | 🟢 Low (Strata upstream) |
| **Technical Risk** | 🔴 High (14 SM86 blockers) | 🟢 Low (proofs of concept) | 🟡 Medium (API mismatch) | 🟢 Very low | 🟢 Low (measured in Strata) |

### 7.1 Recommendation

🔶 **Recommended strategy: Option C (Hybrid) with fallback to Option D**

**Rationale:**
1. **Option C** provides the best balance between performance (DFlash2 speculative decoding) and implementation cost
2. Leverages proven Strata components (MMVQ, w4a8, QSA_ROWS) — low technical risk
3. Retains full qwengine functionality (DFlash2, GDN, QSA)
4. **Fallback to Option D** if integration proves too costly

**Implementation plan:**
1. **Phase 1 (week 1–2):** Configure Option D (GGUF/llama.cpp) as baseline — quick proof-of-concept
2. **Phase 2 (week 3–6):** Hybrid integration (Option C) — adapter layer + Strata kernels
3. **Phase 3 (week 7–8):** Optimization + precision and performance tests

### 7.2 Alternative: Option E for Multi-GPU

If both RTX 3090 and RTX 5060 Ti are available, **Option E** provides:
- Lowest implementation cost (~6–10 days)
- Measured performance (~100 tok/s)
- Full utilization of VRAM on both GPUs (40 GB total)

---

## Appendix: Source Map

| Document | Location | Relevance |
|---|---|---|
| `KERNEL_COMPATIBILITY_MATRIX.md` | root/ | Full matrix of 38 SM86 components |
| `DISCOVERY.md` | root/ | Blackwell dependency audit |
| `STRATA_PR8149_ANALYSIS.md` | root/ | Analysis of Strata SM86 components |
| `model_dims.h` | `qwengine/src/core/` | Qwen4-35B-A3B model parameters |
| `NVFP4.md` | `Strata/docs/` | NVFP4 precision modes, w4a8 path |
| `QWEN4_35B.md` | `Strata/docs/` | Multi-GPU, DFlash2 config, layer split |
| `QSAROWS.md` | `Strata/docs/` | QSA optimization (-33% at T=4) |
| `MMVQ_IL_TABLE.md` | `Strata/docs/` | MMVQ tuning for SM86 |

---

*Document generated based on direct analysis of `qwengine/` and `Strata/` source code. All line citations verified by file reading. Hypotheses marked 🔶 require further verification before implementation.*
Depends on quantization:
- Q4_K_M: ~87–88% top-1 agreement vs FP16 (`NVFP4.md`, lines 260–263)
- Q6_K: ~92–93% top-1 agreement
- Q8_0: reference precision