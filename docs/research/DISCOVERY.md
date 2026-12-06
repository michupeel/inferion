# DISCOVERY — Porting QWENGINE to SM86 (RTX 3090) and SM120 (RTX 5060 Ti)

> **Status:** Discovery / Audit — no implementation  
> **Audit date:** 2025-07  
> **Sources:** Direct analysis of `qwengine/` and `Strata/` code  
> **Convention:** Verified findings marked ✅; hypotheses marked 🔶

---

## Table of Contents

1. [Qwen4-35B-A3B Model Architecture](#1-qwen4-35b-a3b-model-architecture)
2. [Target Hardware Platform](#2-target-hardware-platform)
3. [Critical Blackwell Dependencies in qwengine](#3-critical-blackwell-dependencies-in-qwengine)
4. [Instructions Available on SM86 vs Missing](#4-instructions-available-on-sm86-vs-missing)
5. [DFlash2 Architecture in qwengine](#5-dflash2-architecture-in-qwengine)
6. [GDN Architecture in qwengine](#6-gdn-architecture-in-qwengine)
7. [VRAM Budget (RTX 5090 Reference)](#7-vram-budget-rtx-5090-reference)
8. [Licenses and Legal Compatibility](#8-licenses-and-legal-compatibility)
9. [Strata PR #8149 — Existing SM86 Components](#9-strata-pr-8149--existing-sm86-components)
10. [GGUF Support](#10-gguf-support)
11. [Multi-GPU without P2P](#11-multi-gpu-without-p2p)
12. [Risk Matrix and Open Questions](#12-risk-matrix-and-open-questions)

---

## 1. Qwen4-35B-A3B Model Architecture

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 10–78

The model is the core of the entire port — every architectural decision implies hardware requirements.

### 1.1 Global Parameters

| Parameter | Value | Notes |
|---|---|---|
| `hidden_size` | 2048 | Base hidden dimension |
| `hc_count` | 4 | Hyperconnection count |
| `stream_hidden` | 8192 | `hidden_size × hc_count` = 2048 × 4 |
| `vocab_size` | 248,320 | Large vocabulary — VRAM pressure for embeddings |

### 1.2 Decoder Layers (40 layers)

The model uses a **mixed design** applied alternately:

- **30 GDN layers** (Gated Dilated Network) — attention-free, recurrent
- **10 QSA layers** (Query-Sparse Attention) — every fourth layer (layers 4, 8, 12, …, 40)

```
Layer index:  0  1  2  3  4  5  6  7  8 ... 39
Type:         GDN GDN GDN QSA GDN GDN GDN QSA GDN ... (every 4th = QSA)
```

🔶 **HYPOTHESIS:** The 3:1 GDN:QSA ratio means that ~75% of decoder computation does not require attention — this is potentially advantageous for SM86, where the lack of FP8 MMA primarily affects QSA layers and MoE routing.

### 1.3 MoE (Mixture of Experts)

| Parameter | Value |
|---|---|
| Routed experts | 256 (NVFP4) |
| Routing | top-8 softmax |
| Intermediate dimension | 512 |
| Active per token | 8 out of 256 |

⚠️ **Critical:** Experts are quantized in **NVFP4** format — this is a format requiring `mma.sync.aligned.kind::mxf4nvf4.block_scale` instructions available exclusively on Blackwell (SM100+). See section 3.

### 1.4 PLE (Position-Lookup Embedding) n-gram injection

| Parameter | Value |
|---|---|
| Injected layer | Layer 1 |
| Heads | 16 |
| Dims per head | 128 |
| Format | FP8-E4M3 |

### 1.5 GDN — Attention-free Parameters

| Parameter | Value |
|---|---|
| QK heads | 16 |
| V heads | 32 |
| head_dim | 128 |
| conv_kernel | 4 |

### 1.6 QSA — Attention Parameters

| Parameter | Value |
|---|---|
| Q heads | 16 |
| KV heads | 2 |
| head_dim | 256 |
| rotary_dim | 64 |
| Indexer | block-4, top-512 |

---

## 2. Target Hardware Platform

✅ **Source:** Project brief (project documentation)

### 2.1 Target GPUs

| Parameter | RTX 3090 | RTX 5060 Ti |
|---|---|---|
| Architecture | Ampere | Blackwell (consumer) |
| Compute Capability | **SM86** | **SM120** |
| VRAM | **24 GB** GDDR6X | **16 GB** GDDR7 |
| Bandwidth | 936 GB/s | ~448 GB/s |
| Tensor Cores | 3rd generation | 5th generation |

🔶 **HYPOTHESIS:** RTX 3090 has >2× the bandwidth of the 5060 Ti, but significantly less VRAM advantage over the 5060 Ti (24 vs 16 GB). For a model requiring ~24 GiB on an RTX 5090 with PLE table (section 7), **neither of these GPUs will fit the full model without quantization or offloading**.

### 2.2 CPU/OS Platform

| Component | Value |
|---|---|
| CPU | AMD Ryzen 7 7700 (8C/16T, Zen4) |
| RAM | 64 GB DDR5 |
| OS | Windows 11 |

🔶 **HYPOTHESIS:** 64 GB DDR5 allows mmap of the PLE table (~19 GiB) and CPU-side KV cache overflow — but PCIe bandwidth on Ryzen 7 7700 (Gen5 x16 = ~64 GB/s, Gen4 x16 = ~32 GB/s) will be a bottleneck during active swapping.
---

## 3. Critical Blackwell Dependencies in qwengine

This is the **main risk section** for the port. Below are all identified locations in the code that directly use instructions unavailable on SM86.

### 3.1 Build System — Hard-coded SM120

✅ **Source:** `qwengine/CMakeLists.txt`, lines 6–13

The build system is configured exclusively for `sm_120a`. There are no variables or fallbacks for older architectures. Requires modification to add `CUDA_ARCHITECTURES` for SM86 (and/or SM120).

### 3.2 MMA — Tensor Core FP8/NVFP4 Instructions

✅ **Source:** `qwengine/src/kernels/common/mma.cuh`

| Line | Function | PTX Instruction | Architecture |
|---|---|---|---|
| 83–90 | `mma_fp8_e4m3` | `mma.sync.aligned.kind::f8f6f4.m16n8k32` | **Blackwell only (SM100+)** |
| 107–127 | `mma_nvfp4_e4m3` | `mma.sync.aligned.kind::mxf4nvf4.block_scale` | **Blackwell only** |
| 57–63 | `mma_f16_f16acc` | FP16 accumulation at 2× rate | **SM120 optimization only** |

⚠️ These are the **deepest dependencies** — the entire MoE expert path (NVFP4) and PLE injection (FP8-E4M3) rely on these instructions.

### 3.3 MoE Decode — Hardware NVFP4→BF16

✅ **Source:** `qwengine/src/kernels/moe/moe_decode.cu`

| Line | Function | PTX Instruction | Architecture |
|---|---|---|---|
| 106–117 | `bf16x2_from_e2m1x4` | `cvt.rn.bf16x2.e2m1x2` | **Blackwell only** — native hardware decode E2M1→BF16 |
| 119–138 | `decode_nvfp4` | (based on the above) | **Blackwell only** — native NVFP4→BF16 path |

🔶 **HYPOTHESIS:** The lack of hardware E2M1 decode requires implementing a software lookup-table decoder. Strata has experience with Q8_0/Q4_0 soft-decode on SM86 (section 9), which could serve as a starting point — but NVFP4 differs from GGUF quant formats.

### 3.4 Quantize — FP32→E2M1 Encode

✅ **Source:** `qwengine/src/kernels/linear/quantize.cu`

| Line | PTX Instruction | Architecture |
|---|---|---|
| 63 | `cvt.rn.satfinite.e2m1x2.f32` | **Blackwell only** — native FP32→E2M1 encoding |

### 3.5 QSA NVFP4 Codec

✅ **Source:** `qwengine/src/kernels/qsa/nvfp4_group16_codec.cuh`

| Line | Function | PTX Instruction | Architecture |
|---|---|---|---|
| 38–45 | `pack_nvfp4_e2m1x16` | `cvt.rn.satfinite.e2m1x2.f32` | **Blackwell only** |

### 3.6 PDL — Programmatic Dependent Launch

✅ **Source:** `qwengine/src/kernels/common/pdl.cuh`

| Line | Instruction | Architecture |
|---|---|---|
| 38–40 | `griddepcontrol.launch_dependents` / `griddepcontrol.wait` | **SM90+ (Hopper)** — NOT available on SM86 |

⚠️ PDL is used for kernel launch sequence optimization. On SM86, an alternative synchronization mechanism must be used (sequential launches or CUDA streams).

### 3.7 Blackwell Dependency Summary

```
┌─────────────────────────────────────────────────────────┐
│              BLACKWELL DEPENDENCY MAP                    │
├──────────────────┬──────────────┬───────────────────────┤
│ Component        │ File         │ Port Weight           │
├──────────────────┼──────────────┼───────────────────────┤
│ FP8 MMA          │ mma.cuh      │ 🔴 Critical (PLE)    │
│ NVFP4 MMA        │ mma.cuh      │ 🔴 Critical (MoE)   │
│ E2M1 decode HW   │ moe_decode   │ 🔴 Critical (MoE)   │
│ E2M1 encode HW   │ quantize     │ 🟡 Medium            │
│ NVFP4 codec      │ qsa/codec    │ 🟡 Medium            │
---

## 4. Instructions Available on SM86 vs Missing

### 4.1 Available on SM86 (Ampere) ✅

| Instruction | Type | Use in Project |
|---|---|---|
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | BF16 Tensor Core MMA | GDN arithmetic, DFlash2 |
| `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | FP16 Tensor Core MMA | Alternative to BF16 |
| `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` | INT8 Tensor Core MMA | Potential w4a8 MoE path (Strata) |
| `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` | TF32 Tensor Core MMA | FP32 proxy computation |
| `ldmatrix.sync.aligned` variants | Shared memory load | Data for MMA |
| `cp.async` | Asynchronous global→shared copy | Pipeline overlap |

### 4.2 NOT AVAILABLE on SM86 ❌

| Instruction | Architecture | Impact on Port |
|---|---|---|
| `mma.sync.aligned.kind::f8f6f4` | Blackwell (SM100+) | 🔴 No FP8 MMA — PLE injection requires alternative |
| `mma.sync.aligned.kind::mxf4nvf4.block_scale` | Blackwell | 🔴 No NVFP4 MMA — MoE expert path blocked |
| `cvt.rn.bf16x2.e2m1x2` | Blackwell | 🔴 No hardware decode E2M1→BF16 |
| `cvt.rn.satfinite.e2m1x2.f32` | Blackwell | 🟡 No hardware encode FP32→E2M1 (can be done in software) |
| `griddepcontrol.*` | SM90+ (Hopper) | 🟡 No PDL — requires sequential launches |
| FP16 accumulation at 2× rate | SM120 optimization | 🟢 Performance only — no impact on correctness |

### 4.3 Consequences for Port Architecture

🔶 **HYPOTHESIS — w4a8 strategy:** Instead of NVFP4 experts (requires Blackwell MMA), INT8 MMQ with GGUF Q8_0/Q4_0 quantization can be used, leveraging `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` available from SM75+. Strata PR #8149 already contains Q8_0 and Q4_0 TC kernel implementations for SM86 (section 9).

🔶 **HYPOTHESIS — PLE fallback:** PLE injection uses FP8-E4M3. On SM86, it is possible to:
1. Requalify PLE weights to BF16/FP16 (increased VRAM usage)
---

## 5. DFlash2 Architecture in qwengine

✅ **Source:** `qwengine/src/kernels/dflash/dflash.h`, lines 25–44

### 5.1 Parameters

| Parameter | Value |
|---|---|
| Type | 5-layer parallel drafter |
| block_size | 8 |
| Draft slots | 7 |
| KV cache | Sliding window ring, capacity 2048 |
| Hidden | 2048 |
| QHeads | 16 |
| KvHeads | 2 |
| HeadDim | 128 |
| Candidate selector | Rank-256, top-16 extraction |

### 5.2 Key Observations

✅ **All launchers are CUDA-graph capturable** — this is important for SM86, because CUDA graphs eliminate kernel launch overhead (which is particularly significant when PDL is not available).

✅ **DFlash2 uses exclusively BF16** — there are no Blackwell-specific instructions in the DFlash2 kernels themselves. This means that **DFlash2 is potentially portable to SM86 without arithmetic modifications**, provided:
- Compilation with `sm_86` instead of `sm_120a`
- Verification that there are no hidden dependencies through include chains

🔶 **HYPOTHESIS:** Strata PR #8149 contains commits specifically for DFlash2 on SM86:
- `"dflash2/cuda: support >8-row wide verify commits for --lookup-max-t 12/16"`
- `"dflash2/cuda: generalize head/hidden geometry to support Qwen4-35B-A3B drafters"`

This is strong evidence that DFlash2 has already been tested/decoded on SM86 in the context of Strata.

---

## 6. GDN Architecture in qwengine

✅ **Source:** `qwengine/src/kernels/gdn/gdn.h`, lines 46–63

### 6.1 Parameters

| Parameter | Value |
|---|---|
| Number of layers | 30 |
| QK heads | 16 |
| V heads | 32 |
| head_dim | 128 |
| Recurrent state | FP32 [48][128][128] per layer |
| VRAM per layer (state) | 3 MiB |
| VRAM per slot (state) | 108 MiB |
| Conv history | BF16 [3][10240] per layer |

### 6.2 Key Observations

✅ **No Blackwell-specific instructions** — GDN is pure FP32/BF16 arithmetic. This means that GDN kernels should be **directly portable to SM86**.
---

## 7. VRAM Budget (RTX 5090 Reference)

✅ **Source:** `qwengine/README.md`, lines 14, 36

### 7.1 Full Budget at 256K Context

| Component | VRAM | Notes |
|---|---|---|
| **Total** | **23.85 GiB** | At 256K context window |
| NVFP4 experts | 16.88 GiB | 40 layers × 256 experts |
| FP8 dense weights | 2.20 GiB | Dense layers (attention, FFN) |
| PLE table | 19.07 GiB | VRAM-resident on 48+ GB; mmap on 32 GB |
| DFlash2 overhead | ~0.44 GiB less than MTP | At 256K context |

### 7.2 Analysis for Target GPUs

⚠️ **RTX 3090 (24 GB):**
- NVFP4 experts: 16.88 GiB → must be reduced or quantized differently
- PLE table: 19.07 GiB → **will not fit** — requires mmap/DDR5 offload
- FP8 dense: 2.20 GiB → would need to be in BF16 (~4.4 GiB) on SM86
- 🔶 Estimated total without PLE (mmap): ~23+ GiB — **at the limit** of 24 GB VRAM

⚠️ **RTX 5060 Ti (16 GB):**
- Even without PLE table, experts alone (16.88 GiB) exceed VRAM
- 🔶 Requires aggressive quantization (Q4_0/Q8_0 GGUF style) or multi-GPU layer split

🔶 **HYPOTHESIS:** On RTX 3090, a realistic scenario would be:
1. GGUF Q4_K_M quantization of experts (~8-9 GiB instead of 16.88 GiB NVFP4)
2. PLE table in DDR5 via mmap (19 GiB RAM, not VRAM)
3. Dense weights in BF16 (~4.4 GiB)
---

## 8. Licenses and Legal Compatibility

✅ **Sources:**
- `qwengine/LICENSE` — **Apache License 2.0**
- `Strata/LICENSE` — **MIT License**

### 8.1 Compatibility Analysis

Apache 2.0 is **compatible with MIT** in the direction: MIT-licensed code can be included in an Apache 2.0 project. Conversely as well — Apache 2.0 code can be included in an MIT project (with preservation of license and patent notices).

✅ **Conclusion:** Code transfer from `Strata/` to `qwengine/` (or coexistence in a monorepo) is legally permissible. The following must be preserved:
- MIT license headers in files from Strata
- NOTICES file for Apache 2.0 attribution

---

## 9. Strata PR #8149 — Existing SM86 Components

✅ **Source:** Strata git log, branch `pr8149`

This is the **most important reference point** for the port — Strata already contains numerous components adapted for SM86.

### 9.1 Commit List (Chronologically Significant)

| Commit message | Components | Significance for Port |
|---|---|---|
| `perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5 & fused 2-session decode` | MoE Q8_0 Tensor Core, GDN, drafter | 🔴 Key — proof that Q8_0 TC works on SM86 |
| `dflash2/cuda: support >8-row wide verify commits for --lookup-max-t 12/16` | DFlash2 verify | 🟡 Draft window extension |
| `dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86` | DFlash2 GEMM tuning | 🔴 SM86-specific GEMM |
| `kernels/cuda: add sm_86 80+ SM interleaved MMVQ tables and hoisted multi-row Q8_0 kernel` | MMVQ tables, Q8_0 | 🔴 Lookup tables for SM86 |
| `kernels/cuda: specialize prompt_attn_i8v3 for G <= 8 with m8n8k16 and 4 blocks/SM` | Attention INT8 | 🟡 INT8 attention path |
| `dflash2/cuda: generalize head/hidden geometry to support Qwen4-35B-A3B drafters` | DFlash2 geometry | 🔴 Directly for Qwen4-35B-A3B |
| `prefill/cuda: raise kMaxBatch to 256 for single-launch 256-expert MoE prefill` | MoE prefill batch | 🟡 Prefill throughput |
| `prefill/cuda: enable fused IQ4_XS down projection on sm_80+ when n_ff % 256 == 0` | IQ4_XS quantization | 🟡 Alternative quantization |
| `kernels/cuda: fuse QSA attention output gate + FP16 epilogue on sm_80+` | QSA SM80+ | 🔴 QSA works on SM80+ |

### 9.2 MMVQ Interleaved Tables

✅ **Source:** `Strata/docs/MMVQ_IL_TABLE.md`

MMVQ (Matrix-Vector Quantized) tables exist for SM86:
- `kIlRows_86` — cards with ≤80 SMs
- `kIlRows_861` — cards with 80+ SMs (including RTX 3090 = 82 SMs)

### 9.3 NVFP4 → w4a8 Fallback

✅ **Source:** `Strata/docs/NVFP4.md`, lines 96–101

| Mode | Requirements | SM86 |
|---|---|---|
| `w4a8` (INT8 MMQ) | sm_75+ | ✅ **Available** |
| `w4a4` (Blackwell FP4 MMA) | Blackwell only | ❌ Not available |

🔶 **HYPOTHESIS:** The `w4a8` mode with GGUF Q4/Q8 quantization is a natural fallback for NVFP4 on SM86. Strata already has complete MMVQ and MMQ kernel implementations for this mode.

### 9.4 Conclusions from Strata PR #8149

---

## 10. GGUF Support

✅ **Sources:**
- `qwengine/README.md`, line 98 — companion GGUF quantizations
- `Strata/include/strata/artifact/gguf_reader.hpp` — full GGUF reader

### 10.1 Available Quantizations

| Quantization | Repo | Size (estimate) |
|---|---|---|
| Q4_K_M | `satellitedown/Qwen4-35B-A3B-Abliterated-GGUF` | ~20 GiB |
| Q6_K | same | ~28 GiB |
| Q8_0 | same | ~37 GiB |

### 10.2 Conversion Tools

✅ Strata contains GGUF ↔ native format conversion tools, meaning model weights can be transformed between formats without loss of quantization precision.

🔶 **HYPOTHESIS:** Q4_K_M (~20 GiB) is the only quantization that theoretically fits on an RTX 3090 (24 GB) while leaving room for KV cache and DFlash2 state. Q8_0 would require multi-GPU or CPU offloading even on an RTX 3090.

---

## 11. Multi-GPU without P2P

---

## 12. Risk Matrix and Open Questions

### 12.1 Technical Risks

| # | Risk | Severity | Area | Mitigation (hypothesis) |
|---|---|---|---|---|
| R1 | No NVFP4 MMA on SM86 | 🔴 Critical | MoE experts | w4a8 INT8 path with GGUF Q8_0/Q4_0 |
| R2 | No FP8 MMA on SM86 | 🔴 Critical | PLE injection | BF16/FP16 fallback or software decode |
| R3 | No hardware E2M1 decode | 🔴 Critical | MoE decode | Software lookup-table decoder (like Strata Q4/Q8) |
| R4 | 5060 Ti VRAM = 16 GB | 🟡 High | Entire model | Multi-GPU layer split or aggressive quantization |
| R5 | No PDL on SM86 | 🟡 Medium | Kernel scheduling | Sequential launches + CUDA graphs |
| R6 | Build system hard-coded SM120 | 🟢 Low | CMakeLists.txt | Adding `CUDA_ARCHITECTURES` multi-arch |

### 12.2 Open Questions (to investigate before implementation)

🔶 **Q1:** Do the DFlash2 kernels in `qwengine/` have hidden dependencies on Blackwell through include chains (e.g., via `mma.cuh`)? Requires full dependency analysis.

🔶 **Q2:** What is the exact precision of software E2M1 decode vs hardware? Does the lookup-table approach produce bit-exact results?

🔶 **Q3:** Can Strata PR #8149 kernels be imported directly into `qwengine/`, or do they require API adaptation?

🔶 **Q4:** What is the real throughput of Q8_0 TC on RTX 3090 vs NVFP4 on RTX 5090? What is the quality degradation with Q4_K_M?

🔶 **Q5:** Does PLE table mmap from DDR5 provide acceptable latency on Ryzen 7 7700 (DDR5 bandwidth ~50 GB/s)?

🔶 **Q6:** Does a fat binary (`sm_86` + `sm_120a`) cause binary inflation and I-cache issues on SM86?

### 12.3 Recommended Direction (to be validated)

Based on the collected findings, the **most promising porting strategy** is:

1. **GGUF Q4_K_M or Q8_0 quantization** instead of native NVFP4 — leverages existing Strata SM86 kernels
2. **w4a8 INT8 MMA path** as a replacement for Blackwell FP4/FP8 MMA
3. **BF16 everywhere** except quantized weights — GDN and DFlash2 already use BF16 natively
4. **CUDA graphs** instead of PDL for kernel launch optimization
5. **Multi-arch build** (`sm_86;sm_120a`) in CMakeLists.txt
6. **PLE table → DDR5 mmap** with prefetching

---

> **Document generated based on code audit.**  
> All findings marked ✅ are verified directly in source code.  
> Findings marked 🔶 are hypotheses requiring further verification before implementation.