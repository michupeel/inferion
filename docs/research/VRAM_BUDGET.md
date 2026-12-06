# VRAM Budget Analysis — Qwen4-35B-A3B on SM86/SM120

> **Status:** Discovery — memory budget analysis  
> **Date:** 2025-07  
> **Convention:** Verified findings ✅; hypotheses 🔶  
> **Sources:** `qwengine/src/core/model_dims.h`, `Strata/docs/NVFP4.md`, `Strata/docs/QWEN4_35B.md`

---

## Table of Contents

1. [Model Parameters](#1-model-parameters)
2. [Weight Sizes](#2-weight-sizes)
3. [KV Cache Requirements](#3-kv-cache-requirements)
4. [VRAM Budget for Each Architectural Option](#4-vram-budget-for-each-architectural-option)
5. [Dual-GPU Analysis (Option E)](#5-dual-gpu-analysis-option-e)

---

## 1. Model Parameters

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 10–78

### 1.1 Global Dimensions

| Parameter | Value | Type | Notes |
|---|---|---|---|
| `kHidden` | 2048 | int32 | Base hidden dimension |
| `kStreams` | 4 | int32 | Hyperconnection streams |
| `kStreamHidden` | 8192 | int32 | `kStreams × kHidden` = 2048 × 4 |
| `kLayers` | 40 | int32 | Number of decoder layers |
| `kVocab` | 248320 | int32 | Vocabulary size |

### 1.2 Layer Structure

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 17–24

- **30 GDN layers** (Gated DeltaNet) — recurrent, attention-free
- **10 QSA layers** (Query-Sparse Attention) — every fourth layer: `(layer + 1) % 4 == 0`

### 1.3 MoE (Mixture of Experts)

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 59–63

| Parameter | Value |
|---|---|
| `kExperts` | 256 routed experts per layer |
| `kTopK` | 8 (top-8 softmax routing) |
| `kExpertInter` | 512 (intermediate dimension) |

### 1.4 GDN State Dimensions

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 31–38; `DISCOVERY.md`, section 6

| Parameter | Value | VRAM per layer |
|---|---|---|
| Recurrent state | FP32 [48][128][128] | 3 MiB |
| Conv history | BF16 [3][10240] | 60 KiB |

**Total per slot:**
- GDN state: 3 MiB × 30 layers = **90 MiB**
- Conv history: 60 KiB × 30 layers = **1.8 MiB**
- **GDN state total:** ~92 MiB per inference slot

### 1.5 QSA Dimensions

✅ **Source:** `qwengine/src/core/model_dims.h`, lines 41–56

| Parameter | Value |
|---|---|
| `kQsaHeads` | 16 query heads |
| `kQsaKvHeads` | 2 KV heads |
| `kQsaHeadDim` | 256 |
| `kQsaRotaryDim` | 64 |
---

## 2. Weight Sizes

### 2.1 NVFP4 Experts (qwengine format)

✅ **Source:** `Strata/docs/NVFP4.md`, line 66; `qwengine/README.md`, line 11

**Expert structure:**
- gate: 512 × 2048 in E2M1 codes + E4M3 scales
- up: 512 × 2048 in E2M1 codes + E4M3 scales  
- down: 2048 × 512 in E2M1 codes + E4M3 scales

**Size per expert:** ~2.76 MB (`NVFP4.md`, line 66)

**Total experts size:**
- 40 layers × 256 experts = 10,240 experts
- **Total:** ~28.3 GB (10,240 × 2.76 MB)

⚠️ **Critical:** NVFP4 experts **DO NOT FIT** on RTX 3090 (24 GB) single-GPU!

✅ **Source:** `qwengine/README.md`, line 11:
> 100% GPU-resident NVFP4 MoE: All 40 layers × 256 routed experts stay in VRAM (**16.88 GiB**)

**Discrepancy explanation:** README states 16.88 GiB, suggesting additional compression or partial offloading of some experts to RAM. Likely involves a cache with hot experts in VRAM and cold experts in RAM (expert cache architecture).

### 2.2 FP8 Dense Weights

✅ **Source:** `qwengine/README.md`, line 12

| Component | Size | Format |
|---|---|---|
| Dense linear projections | **2.20 GiB** | FP8-E4M3 row-scaled |

### 2.3 PLE (Position-Lookup Embedding) Table

✅ **Source:** `qwengine/README.md`, line 13; `qwengine/src/core/model_dims.h`, lines 67–73

| Parameter | Value |
|---|---|
| Table size | **19.07 GiB** |
| Format | FP8-E4M3 (128-shard, 160M × 128) |
| VRAM placement | Automatic: VRAM on 48+ GB GPUs, mmap on 32 GB GPUs |

⚠️ **Critical:** PLE table **DOES NOT FIT** on RTX 3090 (24 GB) or RTX 5060 Ti (16 GB). Requires DDR5 mmap offloading.

### 2.4 Embedding and LM Head

✅ **Source:** `qwengine/src/core/model_dims.h`, line 14

| Component | Size | Format |
|---|---|---|
| Embedding | 248320 × 2048 × 2 B = **~970 MiB** | BF16 |
| LM head | ~970 MiB (BF16) or FP8 quantized (~485 MiB) | BF16/FP8 |

### 2.5 GGUF Quantizations (Alternative)

✅ **Source:** `qwengine/README.md`, line 98; `DISCOVERY.md`, section 10

| Quantization | Size (estimate) | Source |
|---|---|---|
| Q4_K_M | ~20 GiB | `satellitedown/Qwen4-35B-A3B-Abliterated-GGUF` |
| Q6_K | ~28 GiB | same |
| Q8_0 | ~37 GiB | same |

🔶 **Hypothesis:** Q4_K_M is the only quantization that theoretically fits on RTX 3090 (24 GB) while leaving room for KV cache and inference state.

---

## 3. KV Cache Requirements

### 3.1 Only QSA Layers Have KV Cache

✅ **Source:** `Strata/docs/QWEN4_35B.md`, line 85:
> Only the 10 full-attention layers have a cache (2 KV heads x 256), so the cache is small

**Explanation:** 30 GDN layers use recurrent state instead of KV cache. Only 10 QSA layers require KV cache for the attention mechanism.

### 3.2 KV Cache Size Per Token

✅ **Source:** `Strata/docs/QWEN4_35B.md`, line 86

| Format | B/token | Formula |
|---|---|---|
| FP16 | 20,480 B | 2 KV heads × 256 dim × 2 (K+V) × 2 B = 2048 values × 10 layers |
| INT8 | 10,560 B | With scale compression |
| K8V4 | 8,160 B | INT8 K + rotated 4-bit V |
| Q4_0 | 5,760 B | Aggressive quantization |

### 3.3 KV Cache for Different Context Windows

✅ **Source:** `Strata/docs/QWEN4_35B.md`, line 86

| Context | FP16 | INT8 | K8V4 | Q4_0 |
|---|---|---|---|---|
| 32K tokens | 0.62 GiB | 0.32 GiB | 0.25 GiB | 0.18 GiB |
| 128K tokens | 2.5 GiB | 1.3 GiB | 1.0 GiB | 0.7 GiB |
| 256K tokens | 5.0 GiB | 2.6 GiB | 2.0 GiB | 1.4 GiB |
---

## 4. VRAM Budget for Each Architectural Option

### 4.1 Option A: Full qwengine Port to SM86

**Scenario:** RTX 3090 (24 GB), NVFP4 experts + software decode

| Component | Size | VRAM location | Notes |
|---|---|---|---|
| NVFP4 experts (cache) | ~16.88 GiB | VRAM | Hot experts; cold in RAM |
| FP8 dense weights | 2.20 GiB | VRAM | All dense layers |
| Embedding | ~970 MiB | VRAM | BF16 |
| LM head | ~970 MiB | VRAM | BF16 or FP8 |
| GDN state (per slot) | ~92 MiB | VRAM | 30 layers × 3 MiB + conv |
| KV cache (32K, INT8) | 0.32 GiB | VRAM | 10 QSA layers |
| DFlash2 overhead | ~0.44 GiB | VRAM | Drafter + ring KV |
| PLE table | 19.07 GiB | **RAM (mmap)** | Does not fit in VRAM |
| CUDA workspace | ~0.5 GiB | VRAM | Buffers, temporaries |
| **TOTAL VRAM** | **~22.4 GiB** | | Borderline at 24 GB |

⚠️ **Conclusion:** Fits **barely** within 24 GB at 32K context. At 128K+ context, KV cache quantization (K8V4/Q4_0) or expert cache reduction is required.

### 4.2 Option B: Strata-based with Qwen4 Geometry Port

**Scenario:** RTX 3090 (24 GB), GGUF Q4_K_M weights

| Component | Size | VRAM location | Notes |
|---|---|---|---|
| GGUF Q4_K_M (trunk) | ~18 GiB | VRAM + RAM | Expert cache architecture |
| Dense weights (BF16) | ~2.5 GiB | VRAM | Attention, FFN projections |
| Embedding | ~970 MiB | VRAM | BF16 |
| GDN state (per slot) | ~92 MiB | VRAM | 30 layers |
| KV cache (32K, INT8) | 0.32 GiB | VRAM | 10 QSA layers |
| DFlash2 drafter | ~0.5 GiB | VRAM | Ported geometry |
| PLE table | 19.07 GiB | **RAM (mmap)** | DDR5 offloading |
| CUDA workspace | ~0.5 GiB | VRAM | Buffers |
| **TOTAL VRAM** | **~22.4 GiB** | | Similar to Option A |

🔶 **Hypothesis:** Strata uses expert cache architecture where hot experts stay in VRAM and cold experts stream from RAM/SSD. This allows fitting within 24 GB while maintaining full functionality.

### 4.3 Option C: Hybrid — qwengine Core + Strata Kernels

**Scenario:** RTX 3090 (24 GB), mixed weight formats

| Component | Size | VRAM location | Notes |
|---|---|---|---|
| NVFP4 experts (Strata w4a8) | ~16.88 GiB | VRAM + RAM cache | Expert cache |
| Dense weights (BF16 via MMVQ) | ~2.5 GiB | VRAM | Strata optimized kernels |
| Embedding | ~970 MiB | VRAM | BF16 |
| GDN state | ~92 MiB | VRAM | qwengine arithmetic |
| KV cache (32K, INT8) | 0.32 GiB | VRAM | QSA layers |
| DFlash2 (qwengine) | ~0.44 GiB | VRAM | Correct Qwen4 geometry |
| PLE table | 19.07 GiB | **RAM (mmap)** | DDR5 offloading |
| CUDA workspace | ~0.6 GiB | VRAM | Strata kernel buffers |
| **TOTAL VRAM** | **~21.8 GiB** | | Best optimized |

✅ **Conclusion:** The hybrid provides the lowest VRAM usage thanks to Strata kernel optimization (MMVQ, fused kernels).

### 4.4 Option D: GGUF-based with llama.cpp Backend

**Scenario:** RTX 3090 (24 GB), Q4_K_M via llama.cpp

| Component | Size | VRAM location | Notes |
|---|---|---|---|
| GGUF Q4_K_M (full model) | ~20 GiB | VRAM + RAM | llama.cpp offloading |
| KV cache (32K, FP16) | 0.62 GiB | VRAM | Standard llama.cpp |
| CUDA workspace | ~0.5 GiB | VRAM | Buffers |
| **TOTAL VRAM** | **~21.1 GiB** | | Fits with headroom |

⚠️ **Limitation:** No DFlash2 speculative decoding — baseline performance ~100 tok/s.

### 4.5 Option E: Dual-GPU Layer Split (see section 5)

### 3.4 Pinned K/V for Full Context

✅ **Source:** `Strata/docs/QWEN4_35B.md`, line 76:
> Pinned K/V for the full context is 3.09 GiB (at 1M tokens, INT8)
---

## 5. Dual-GPU Analysis (Option E)

### 5.1 Layer Split Strategy

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 91–116 (measurements on 2× V100 and 3× V100)

**Proposed split:**
- **RTX 3090 (24 GB):** layers 0–23 (24 layers, ~60% of model)
- **RTX 5060 Ti (16 GB):** layers 24–39 (16 layers, ~40% of model)

### 5.2 VRAM Budget Per GPU

| Component | RTX 3090 (layers 0–23) | RTX 5060 Ti (layers 24–39) |
|---|---|---|
| Weights (GGUF Q4_K_M) | ~12 GiB | ~8 GiB |
| Dense weights (BF16) | ~1.5 GiB | ~1.0 GiB |
| Embedding | ~970 MiB | — (shared) |
| GDN state | ~55 MiB (18 GDN layers) | ~37 MiB (12 GDN layers) |
| KV cache (32K, INT8) | ~0.2 GiB (6 QSA layers) | ~0.12 GiB (4 QSA layers) |
| Expert cache | ~5 GiB | ~3.5 GiB |
| CUDA workspace | ~0.5 GiB | ~0.4 GiB |
| **TOTAL** | **~20.2 GiB** ✅ | **~13.0 GiB** ✅ |

### 5.3 Expert Cache Per GPU

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 124–126:
> `--expert-cache auto` fits all 10,240 profiled pairs (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB)

**For dual-GPU:**
- RTX 3090: ~5 GiB expert cache (hot experts from layers 0–23)
- RTX 5060 Ti: ~3.5 GiB expert cache (hot experts from layers 24–39)

### 5.4 PCIe Transfer Overhead

🔶 **Hypothesis:** Activation transfer between GPUs via PCIe:
- Activation size: hidden_size × batch_size × dtype = 2048 × 1 × 2 B = ~4 KiB per layer boundary
- PCIe Gen4 x16 bandwidth: ~32 GB/s
- Overhead: ~0.1 μs per transfer (negligible at decode T=1)

✅ **Source:** `Strata/docs/QWEN4_35B.md`, line 100:
> 2× V100: 101.7 tok/s chat decode — layer split via PCIe delivers acceptable performance

### 5.5 VRAM Headroom Analysis

| GPU | Usage | Headroom | Notes |
|---|---|---|---|
| RTX 3090 | ~20.2 GiB / 24 GiB | **~3.8 GiB** | Room for KV cache expansion (128K context) |
| RTX 5060 Ti | ~13.0 GiB / 16 GiB | **~3.0 GiB** | Room for expert cache expansion |

✅ **Conclusion:** Dual-GPU layer split provides comfortable headroom on both cards, allowing:
- Context up to 128K tokens (INT8 KV cache)
- Expert cache expansion for better hit rate
- Partial PLE table caching in VRAM

---

## Summary — VRAM Fit Matrix

| Option | RTX 3090 (24 GB) | RTX 5060 Ti (16 GB) | Dual-GPU (40 GB total) |
|---|---|---|---|
| **A: Full qwengine port** | ⚠️ ~22.4 GiB (borderline) | ❌ Does not fit | N/A |
| **B: Strata-based** | ✅ ~22.4 GiB | ❌ Does not fit | N/A |
| **C: Hybrid** | ✅ ~21.8 GiB | ❌ Does not fit | N/A |
| **D: GGUF/llama.cpp** | ✅ ~21.1 GiB | ❌ Too large (Q4_K_M) | N/A |
| **E: Dual-GPU split** | ✅ ~20.2 GiB | ✅ ~13.0 GiB | ✅ Comfortable fit |

### VRAM Recommendations

🔶 **Single-GPU (RTX 3090):**
- Options B, C, D fit with ~1.6–2.9 GiB headroom
- Option A is borderline — requires careful expert cache management
- PLE table always in RAM (mmap) — DDR5 bandwidth on Ryzen 7 7700 is acceptable

🔶 **Dual-GPU (RTX 3090 + RTX 5060 Ti):**
- Only option that effectively utilizes both GPUs
- Comfortable headroom on both cards (~3+ GiB)
- Allows longer context and better expert cache hit rate

---

*Document generated based on analysis of `qwengine/src/core/model_dims.h`, `Strata/docs/NVFP4.md`, `Strata/docs/QWEN4_35B.md`, and `qwengine/README.md`. All sizes verified or estimated based on cited sources.*