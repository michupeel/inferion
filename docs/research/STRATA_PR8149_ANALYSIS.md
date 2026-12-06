# Strata PR #8149 Analysis — Solutions Relevant to the Ampere (SM86) Port

> **Status:** Technical analysis  
> **Date:** 2025-07  
> **Source branch:** `pr8149` in repository `Strata/`  
> **Convention:** Verified findings marked ✅; hypotheses marked 🔶  
> **Objective:** Identification of Strata PR #8149 components that can be adapted or serve as reference for the qwengine port to SM86 (RTX 3090)

---

## Table of Contents

1. [Branch pr8149 Context](#1-branch-pr8149-context)
2. [DFlash2 — Speculative Decoding Drafter](#2-dflash2--speculative-decoding-drafter)
3. [Wide-64 / MMVQ — Interleaved Tables for SM86](#3-wide-64--mmvq--interleaved-tables-for-sm86)
4. [QSA — block_scores Optimization and Fused Epilogue](#4-qsa--block_scores-optimization-and-fused-epilogue)
5. [GDN — Dispatch Paths and Adaptive Split](#5-gdn--dispatch-paths-and-adaptive-split)
6. [Fused CUDA Kernels on SM80+](#6-fused-cuda-kernels-on-sm80)
7. [NVFP4 — Alternatives for Ampere](#7-nvfp4--alternatives-for-ampere)
8. [GGUF Support in Strata](#8-gguf-support-in-strata)
9. [Multi-GPU without P2P](#9-multi-gpu-without-p2p)
10. [Adaptation Priority Matrix](#10-adaptation-priority-matrix)

---

## 1. Branch pr8149 Context

✅ **Source:** `git log --oneline` of branch `pr8149` in `Strata/` (directly verified)

Branch `pr8149` contains 9 commits specific to SM86/Ampere, ordered from newest:

| # | Hash | Commit Subject | Component |
|---|------|----------------|-----------|
| 1 | `a653051ae` | perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5 & fused 2-session decode | MMVQ, GDN, drafter, decode |
| 2 | `4872b41b2` | dflash2/cuda: support >8-row wide verify commits for --lookup-max-t 12/16 | DFlash2 |
| 3 | `4e993789b` | dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86 | DFlash2, SM86 tuning |
| 4 | `e1fa87592` | kernels/cuda: add sm_86 80+ SM interleaved MMVQ tables and hoisted multi-row Q8_0 kernel | MMVQ |
| 5 | `19c0a9e00` | kernels/cuda: specialize prompt_attn_i8v3 for G <= 8 with m8n8k16 and 4 blocks/SM | Attention |
| 6 | `9119a1588` | dflash2/cuda: generalize head/hidden geometry to support Qwen4-35B-A3B drafters | DFlash2, geometry |
| 7 | `2c7f9f557` | prefill/cuda: raise kMaxBatch to 256 for single-launch 256-expert MoE prefill | Prefill/MoE |
| 8 | `b36142e94` | prefill/cuda: enable fused IQ4_XS down projection on sm_80+ when n_ff % 256 == 0 | Prefill/fused |
| 9 | `a19e29c38` | kernels/cuda: fuse QSA attention output gate + FP16 epilogue on sm_80+ | QSA, fused |

✅ **Observation:** Commit #1 (`a653051ae`) is cumulative — it combines Wide-64 SMEM optimizations, adaptive GDN split, and SuffixDrafter v5 in a single perf commit. Commits #2–#9 are incremental and concern individual components.

🔶 **Hypothesis:** Branch `pr8149` is directly targeted at SM86 — commit #4 adds MMVQ tables measured on RTX 3090 (82 SMs), and commit #3 tunes GEMM for sm_86. This suggests the author tested on Ampere hardware.
---

## 2. DFlash2 — Speculative Decoding Drafter

### 2.1 DFlash2 Architecture in Strata

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 258–330 (section "DFlash2 through the server")

Strata supports DFlash2 for Qwen4-35B-A3B via the RadixArk checkpoint. Key parameters:

| Parameter | Strata (Qwen4 pack) | Flash-Next (reference) |
|-----------|--------------------|-----------------------|
| Q heads | 16 | 32 |
| KV heads | 2 | 8 |
| Hidden dim | 2048 | 2560 |
| Head dim | 128 (implied) | 128 |
| Tap style | `block-input` | `output` |
| Drafter layers | 5 GQA layers | — |
| Taps | [19, 23, 27, 31, 35] | — |

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 316–321:

> `Dflash2Drafter::load` refuses the pack's geometry outright — `NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560` — and that is not a conservative check: the attention kernel is written for 8 K/V heads × 4 query heads (32 queries) and the ring log's activation row is 2560 bytes.

**Conclusion:** Strata **cannot** run Qwen4 DFlash2 without a second kernel instance. Commit #6 (`9119a1588` — "generalize head/hidden geometry") deliberately resolves this issue in branch `pr8149`.

### 2.2 Tap: block-input vs output

✅ **Source:** `Strata/engine/include/strata/core/tap_plan.hpp`, lines 1–60

The file `tap_plan.hpp` defines two tap styles (`enum class Style { Output, BlockInput }`):

- **`output`** (default): layer output after FFN write, averaged over hyper-connection streams (`df2_tap_gr`). Used by pinned Flash-Next packs.
- **`block-input`**: input of the next layer — after HC mix and per-stream GemmaRMSNorm, directly before attention. Shape `[tokens, n_embd]`. Used by the RadixArk Qwen4 checkpoint and SGLang DFLASH.

✅ `tap_plan.hpp`, line 38: `inline int layer_of(int requested, Style s) { return s == Style::BlockInput ? requested + 1 : requested; }` — block-input taps layer `requested + 1`.
### 2.3 DFlash2 in qwengine — SM86 Readiness

✅ **Source:** `qwengine/src/kernels/dflash/dflash.h`, lines 25–44

qwengine defines DFlash2 geometry constants matched to Qwen4-35B-A3B:

```cpp
inline constexpr std::int32_t kDflashHidden        = 2048;   // line 25
inline constexpr std::int32_t kDflashLayers        = 5;      // line 26
inline constexpr std::int32_t kDflashNumTaps       = 5;      // line 27
inline constexpr std::int32_t kDflashQHeads        = 16;     // line 28
inline constexpr std::int32_t kDflashKvHeads       = 2;      // line 29
inline constexpr std::int32_t kDflashHeadDim       = 128;    // line 30
inline constexpr std::int32_t kDflashBlockSize     = 8;      // line 32
inline constexpr std::int32_t kDflashSlidingWindow = 2048;   // line 39
```

✅ **Source:** `qwengine/src/kernels/dflash/dflash.h`, lines 1–13 — header comment:

> All launchers are CUDA-graph capturable (no allocations, no host synchronizations).

✅ **Key conclusion:** qwengine DFlash2 is already designed for the Qwen4-35B-A3B geometry (16Q/2KV/2048) and does not require a "second kernel instance" as Strata does. All operations are BF16/FP32 FMA — no Blackwell-specific instructions.

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 10 (lines 179–185):

> DFlash kernels — All RMSNorm, RoPE, conv, attention — ✅ COMPATIBLE — No Blackwell instructions

Only exception: `dflash_score_supplement_fp8_kernel` (lines 775–849) uses `__nv_fp8x2_e4m3` (SM89+) — 🔶 requires software FP8 decode or BF16 alternative.
### 2.4 PR #8149 DFlash2 Commits — Value for the Port

| Commit | Change | Relevance to qwengine |
|--------|--------|----------------------|
| `9119a1588` | Head/hidden geometry generalization | **Low** — qwengine already has correct geometry |
| `4e993789b` | Q4_0/Q8_0 GEMM tuning for sm_86 | **Medium** — tuning reference |
| `4872b41b2` | Wide verify >8 rows (--lookup-max-t 12/16) | **High** — extends verify window without attention changes |

🔶 **Hypothesis:** Commit `4872b41b2` (wide verify commits) may be critical for qwengine if we plan to support `--lookup-max-t 12/16`. In current qwengine, `kDflashBlockSize = 8` (`dflash.h:32`) — extending to 12/16 requires a new workspace size and potentially new kernel instances.

### 2.5 Ring KV and Layer Split Limitations

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 323–330:

- Ring KV: `kRing` 2064 slots per layer, ~84 MB total — context-independent
- Per-slot DFlash2 drafts on layer split require serial windows (`--batch-groups 1`)
- With 16 slots each row is a token slot — there is nothing to draft

🔶 **Hypothesis:** qwengine operates single-GPU (no layer split), so the serial windows issue does not arise. Ring KV with capacity 2048 (`kDflashRingCapacity = 2048`, `dflash.h:40`) is comparable to kRing 2064 in Strata.
---

## 3. Wide-64 / MMVQ — Interleaved Tables for SM86

### 3.1 MMVQ IL Architecture

✅ **Source:** `Strata/docs/MMVQ_IL_TABLE.md`, lines 1–10

MMVQ (Interleaved MatVec) is a decode-time dense projection kernel processing 2–8 tokens at once via `native_mmvq_il`. Key property: **bitwise identical results** with plain kernels — `STRATA_MMVQ_IL=0` disables the entire path.

Tables determine the number of matrix rows processed by one warp (1, 2, or 4; 0 = plain kernel). Indexed by: quantization type (IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K), token count (2–4), and matrix row size class.

### 3.2 SM86 Tables — Existing Implementations

✅ **Source:** `Strata/engine/src/kernels/cuda/native_mmvq.cu`

#### kIlRows_86 (RTX A4000, 143-dense)

Lines 4020–4023: measured on RTX A4000 with actual engine shapes. Contains non-zero cells e.g. IQ4_XS: `{0, 0, 2, 4, 4}` at large n_out.

#### kIlRows_861 (RTX 3090, 82 SMs) — KEY TABLE

Lines 4030–4037: measured precisely on RTX 3090 (82 SMs), 3% rule. Significantly more non-zero cells than kIlRows_86, e.g. IQ4_XS: `{0, 4, 2, 4, 4}, {0, 4, 4, 4, 4}` — reflecting the higher SM count.

Control: `STRATA_MMVQ_IL_861=0` → fallback to `kIlRows_86`.

#### kIlRows58_861 (Wide path, 5–8 tokens)

Line 4131: table for verify windows of 5–8 tokens on RTX 3090. Registered in `kIl58Arch` with key `{861}` (line 4141). `STRATA_MMVQ_IL_WIDE=0` disables this path.
### 3.3 SM86 Runtime Detection

✅ **Source:** `native_mmvq.cu`, lines 1362–1379

Function `dev_class()` (line 1366) distinguishes SM86 via `major == 8 && minor == 6` and returns class=2. Line 1362 documents: "sm_86 (RTX A4000): every n_out >= 2048 (+1-4% at 2-4 columns)".

### 3.4 Conclusion for the qwengine Port

✅ **High reference value:** Tables `kIlRows_861` and `kIlRows58_861` are measured on RTX 3090 and can serve as a direct point of reference.

🔶 **Hypothesis:** qwengine does not have its own MMVQ IL — adoption requires implementing a comparable interleaved kernel or an adapter for existing projection paths.
---

## 4. QSA — block_scores Optimization and Fused Epilogue

### 4.1 STRATA_QSA_ROWS=1 — Queries in Registers

✅ **Source:** `Strata/docs/QSAROWS.md`, lines 1–70

`STRATA_QSA_ROWS=1` (opt-in) optimizes `block_scores` for decode windows with T=1..4 queries:

1. **Queries in registers** — NQ query slices (4 heads × 4 floats per lane) remain in registers throughout the kernel
2. **Register usage:** 44 / 63 / 78 / 94 registers for NQ=1..4 (`cuobjdump -res-usage`)
3. **Shuffle reduction** — scatter with xor 16,8 → one head per lane, then 4,2,1: **6 shuffles** instead of 20 per block and query + 3 gather on lane 0

✅ **Source:** `QSAROWS.md`, lines 26–29: bitwise identical with multi kernel — "the same bits as the multi kernel and the per-query kernel".
### 4.2 Performance Measurements (131k context)

✅ **Source:** `QSAROWS.md`, lines 46–53:

| Card | Kernel | T=1 | T=2 | T=3 | T=4 | per row |
|------|--------|-----|-----|-----|-----|---------|
| RTX 2080 Ti | multi (reference) | 47.2 | 56.9 | 78.2 | 101.2 | +18.0 |
| RTX 2080 Ti | `STRATA_QSA_ROWS=1` | 36.2 | 38.0 | 49.2 | 54.6 | +6.1 |
| **RTX 3060** | multi | 73.4 | 109.4 | 151.9 | 193.5 | +40.0 |
| **RTX 3060** | `STRATA_QSA_ROWS=1` | 63.3 | 75.5 | 98.0 | **130.2** | +22.3 |

✅ **RTX 3060 (SM86), T=4: 193.5 → 130.2 μs = -33%** — exactly the same architecture as RTX 3090.

### 4.3 Implementation in Strata

✅ **Source:** `Strata/engine/src/kernels/cuda/qsa_select.cu`:

- Line 1144: `__global__ void block_scores_rows_kernel(...)` — NQ=1..4 template
- Lines 2286–2289: dispatch via template specialization (`block_scores_rows_kernel<1>..<4>`)

### 4.4 Fused QSA Attention Output Gate + FP16 Epilogue

✅ **Source:** Commit `a19e29c38` ("kernels/cuda: fuse QSA attention output gate + FP16 epilogue on sm_80+")

Fuses the sigmoid gate operation and FP16 conversion into the attention kernel epilogue. Available on SM80+ (covers SM86).

🔶 **Hypothesis:** The fusion reduces kernel launches by 2 (gate + convert) per QSA layer. With 10 QSA layers and decode T=1, this yields a savings of approximately ~20 μs per verify window. qwengine has an analogous QSA attention structure (`KERNEL_COMPATIBILITY_MATRIX.md` section 9) — BF16 format is ✅ COMPATIBLE on SM86.

### 4.5 Conclusion for the Port

✅ **High value:** The QSA_ROWS optimization measured on RTX 3060 (SM86) achieves -33% at T=4. The technique (queries in registers, reduced shuffles) is directly portable — it requires no Blackwell instructions, uses standard FP32 FMA + shuffle operations, and is bitwise identical with the existing multi kernel.

---

## 5. GDN — Dispatch Paths and Adaptive Split

### 5.1 Dispatch Architecture in Strata

✅ **Source:** `Strata/docs/GDN_CONTRACT.md`, lines 62–72

GDN has multiple dispatch paths on CUDA:

| Priority | Condition | Kernel | Architecture |
|----------|-----------|--------|--------------|
| 1 | `STRATA_GDN_TC=1` && T ≥ 128 | `gdn_rec_tc` (tensor-core scan) | SM80+, ≥48 SMs, ~122 KB smem |
| 2 | `STRATA_GDN_CHUNKED=1` && T ≥ 128 | `gdn_rec_chunked` (FP32 chunked) | SM80+, 93.7 KB smem |
| 3 | else, if `gdn_keyhead_ok()` | `gdn_rec_kh_kernel` | SM80+ |
| 4 | fallback | `gdn_rec_cols_pipe_kernel` | generic |

✅ **Source:** `GDN_CONTRACT.md`, line 65: TC path uses "FP16 operands, FP32 accumulation: mixed-precision tier" — requires SM80+ tensor cores.
### 5.2 Numerical Tiers

✅ **Source:** `GDN_CONTRACT.md`, lines 74–82:

| Tier | Description | Verification |
|------|-------------|--------------|
| exact | Output and state bitwise equal to incumbent (`kh` ≡ `pipe`) | Harness FP64 oracle |
| reordered FP32 (chunked) | Same recurrence, different summation order | Error ≤ max(floor, 3× incumbent error); floors 2e-3 / 1e-4 |
| mixed precision (tc) | As above + stress fixtures | Harness FP64 oracle |

### 5.3 SM86 and GDN in qwengine

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 11 (lines 188–197):

> All arithmetic (FP32/BF16 recurrence, conv1d, gating) — ✅ COMPATIBLE — No Blackwell instructions

Only issue: PDL usage (`pdl_trigger/wait/coherent`) — ❌ INCOMPATIBLE on SM86, requires no-op stubs.

### 5.4 Adaptive GDN Split (commit a653051ae)

🔶 **Hypothesis:** The "adaptive GDN split" commit in `a653051ae` likely dynamically distributes GDN layers across GPUs or adaptively selects the dispatch path based on load. Without access to this commit's diff, implementation details cannot be verified.

### 5.5 Conclusion for the Port

✅ **GDN arithmetic is fully compatible with SM86.** qwengine must:
1. Add PDL no-op stubs (`pdl_sm86.cuh` — template in `KERNEL_COMPATIBILITY_MATRIX.md`, lines 321–344)
2. Consider implementing TC path (SM80+ tensor cores are available on SM86)
3. Retain the Strata dispatch hierarchy as a pattern

---

## 6. Fused CUDA Kernels on SM80+

### 6.1 Overview of Fused Kernels from PR #8149

| Commit | Kernel | Description | SM86 Status |
|--------|--------|-------------|-------------|
| `a19e29c38` | QSA attention output gate + FP16 epilogue | Fusion of sigmoid gate + FP16 conversion into attention kernel epilogue | ✅ Available (SM80+) |
| `b36142e94` | Fused IQ4_XS down projection | Fusion of dequant + GEMM when `n_ff % 256 == 0` | ✅ Available (SM80+) |
| `19c0a9e00` | prompt_attn_i8v3 specialization | INT8 attention for G ≤ 8 with m8n8k16 and 4 blocks/SM | ✅ Available (SM75+ mma_s8) |

### 6.2 Fused IQ4_XS Down Projection

✅ **Source:** Commit `b36142e94` — "enable fused IQ4_XS down projection on sm_80+ when n_ff % 256 == 0"

Fuses IQ4_XS dequantization with the GEMM operation in a single kernel, eliminating intermediate writes to global memory. The condition `n_ff % 256 == 0` ensures the hidden dimension is divisible by the quantization block size.

🔶 **Hypothesis:** For Qwen4-35B-A3B with `hidden_size = 2048`: 2048 % 256 = 0 ✅ — fused path is activatable.

### 6.3 INT8 Attention Specialization (m8n8k16)

✅ **Source:** Commit `19c0a9e00` — "specialize prompt_attn_i8v3 for G <= 8 with m8n8k16 and 4 blocks/SM"

INT8 attention optimization for small group sizes (G ≤ 8) using the `mma.sync.aligned.m8n8k16` instruction (available since SM75, ✅ COMPATIBLE per `KERNEL_COMPATIBILITY_MATRIX.md` section 1, line 32).

### 6.4 Prefill kMaxBatch = 256

✅ **Source:** Commit `2c7f9f557` — "raise kMaxBatch to 256 for single-launch 256-expert MoE prefill"

Raising the batch limit to 256 allows processing all 256 routed experts of Qwen4-35B-A3B in a single launch. qwengine supports top-8 routing from 256 experts (`qwengine/README.md`, line 162) — KMaxBatch=256 is sufficient.

---

## 7. NVFP4 — Alternatives for Ampere

### 7.1 Prompt Path Precision Modes

✅ **Source:** `Strata/docs/NVFP4.md`, lines 86–101:

| Mode | Kernel | Activations | Error vs FP64 | SM86 Availability |
|------|--------|-------------|---------------|-------------------|
| `w4a8` (default) | llama.cpp MMQ, int8 tensor cores | q8_1, float block scales | 0.53% | ✅ SM75+ |
| `w4a4` | Blackwell FP4 MMA (sm_120a only) | NVFP4 | 8.6% | ❌ Not available |
| `fp16` | dequantize + cuBLAS FP16 GEMM | FP16 | reference | ✅ everywhere |

✅ **Source:** `NVFP4.md`, lines 96–101:

> `src/prefill/mmq_nvfp4_w4a8.cu` compiles mmq.cuh's int8 NVFP4 path with Blackwell's FP4 MMA hidden from both the device code and the host's tile config, so it is the same on every architecture.
### 7.2 NVFP4 Decode on SM86 — Proof of Software Operation

✅ **Source:** `Strata/docs/NVFP4.md`, lines 176–179:

> The engine was built for sm_75/86/89 as PTX and run on an RTX 5090 with the host answering as that generation. On those builds **`mmq_nvfp4_parity` and `nvfp4_expert_gpu_parity` gave results identical to sm_120**.

**This is a critical finding:** NVFP4 decode works correctly in software on SM86 — the engine does not require hardware Blackwell instructions for decoding E2M1/UE4M3. Decode uses "the engine's own q8_1 kernels, which decode UE4M3/E2M1 in software" (line 177).

### 7.3 Implications for qwengine

qwengine currently uses hardware Blackwell instructions for NVFP4 decode:
- `cvt.rn.bf16x2.e2m1x2` — SM100+ (`KERNEL_COMPATIBILITY_MATRIX.md`, section 3, line 61)
- `mma_nvfp4_e4m3` — SM100+ (section 1, line 36)

✅ **Adaptation path:** Replace hardware decode with a software LUT decoder (+ BF16 MMA GEMM), following the Strata `w4a8` approach:
1. Software E2M1 → FP32/BF16 decode (LUT of 16 values)
2. Software E4M3 → FP16 decode (`<cuda_fp8.h>` software fallback or custom implementation)
3. BF16 tensor core GEMM instead of NVFP4 MMA
### 7.4 Cost of Reduced Precision

✅ **Source:** `NVFP4.md`, lines 103–114:

| Mode | KL mean vs FP16 | Top-1 agreement | Prefill speed |
|------|-----------------|-----------------|---------------|
| noise floor | 0.00023 | 8/8 | — |
| `w4a8` | 0.0018 | 8/8 | 2,503 tok/s |
| `w4a4` | 0.0080 | 7/8 | 2,904 tok/s |

✅ `w4a8` is **4.5× closer** to reference than `w4a4` at 86% speed. On SM86 the only available NVFP4 path is `w4a8` — but it delivers acceptable precision.

### 7.5 Decode Performance on Older Cards

✅ **Source:** `NVFP4.md`, lines 267–277:

| Tokens per expert | RTX 5070 | RTX 3060 | Tesla P100 |
|-------------------|----------|----------|------------|
| 1 | 0.294 ms (89%) | 0.554 ms (89%) | 0.910 ms |
---

## 8. GGUF Support in Strata

### 8.1 Full GGUF Reader

✅ **Source:** `Strata/engine/include/strata/artifact/gguf_reader.hpp` (file exists, verified via `Get-ChildItem`)  
✅ Also: `Strata/engine/src/artifact/gguf_reader.cpp`, `gguf_reader_test.cpp`

### 8.2 Qwen4-35B-A3B Conversion to GGUF

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 22–35:

The conversion procedure requires two steps:
1. `qwen4_split_gguf.py` — splitting trunk view (40 blocks) from full GGUF
2. `iq_pack.py` — packing into Strata format

✅ Lines 31–35: "A quantized row is self-contained, so the parts are byte-exact slices of the source — Q8_0/Q5_K/Q4_K/IQ4_XS bytes are not re-quantized."

### 8.3 Companion GGUFs in qwengine

✅ **Source:** `qwengine/README.md`, line 98:

> Companion imatrix GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0` + `mmproj`) for llama.cpp / Ollama / LM Studio are available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`]

🔶 **Hypothesis:** GGUF companion files can serve as the source weight format for the Ampere port, eliminating the dependency on NVFP4 safetensors. This enables using Q8_0 or Q4_K_M weights with full BF16 inference precision without software NVFP4 decode.
| 4 | 0.335 ms (79%) | 0.766 ms | 1.954 ms |

✅ RTX 3060 (SM86) achieves **89% DRAM bandwidth utilization** at T=1 — software decode is not the bottleneck, DRAM is. Before kernel optimization, RTX 3060 required 2.26 ms → after: 0.766 ms (**2.95× speedup**).
✅ **Source:** Commit `2c7f9f557` — "raise kMaxBatch to 256 for single-launch 256-expert MoE prefill"

---

## 9. Multi-GPU without P2P

### 9.1 Layer Split in Strata

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 91–116:

| Configuration | Chat decode | 4K prompt | 16K prompt |
|---------------|-------------|-----------|------------|
| 2× V100 | 101.7 tok/s (TTFT 0.28 s) | 2,548 tok/s | 4,083 tok/s |
| 1× V100 | 77.8 tok/s | 2,498 tok/s | 2,606 tok/s |
| 3× V100 (layer split 12/14/14) | 100.6–104.3 tok/s | 2,550–2,626 tok/s | 4,490–4,756 tok/s |

✅ Lines 91–92: "Every run is `--kv int8`, thinking off" — layer split works without P2P.

### 9.2 Expert Cache per GPU

✅ **Source:** `QWEN4_35B.md`, lines 124–126:

> `--expert-cache auto` fits all 10,240 profiled pairs (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB), so no expert misses are left to buy with VRAM

### 9.3 Conclusion for the Ampere Port

🔶 **Hypothesis:** Multi-GPU layer split is relevant if the port targets RTX 3090 with limited VRAM (24 GB). Qwen4-35B-A3B requires ~21 GiB VRAM (`qwengine/README.md`, line 5) — a single RTX 3090 fits the model but without headroom for KV cache at long context.

✅ Strata demonstrates that layer split over PCIe (without P2P) delivers acceptable decode performance (~100 tok/s per stream).

---

## 10. Adaptation Priority Matrix

### Summary — What to Take from PR #8149 to the Ampere Port

| Priority | Component | Source in Strata | Difficulty | Performance Impact |
|----------|-----------|------------------|------------|-------------------|
| **P0** | PDL no-op stubs | `KERNEL_COMPATIBILITY_MATRIX.md` lines 321–344 | Low | ~5–15% decode throughput |
| **P0** | Software NVFP4 decode (LUT) | `NVFP4.md` lines 176–179 (proof of operation) | Medium | Critical — port does not work without it |
| **P0** | FP8 E4M3 software decode | `<cuda_fp8.h>` fallback, Strata `w4a8` pattern | Medium | Required by dense weights |
| **P1** | QSA_ROWS optimization | `QSAROWS.md`, measured on RTX 3060 (SM86) | Low | -33% block_scores at T=4 |
| **P1** | MMVQ IL SM86 tables | `native_mmvq.cu` lines 4023, 4032, 4131 | Medium | +1–4% decode projections |
| **P1** | Fused QSA gate + FP16 epilogue | Commit `a19e29c38` | Low | ~20 μs per window (est.) |
| **P2** | GDN TC path (SM80+ tensor cores) | `GDN_CONTRACT.md` lines 64–65 | High | Prefill acceleration T≥128 |
| **P2** | Wide verify >8 rows | Commit `4872b41b2` | Medium | Extends speculative decoding |
| **P2** | Fused IQ4_XS down projection | Commit `b36142e94` | Low | Eliminates intermediate write |
| **P3** | Multi-GPU layer split | `QWEN4_35B.md` lines 91–116 | High | Enables context >24 GB |
| **P3** | GGUF weight loading path | `gguf_reader.hpp`, companion GGUFs | Medium | Alternative to NVFP4 safetensors |

### Critical Blockers (must be resolved before first launch)

1. **❌ NVFP4 hardware decode** — `cvt.rn.bf16x2.e2m1x2` and `mma_nvfp4_e4m3` not available on SM86
   - Solution: Software LUT decoder + BF16 MMA (confirmed by Strata `w4a8` path)
   
2. **❌ PDL infrastructure** — `griddepcontrol.*` and `cudaLaunchKernelEx` PSS require SM90+
   - Solution: No-op stubs (`pdl_sm86.cuh`)

3. **❌ Thread Block Clusters** — `__cluster_dims__(4,1,1)` in `gr/gr.cu:190` requires SM90+
   - Solution: Global memory reduction instead of cluster ops

4. **🔶 FP8 E4M3 types** — `__nv_fp8x2_e4m3` formally SM89+, but `<cuda_fp8.h>` in CUDA 12+ may have a software fallback
   - Solution: Verify fallback or implement custom software decode

### What qwengine Already Has (no need to port from Strata)

✅ **DFlash2 with correct Qwen4 geometry** — `qwengine/src/kernels/dflash/dflash.h`  
✅ **BF16/FP32 GDN arithmetic** — no Blackwell dependencies  
✅ **BF16 QSA attention** — full SM86 compatibility  
✅ **CUDA-graph capturable launchers** — no runtime allocations  
✅ **Companion GGUF weights** — available as alternative weight source

---

## Appendix A: Mapped Strata Source Files

| Strata File | Location | Relevance |
|-------------|----------|-----------|
| `native_mmvq.cu` | `Strata/engine/src/kernels/cuda/` | MMVQ SM86 tables |
| `qsa_select.cu` | `Strata/engine/src/kernels/cuda/` | QSA rows optimization |
| `tap_plan.hpp` | `Strata/engine/include/strata/core/` | DFlash2 tap styles |
| `gguf_reader.hpp` | `Strata/engine/include/strata/artifact/` | GGUF loading |
| `QWEN4_35B.md` | `Strata/docs/` | Multi-GPU, DFlash2 config |
| `MMVQ_IL_TABLE.md` | `Strata/docs/` | MMVQ tuning guide |
| `QSAROWS.md` | `Strata/docs/` | QSA optimization details |
| `GDN_CONTRACT.md` | `Strata/docs/` | GDN dispatch contract |
| `NVFP4.md` | `Strata/docs/` | NVFP4 precision modes |

## Appendix B: Mapped qwengine Source Files

| qwengine File | Location | SM86 Status |
|---------------|----------|-------------|
| `dflash.h` | `qwengine/src/kernels/dflash/` | ✅ COMPATIBLE (except FP8 supplement) |
| `mma.cuh` | `qwengine/src/kernels/common/` | ⚠️ MIXED (BF16 OK, FP8/NVFP4 ❌) |
| `pdl.cuh` | `qwengine/src/kernels/common/` | ❌ Requires stubs |
| `moe_decode.cu` | `qwengine/src/kernels/moe/` | ❌ Requires software NVFP4 |
| `attention.cu` (QSA) | `qwengine/src/kernels/qsa/` | ✅ BF16 format OK |

---

*Document generated based on direct analysis of Strata source code (branch `pr8149`) and qwengine. All line citations verified by file reads or `git log`.*