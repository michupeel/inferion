# Kernel Compatibility Matrix — qwengine on SM86 (Ampere, RTX 3090)

> **Audit based on actual source code** `qwengine/src/kernels/` — every entry cites a specific file and line numbers.
> Audit date: 2025-07 | Target architecture: SM86 (Ampere GA102, RTX 3090)

---

## Legend

| Symbol | Meaning |
|--------|---------|
| ✅ COMPATIBLE | Works without changes on SM86 |
| ⚠️ DEGRADED | Works, but with reduced performance (e.g., lack of hardware acceleration) |
| ❌ INCOMPATIBLE | Requires instructions/specifications not available on SM86 — **will not compile** or will produce incorrect results |
| 🔶 NEEDS INVESTIGATION | May work with software fallback, requires adaptation |

---

## 1. common/mma.cuh — Tensor Core MMA primitives

File: `kernels/common/mma.cuh`

| Function | Lines | PTX Instruction | Min. arch. | SM86 Status | Notes |
|----------|-------|-----------------|------------|-------------|-------|
| `ldmatrix_x2` | 11–15 | `ldmatrix.sync.aligned.m8n8.x2.shared.b16` | SM75 | ✅ COMPATIBLE | |
| `ldmatrix_x4` | 17–22 | `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | SM75 | ✅ COMPATIBLE | |
| `ldmatrix_x2_t` | 24–28 | `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` | SM75 | ✅ COMPATIBLE | |
| `ldmatrix_x4_t` | 30–35 | `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` | SM75 | ✅ COMPATIBLE | |
| `mma_bf16` | 37–44 | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | SM80 | ✅ COMPATIBLE | |
| `mma_f16` | 46–53 | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | SM70 | ✅ COMPATIBLE | |
| `mma_f16_f16acc` (2x) | 57–73 | `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` | SM70 | ⚠️ DEGRADED | Comment l.56: *"twice the FP32-accumulating rate on SM120"*. On SM86 same throughput as FP32 acc — no 2x speedup |
| `mma_s8` | 75–81 | `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` | SM75 | ✅ COMPATIBLE | |
| `mma_fp8_e4m3` | 83–90 | `mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32` | **SM100** | ❌ INCOMPATIBLE | `kind::f8f6f4` — new since Blackwell. SM86 has no hardware FP8 MMA |
| `mma_tf32_bits` | 92–99 | `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` | SM80 | ✅ COMPATIBLE | |
| `mma_tf32` | 101–105 | wrapper for `mma_tf32_bits` | SM80 | ✅ COMPATIBLE | |
| `mma_nvfp4_e4m3` | 107–127 | `mma.sync.aligned.kind::mxf4nvf4.block_scale...e2m1.e2m1.f32.ue4m3` | **SM100** | ❌ INCOMPATIBLE | `kind::mxf4nvf4.block_scale` — purely Blackwell, hardware block scaling |

---

## 2. common/pdl.cuh — Programmatic Dependent Launch

File: `kernels/common/pdl.cuh`

| Function | Lines | Instruction / API | Min. arch. | SM86 Status | Required change |
|----------|-------|-------------------|------------|-------------|-----------------|
| `pdl_trigger()` | 38 | `griddepcontrol.launch_dependents` | **SM90** | ❌ INCOMPATIBLE | No-op: `__device__ void pdl_trigger() {}` |
| `pdl_wait()` | 40 | `griddepcontrol.wait` | **SM90** | ❌ INCOMPATIBLE | No-op or `__syncthreads()` |
| `pdl_coherent()` | 43–47 | `asm("" : "+l"(pointer))` — compiler barrier | none | ✅ COMPATIBLE | Optimizer fence works everywhere |
| `pdl_load_settled()` | 51–55 | `ld.relaxed.gpu.global.b32` | SM70 | ✅ COMPATIBLE | Relaxed load since Volta |
| `pdl_launch()` | 58–72 | `cudaLaunchKernelEx` + `ProgrammaticStreamSerialization` | **SM90+** | ❌ INCOMPATIBLE | Replace with standard `<<<>>>` launch |

---

## 3. moe/moe_decode.cu — MoE decode kernels (NVFP4)

File: `kernels/moe/moe_decode.cu`

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `f16x2_from_e4m3x2()` | 100–104 | `cvt.rn.f16x2.e4m3x2` — **SM89+ (Ada)** | ❌ INCOMPATIBLE | Software FP8->FP16 decode via `__nv_fp8x2_e4m3` cast from `<cuda_fp8.h>` |
| `bf16x2_from_e2m1x4()` | 106–117 | `cvt.rn.bf16x2.e2m1x2` — **SM100+** | ❌ INCOMPATIBLE | No hardware E2M1 decode; requires software LUT decoder |
| `decode_nvfp4()` | 122–138 | Calls both above | ❌ INCOMPATIBLE | Full software NVFP4 decode pipeline |
| `mma_bf16()` (local) | 141–149 | SM80+ | ✅ COMPATIBLE | |
| `moe_route_decode_kernel` | 199–280 | FP32 softmax + top-8; uses PDL | 🔶 NEEDS INVESTIGATION | Arithmetic OK, PDL -> no-op stubs |
| `moe_up_decode_kernel` | 284–374 | `decode_nvfp4()` + `mma_bf16()` + PDL | ❌ INCOMPATIBLE | NVFP4 weight decode path |
| `moe_down_combine_decode_kernel` | 378–528 | `decode_nvfp4()` + `mma_bf16()` + PDL | ❌ INCOMPATIBLE | Same as above |
| `launch_pdl()` (host) | 534–547 | `cudaLaunchKernelEx` with PSS attribute | ❌ INCOMPATIBLE | Standard launch |

---

## 4. moe/moe_prefill.cu — MoE prefill grouped GEMM (NVFP4)

File: `kernels/moe/moe_prefill.cu`

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `bf16x2_from_e2m1x2()` | 213–223 | `cvt.rn.bf16x2.e2m1x2` — **SM100+** | ❌ INCOMPATIBLE | Software E2M1->BF16 decode (LUT) |
| `e4m3x2_to_float2()` | 79–82 | `__nv_cvt_fp8x2_to_halfraw2(... __NV_E4M3)` — **SM89+** | ❌ INCOMPATIBLE | Software E4M3->FP16 decode |
| `ldmatrix_x4()` / `mma_bf16()` / `cp_async` | 33–66 | SM75–SM80 | ✅ COMPATIBLE | |
| `prefill_topk_kernel` | 99–173 | Pure FP32 top-k routing | ✅ COMPATIBLE | |
| `wgemm_kernel` (grouped GEMM) | 276–456 | NVFP4 weight decode lambda from `bf16x2_from_e2m1x2` | ❌ INCOMPATIBLE | Software NVFP4 fallback |
| `prefill_combine_gr_kernel` | 469–506 | Pure FP32 FMA + BF16 unpack | ✅ COMPATIBLE | |

---

## 5. linear/quantize.cu — KV quantization kernels

File: `kernels/linear/quantize.cu`

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `quant_e2m1_pair()` | 58–69 | `cvt.rn.satfinite.e2m1x2.f32` — **SM100+** (comment l.59: *"Blackwell sm_120a exact hardware"*) | ❌ INCOMPATIBLE | Software FP32->E2M1 quantization with RNE saturation |
| `quantize_nvfp4_experts_kernel` | 75–135 | `quant_e2m1_pair()` + `__nv_fp8_e4m3` (SM89+) | ❌ INCOMPATIBLE | Software E2M1 quantizer |
| `quantize_fp8_block128_nvfp4_experts_kernel` | 137–204 | Same as above + `__nv_fp8_e4m3` cast | ❌ INCOMPATIBLE | Same as above |
| `quantize_fp8_row_kernel` | 31–56 | `__nv_fp8_e4m3` constructor — **SM89+** (`cuda_fp8.h`) | 🔶 NEEDS INVESTIGATION | `<cuda_fp8.h>` software fallback in CUDA 12+ |

---

## 6. linear/fp8/ — FP8 GEMM/GEMV/SIMT paths

### 6a. fp8_a8_mma.cuh — FP8xFP8 Tensor Core GEMM

| Element | Lines | Dependency | SM86 Status | Required change |
|---------|-------|------------|-------------|-----------------|
| Entire kernel `fp8_mma_kernel` | 118–363 | `mma_fp8_e4m3()` (l.265, 286) — **SM100+** | ❌ INCOMPATIBLE | Fallback: `fp8_a16_gemm_mma` or `fp8_gemv_kernel` |

### 6b. fp8_gemv.cuh — FP8 GEMV (T=1 decode)

| Element | Lines | Dependency | SM86 Status | Required change |
|---------|-------|------------|-------------|-----------------|
| `decode_fp8_e4m3x2()` | 115–119 | `__nv_fp8x2_e4m3` -> `static_cast<float2>` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8 decode; verify `<cuda_fp8.h>` fallback on SM86 |
| `fp8_gemv_kernel` | 167–325 | FP32 FMA (does not use `mma_fp8_e4m3`) + PDL | 🔶 NEEDS INVESTIGATION | Arithmetic OK; issue only with E4M3 decode and PDL stubs |

### 6c. fp8_simt.cuh — FP8 SIMT GEMM (multi-token)

| Element | Lines | Dependency | SM86 Status | Required change |
|---------|-------|------------|-------------|-----------------|
| `fp8_simt_kernel` | 106–551 | FP32 FMA + software FP8 decode (via `decode_fp8_e4m3x2`) + PDL | 🔶 NEEDS INVESTIGATION | Same as above |

### 6d. fp8_a16_codec.cuh — FP8->BF16 widening

| Element | Lines | Dependency | SM86 Status | Required change |
|---------|-------|------------|-------------|-----------------|
| `fp8_e4m3x2_to_bf16x2_bits()` | 19–27 | `__nv_fp8x2_e4m3` -> `static_cast<__half2>` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8->FP16->BF16 widening |

### 6e. fp8_a16_gemm_mma.cuh — FP8 weight x BF16 activation GEMM [HEAD]

| Element | Lines | Dependency | SM86 Status | Required change |
|---------|-------|------------|-------------|-----------------|
| `widen_codes()` lambda | 158–172 | `fp8_e4m3x2_to_bf16x2_bits()` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8 decode + BF16 widening |
| MMA loop | 225–230 | `mma_bf16()` — SM80+ | ✅ COMPATIBLE | GEMM uses BF16 Tensor Cores |
| `ldmatrix_x4/x2` | 202–213 | SM75+ | ✅ COMPATIBLE | |

**This kernel is the best candidate for the main fallback on SM86** — BF16 MMA (SM80+) with software FP8 decode.

### 6f. fp8_a16_ksplit_mma.cuh — K-split FP8 A16 GEMM

| Element | Dependency | SM86 Status |
|---------|------------|-------------|
| `mma_bf16`, `ldmatrix_x2`, `cp_async` | SM75–SM80 | ✅ COMPATIBLE (arithmetic) |
| FP8 code decode | Software via `fp8_e4m3x2_to_bf16x2_bits()` | 🔶 NEEDS INVESTIGATION |

---

## 7. qsa/nvfp4_group16_codec.cuh — NVFP4 KV-cache codec

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `decode_nvfp4_e4m3()` | 21–25 | `__nv_fp8x2_e4m3` -> `static_cast<float2>` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software E4M3 decode |
| `pack_nvfp4_e2m1x16()` | 27–54 | `cvt.rn.satfinite.e2m1x2.f32` — **SM100+** | ❌ INCOMPATIBLE | Software FP32->E2M1 packer |
| `kv_cache_nvfp4_dequant_f16x8()` | 122–143 | `__nv_fp4x2_e2m1` (l.136) + `<cuda_fp4.h>` (l.12) — **SM100+** | ❌ INCOMPATIBLE | Type and header are purely Blackwell |
| `kv_cache_nvfp4_dequant_f16x16()` | 150–172 | Same as above — `__nv_fp4x2_e2m1` (l.161) | ❌ INCOMPATIBLE | Same as above |

---

## 8. qsa/fp8_e4m3_row_codec.cuh — FP8 E4M3 row KV-cache codec

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `kv_cache_fp8_code2_to_half2()` | 71–75 | `__nv_fp8x2_e4m3` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8->FP16 decode |
| `kv_cache_fp8_quant_code()` | 59–62 | `__nv_cvt_float_to_fp8(... __NV_E4M3)` — **SM89+** API | 🔶 NEEDS INVESTIGATION | Software FP32->FP8 quantization |
| `kv_cache_fp8_quant_code2()` | 64–69 | `__nv_cvt_float2_to_fp8x2(... __NV_E4M3)` — **SM89+** API | 🔶 NEEDS INVESTIGATION | Same as above |

---

## 9. qsa/attention.cu — QSA sparse attention kernel

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `mma_bf16()` / `mma_f16()` (via `Elem<>`) | 82, 97 | SM80+ / SM70+ | ✅ COMPATIBLE | QK^T and PV MMA BF16/FP16 |
| `ldmatrix_x2/x4/x4_t` | 425–434, 463, 561–573 | SM75+ | ✅ COMPATIBLE | |
| K8V8 format: `kv_cache_fp8_code2_to_half2()` | 222 | **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8 decode |
| K8V4 format: `kv_cache_nvfp4_dequant_f16x16()` | 307–308 | **SM100+** (`__nv_fp4x2_e2m1`) | ❌ INCOMPATIBLE | Software NVFP4 pipeline or exclude K8V4 |
| BF16 format (entire path) | 153–169 | No Blackwell dependencies | ✅ COMPATIBLE | **BF16 format fully compatible** |

---

## 10. dflash/dflash.cu — DFlash speculative decoding kernels

| Element | Lines | Blackwell dependency | SM86 Status | Notes |
|---------|-------|----------------------|-------------|-------|
| All RMSNorm, RoPE, conv, attention | 79–607+ | Pure BF16/FP32 FMA | ✅ COMPATIBLE | No Blackwell instructions |
| `dflash_score_supplement_fp8_kernel` | 775–849 | `__nv_fp8x2_e4m3` (l.806) — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8 or BF16 alternative |

---

## 11. gdn/ — Gated Delta Network kernels

Files: `kernels/gdn/causal_conv1d.cuh`, `gating.cuh`, `conv.cu`, `norm.cu`, `prefill.cu`, `recurrent.cu`

| Element | Blackwell dependency | SM86 Status | Notes |
|---------|----------------------|-------------|-------|
| All arithmetic (FP32/BF16 recurrence, conv1d, gating) | None | ✅ COMPATIBLE | No Blackwell instructions |
| PDL usage (`pdl_trigger/wait/coherent/load_settled`) | SM90+ API | ❌ INCOMPATIBLE | Pervasive: conv.cu l.56,82; recurrent.cu l.245–261, 321–334 |

---

## 12. gr/gr.cu — Gated Residual mixing kernels

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `gr_norm_kernel` | 51–124 | Pure FP32 FMA + BF16 pack | ✅ COMPATIBLE | |
| `decode_e4m3x8()` | 147–157 | `__nv_fp8x2_e4m3` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8 decode |
| `gr_norm_down_kernel` | 190–574 | FP8 + **`__cluster_dims__(4,1,1)`** (l.190) + cluster ops | ❌ INCOMPATIBLE | Cluster ops SM90+; must be removed and replaced with global memory reduction |
| PDL usage + `pdl_launch()` | 232–235, 605 | SM90+ API | ❌ INCOMPATIBLE | No-op stubs + standard launch |

**Critical note:** `gr_norm_down_kernel` uses `__cluster_dims__(4,1,1)` (l.190), `cg::this_cluster()` and `cluster.map_shared_rank()` — **Thread Block Clusters** from SM90+. On SM86 this requires a rewrite without clusters.

---

## 13. head/ — Output head kernels

| Element | Blackwell dependency | SM86 Status | Notes |
|---------|----------------------|-------------|-------|
| Standard CUDA operations (argmax, sampling, gather) | None | ✅ COMPATIBLE | Pure FP32/BF16 |
| PDL usage in `embed_gather.cu` | SM90+ API | ❌ INCOMPATIBLE | `pdl_wait/trigger/coherent/launch` (l.19–23, 61) |

---

## 14. mtp/mtp.cu — Multi-Token Prediction kernels

| Element | Blackwell dependency | SM86 Status | Notes |
|---------|----------------------|-------------|-------|
| RMSNorm, merge streams | None | ✅ COMPATIBLE | Pure FP32/BF16 |
| PDL usage | SM90+ API | ❌ INCOMPATIBLE | `pdl_wait/trigger/coherent/launch` (l.42–44, 81–90, 111, 132) |

---

## 15. ple/ple.cu — PLE n-gram table kernels

| Element | Lines | Blackwell dependency | SM86 Status | Required change |
|---------|-------|----------------------|-------------|-----------------|
| `ple_dequant_fp8_kernel` | 37–62 | `__nv_fp8x2_e4m3` — **SM89+** type | 🔶 NEEDS INVESTIGATION | Software FP8 decode |
| `ple_gather_dequant_fp8_kernel` | 66–117 | Same as above | 🔶 NEEDS INVESTIGATION | Software FP8 decode |
| `ple_gate_kernel` / `ple_conv_kernel` / `ple_fold_kernel` | 143–296 | Pure FP32/BF16 | ✅ COMPATIBLE | |
| PDL usage (all launchers) | passim | SM90+ API | ❌ INCOMPATIBLE | No-op stubs + standard launch |

---

## 16. loop/loop_ops.cu — Loop adapter kernels

| Element | Blackwell dependency | SM86 Status | Notes |
|---------|----------------------|-------------|-------|
| All operations (FP32/BF16 RMSNorm, mixing, CD) | None | ✅ COMPATIBLE | No PDL, no Blackwell instructions |

---

## 17. linear/bf16/bf16_gemv.cuh — BF16 GEMV

| Element | Blackwell dependency | SM86 Status | Notes |
|---------|----------------------|-------------|-------|
| Pure BF16/FP32 FMA + ldmatrix | None | ✅ COMPATIBLE | Standard SM75+ |

---

## Summary — consolidated compatibility matrix

| # | Kernel / Module | File | Main Blackwell dependency | SM86 Status | Required change |
|---|-----------------|------|---------------------------|-------------|-----------------|
| 1 | `ldmatrix_*` | common/mma.cuh:11–35 | — | ✅ COMPATIBLE | None |
| 2 | `mma_bf16` / `mma_f16` | common/mma.cuh:37–53 | — | ✅ COMPATIBLE | None |
| 3 | `mma_f16_f16acc` | common/mma.cuh:57–73 | SM120 rate boost | ⚠️ DEGRADED | None (works, but without 2x rate) |
| 4 | `mma_s8` | common/mma.cuh:75–81 | — | ✅ COMPATIBLE | None |
| 5 | `mma_fp8_e4m3` | common/mma.cuh:83–90 | SM100 `kind::f8f6f4` | ❌ INCOMPATIBLE | Exclude; fallback A16 GEMM |
| 6 | `mma_tf32*` | common/mma.cuh:92–105 | — | ✅ COMPATIBLE | None |
| 7 | `mma_nvfp4_e4m3` | common/mma.cuh:107–127 | SM100 `kind::mxf4nvf4` | ❌ INCOMPATIBLE | Exclude; no hardware fallback. |
| 8 | `pdl_trigger/wait/launch` | common/pdl.cuh:38,40,58–72 | SM90 API | ❌ INCOMPATIBLE | No-op stubs + standard launch |
| 9 | `pdl_coherent/load_settled` | common/pdl.cuh:43–55 | — | ✅ COMPATIBLE | None |
| 10 | MoE decode (NVFP4) | moe/moe_decode.cu | SM100 E2M1 + SM89 E4M3 cvt | ❌ INCOMPATIBLE | Software NVFP4 pipeline or BF16 weights |
| 11 | MoE prefill (NVFP4) | moe/moe_prefill.cu | SM100 E2M1 + SM89 E4M3 cvt | ❌ INCOMPATIBLE | Same as above |
| 12 | NVFP4 quantization | linear/quantize.cu | SM100 `cvt.e2m1x2.f32` | ❌ INCOMPATIBLE | Software E2M1 quantizer |
| 13 | FP8 A8 MMA GEMM | linear/fp8/fp8_a8_mma.cuh | SM100 `mma_fp8_e4m3` | ❌ INCOMPATIBLE | Exclude; use A16 fallback |
| 14 | FP8 GEMV (T=1) | linear/fp8/fp8_gemv.cuh | SM89 `__nv_fp8x2_e4m3` | 🔶 NEEDS INVESTIGATION | Software FP8 decode; PDL stubs |
| 15 | FP8 SIMT (multi-T) | linear/fp8/fp8_simt.cuh | SM89 `__nv_fp8x2_e4m3` | 🔶 NEEDS INVESTIGATION | Same as above |
| 16 | FP8 A16 codec | linear/fp8/fp8_a16_codec.cuh | SM89 `__nv_fp8x2_e4m3` | 🔶 NEEDS INVESTIGATION | Software FP8->BF16 widening |
| 17 | FP8 A16 GEMM MMA [HEAD] | linear/fp8/fp8_a16_gemm_mma.cuh | SM89 decode + SM80 MMA | 🔶 NEEDS INVESTIGATION | **Best candidate for main fallback** |
| 18 | FP8 A16 K-split MMA | linear/fp8/fp8_a16_ksplit_mma.cuh | SM89 decode + SM80 MMA | 🔶 NEEDS INVESTIGATION | Same as above |
| 19 | NVFP4 KV codec | qsa/nvfp4_group16_codec.cuh | SM100 `cuda_fp4.h`, `cvt.e2m1x2` | ❌ INCOMPATIBLE | Software NVFP4 or exclude K8V4 |
| 20 | FP8 E4M3 row codec | qsa/fp8_e4m3_row_codec.cuh | SM89 `__nv_fp8x2_e4m3` | 🔶 NEEDS INVESTIGATION | Software FP8 decode/encode |
| 21 | QSA attention (BF16) | qsa/attention.cu | — | ✅ COMPATIBLE | BF16 format fully OK; PDL stubs |
| 22 | QSA attention (K8V8) | qsa/attention.cu | SM89 FP8 decode | 🔶 NEEDS INVESTIGATION | Depends on software E4M3 |
| 23 | QSA attention (K8V4) | qsa/attention.cu | SM100 NVFP4 V decode | ❌ INCOMPATIBLE | Software NVFP4 or exclude format |
| 24 | DFlash kernels | dflash/dflash.cu | — | ✅ COMPATIBLE | No Blackwell dependencies (except FP8 supplement) |
| 25 | DFlash FP8 supplement | dflash/dflash.cu:775–849 | SM89 `__nv_fp8x2_e4m3` | 🔶 NEEDS INVESTIGATION | Software FP8 or BF16 alternative |
| 26 | GDN arithmetic | gdn/*.cu, *.cuh | — | ✅ COMPATIBLE | Pure FP32/BF16 |
| 27 | GDN PDL usage | gdn/*.cu, *.cuh | SM90 API | ❌ INCOMPATIBLE | No-op stubs + standard launch |
| 28 | GR norm (standalone) | gr/gr.cu:51–124 | — | ✅ COMPATIBLE | No Blackwell dependencies |
| 29 | GR norm_down (FP8+cluster) | gr/gr.cu:190–574 | SM89 FP8 + SM90 clusters | ❌ INCOMPATIBLE | Software FP8 + remove `__cluster_dims__` |
| 30 | Head kernels (argmax, sampling) | head/*.cu | — | ✅ COMPATIBLE | No Blackwell dependencies |
| 31 | Embed gather PDL | head/embed_gather.cu | SM90 API | ❌ INCOMPATIBLE | Standard launch |
| 32 | MTP arithmetic | mtp/mtp.cu | — | ✅ COMPATIBLE | Pure FP32/BF16 |
| 33 | MTP PDL usage | mtp/mtp.cu | SM90 API | ❌ INCOMPATIBLE | Standard launch |
| 34 | PLE dequant (FP8) | ple/ple.cu:37–117 | SM89 `__nv_fp8x2_e4m3` | 🔶 NEEDS INVESTIGATION | Software FP8 decode |
| 35 | PLE mix/conv/fold | ple/ple.cu:143–296 | — | ✅ COMPATIBLE | Pure FP32/BF16 |
| 36 | PLE PDL usage | ple/ple.cu (launchers) | SM90 API | ❌ INCOMPATIBLE | Standard launch |
| 37 | Loop ops | loop/loop_ops.cu | — | ✅ COMPATIBLE | No Blackwell dependencies, no PDL |
| 38 | BF16 GEMV | linear/bf16/bf16_gemv.cuh | — | ✅ COMPATIBLE | Standard SM75+ |

---

## Impact of Programmatic Dependent Launch (PDL) on SM86

### Scope of usage

PDL is **widely used** in qwengine to overlap weight prefetching with the execution of the previous kernel.

| Module | Files | PDL functions |
|--------|-------|---------------|
| MoE decode | `moe/moe_decode.cu` | `pdl_trigger()` (l.205, 298), `pdl_wait()` (l.208, 297, 434), `pdl_coherent()` (l.210), `pdl_load_settled()` (l.404–405) |
| GR norm_down | `gr/gr.cu` | `pdl_wait()` (l.232), `pdl_trigger()` (l.235), `pdl_coherent()` (l.244) |
| FP8 GEMV | `linear/fp8/fp8_gemv.cuh` | `pdl_coherent()` (l.190), `pdl_trigger()` (l.218), `pdl_wait()` (l.224) |
| FP8 SIMT | `linear/fp8/fp8_simt.cuh` | `pdl_coherent()` (l.174), `pdl_trigger()` (l.308), `pdl_wait()` (l.314) |
| QSA attention | `qsa/attention.cu` | `pdl_trigger/wait/coherent` (l.359–364, 659–663) |
| GDN conv/recurrent | `gdn/conv.cu`, `gdn/recurrent.cu` | `pdl_trigger()` (l.56, 82), `pdl_wait()` (l.64, 91), `pdl_load_settled()` (l.60, 87) |
| PLE | `ple/ple.cu` | `pdl_trigger/wait/coherent` in dequant, gate, conv, fold |
| Head/MTP | `head/embed_gather.cu`, `mtp/mtp.cu` | `pdl_wait/trigger/coherent/launch` |

### Adaptation strategy for SM86

```cpp
// File: kernels/common/pdl_sm86.cuh (alternative to pdl.cuh)
#pragma once
// SM86 does not have griddepcontrol — all PDL operations become no-ops.
__device__ __forceinline__ void pdl_trigger() {}
__device__ __forceinline__ void pdl_wait()    {}

template <class T>
__device__ __forceinline__ T* pdl_coherent(T* pointer) {
    asm("" : "+l"(pointer));  // optimizer fence — works on every architecture
    return pointer;
}

__device__ __forceinline__ int pdl_load_settled(const int* p) {
    return *p;  // normal load; without PDL the previous kernel has already finished
}

template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem,
                       cudaStream_t stream, Args&&... args) {
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
    return cudaGetLastError();
}
```

### Performance impact of losing PDL

1. **No weight prefetch overlap** — each kernel waits for the previous one to finish before loading weights from DRAM.
2. **Additional launch latency** — sequential execution instead of programmatic overlap.
3. **Estimated overhead:** ~5–15% throughput for decode, lower for compute-bound prefill.

PDL is a performance optimization, not a correctness feature — without it the results are identical, but with higher latency.

---

## Critical blockers for SM86

### Blocker 1: No hardware E2M1 (NVFP4) decode/encode
- **Affects:** `cvt.rn.bf16x2.e2m1x2` (SM100), `cvt.rn.satfinite.e2m1x2.f32` (SM100), `__nv_fp4x2_e2m1` / `<cuda_fp4.h>` (SM100)
- **Impact:** MoE decode/prefill, KV-cache K8V4 format, NVFP4 quantization
- **Resolution:** Software LUT-based E2M1 codec or migration to BF16/FP8 weights

### Blocker 2: No hardware FP8 MMA (`mma_fp8_e4m3`)
- **Affects:** `fp8_a8_mma.cuh` — entire A8 GEMM path
- **Impact:** Prefill compute throughput
- **Resolution:** Use `fp8_a16_gemm_mma.cuh` (BF16 MMA with software FP8 decode) as fallback

### Blocker 3: No Programmatic Dependent Launch
- **Affects:** All modules using PDL (see table above)
- **Impact:** Performance (~5–15% decode throughput)
- **Resolution:** No-op stubs + sequential launch

### Blocker 4: No Thread Block Clusters (`__cluster_dims__`)
- **Affects:** `gr/gr.cu` — `gr_norm_down_kernel` (l.190)
- **Impact:** Fused GR norm+down kernel requires rewrite
- **Resolution:** Alternative implementation with global memory reduction between CTAs

### Blocker 5: `<cuda_fp8.h>` / `<cuda_fp4.h>` types on SM86
- **Affects:** All modules using `__nv_fp8x2_e4m3`, `__nv_fp4x2_e2m1`
- **Impact:** FP8 decode in GEMV, SIMT, A16 codec, PLE, QSA K8V8, DFlash supplement
- **Resolution:** Verify software fallback of `<cuda_fp8.h>` in CUDA 12+ for `sm_86`; for `<cuda_fp4.h>` — full software pipeline

---

## Migration path — prioritized steps

| Priority | Step | Difficulty | Impact |
|----------|------|------------|--------|
| **P0** | Create `pdl_sm86.cuh` with no-op stubs and replace include in SM86 build | Low | Unblocks compilation of all kernels |
| **P0** | Verify whether `<cuda_fp8.h>` provides software fallback for `sm_86` in CUDA 12.x | Low | Unblocks FP8 GEMV, SIMT, A16 codec, PLE, QSA K8V8 |
| **P1** | Exclude `fp8_a8_mma.cuh` from SM86 compilation; measure throughput of `fp8_a16_gemm_mma` as fallback | Medium | Prefill compute path |
| **P1** | Rewrite `gr_norm_down_kernel` without `__cluster_dims__` | Medium | GR fused kernel |
| **P2** | Software NVFP4 codec (LUT-based E2M1 encode/decode) or migrate MoE to BF16 weights | High | MoE decode/prefill, KV K8V4 |
| **P2** | Exclude `<cuda_fp4.h>` from SM86 compilation; enforce BF16 or K8V8 KV-cache format | Medium | QSA attention K8V4 path |
| **P3** | Optimization: inline software E4M3 decode (bit manipulation) for cases without `<cuda_fp8.h>` fallback | High | FP8 paths without `<cuda_fp8.h>` |

---

*Generated based on source code audit of `qwengine/src/kernels/`. All line numbers verified at the time of document creation.*