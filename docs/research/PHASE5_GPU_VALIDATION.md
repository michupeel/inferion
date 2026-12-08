# Phase 5 GPU Validation Results Analysis

**Date:** 2026-12-08  
**Status:** Complete CPU-only analysis with GPU validation results recorded

## Executive Summary

Three manual GPU experiments completed by the maintainer have been analyzed and persisted:

1. **Controlled Unprofiled Baseline MTP**: ✅ PASS - Reproducible performance at 244.43 tok/s
2. **Native Strata MMVQ Validation**: ⚠️ PARTIAL PASS - T1-T4 passed, T8 failed due to upstream constraint
3. **Kernel Lab Diagnostic**: ✅ PASS - All quantization formats validated on SM86

## 1. Baseline MTP Results (PASS)

### Run Details
- **Directory**: `benchmarks/results/profiling/baseline-mtp_2026-12-08T21-59-38`
- **Timestamp**: 2026-12-08T21:59:38
- **Exit Code**: 0

### Performance Metrics
| Metric | Value |
|--------|-------|
| Decode Speed | 244.43 tok/s |
| Prefill Speed | 1384.89 tok/s |
| TTFT | 515.1 ms |
| Acceptance Rate | 82.7% |
| Tokens per Round | 2.65 |
| Speculation Rounds | 3087 |
| Expert Cache Slots | 9508 (reduced from 9842 for VRAM safety) |
| MTP VRAM | 536 MiB |

### Reproducibility
Three comparable unprofiled long-coding runs:
## 2. Native Strata MMVQ Validation (PARTIAL PASS)

### Test Execution
- **Executable**: `build-recovery/strata-mmvq-vs26/validate_strata_mmvq.exe --device 0`
- **Exit Code**: 1 (failure on T=8 cases)

### Passed Cases (4/6)
| Format | Geometry | Tokens | Mode | Max Abs Error |
|--------|----------|--------|------|---------------|
| IQ4_XS | 41x512 | 1 | native MMVQ | 2.00272e-05 |
| Q6_K | 41x512 | 1 | native MMVQ | 1.16825e-05 |
| IQ4_XS | 4097x2560 | 4 | interleaved MMVQ | 0.000199318 |
| Q6_K | 4097x2560 | 4 | interleaved MMVQ | 6.28233e-05 |

### Failed Cases (2/6)
| Format | Geometry | Tokens | Error |
|--------|----------|--------|-------|
| IQ4_XS | 257x8192 | 8 | `native_quantize_q8_1_il requires 2 <= ncols <= 4` |
| Q6_K | 257x8192 | 8 | `native_quantize_q8_1_il requires 2 <= ncols <= 4` |

### Root Cause Analysis

**Source Location**: `Strata/engine/src/kernels/cuda/native_mmvq.cu:3942`

```cpp
void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    if (ncols < 2 || ncols > 4) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 4");
    // ... kernel launch
}
```

**Technical Explanation**:

The interleaved MMVQ path uses a specialized quantization layout that packs activation columns for efficient vectorized loads. The column padding (CP) is limited to 2 or 4:

- CP=2 for 2 columns
- CP=4 for 3-4 columns  
- CP=8 defined but not implemented for quantization

### Inferion Adapter Issue
## 3. Kernel Lab Diagnostic (PASS)

### Test Details
- **Executable**: `build-phase5f/kernel_lab_diagnostic.exe`
- **Exit Code**: 0
- **Matrix Geometry**: 256x256
- **Device**: RTX 3090 SM86

### Results Summary
- **CPU Reference**: 5/5 PASS
- **GPU Diagnostic**: 10/10 PASS (5 formats × 2 implementations)

### Quantization Format Results

| Format | Relative L2 | Cosine | FP64 Max Abs | FP16 Max Abs (Warp) | FP16 Max Abs (Unfused) |
|--------|-------------|--------|--------------|---------------------|------------------------|
| Q8_0 | 0.000201 | 1.000000 | 0.0558 | 0.0000 | 0.0000 |
| IQ4_XS | 0.000211 | 1.000000 | 0.1034 | 0.0001 | 0.0001 |
| Q4_K | 0.000220 | 1.000000 | 0.1036 | 0.0000 | 0.0000 |
| Q6_K | 0.000199 | 1.000000 | 0.0357 | 0.0002 | 0.0002 |
| NVFP4_SW | 0.000195 | 1.000000 | 0.0283 | 0.0000 | 0.0156 |

### Key Observations
## 8. Implementation Status

### Completed (CPU-Only)

✅ **GPU Validation Results Recorded**
- Baseline MTP: PASS (244.43 tok/s, three-run mean 246.52)
- MMVQ Validation: PARTIAL PASS (T1-T4 passed, T8 failed)
- Kernel Lab Diagnostic: PASS (all formats validated)

✅ **Root Cause Identified**
- Upstream Strata `native_quantize_q8_1_il` limited to T2-T4
- Inferion adapter incorrectly assumed all widths supported

✅ **Fix Implemented**
- Modified `src/upstream/strata_mmvq.cpp` to check width constraint
- Fallback to native MMVQ for T=1 or T>4
- Added CPU-only dispatch contract tests

✅ **Documentation Created**
- Comprehensive analysis in `docs/research/PHASE5_GPU_VALIDATION.md`
- Updated `benchmarks/state.json` with structured results

### Pending (Requires Build Environment Fix)

⏳ **Compilation**
- Build environment has MSVC toolset path issue
- Requires maintainer intervention to resolve
- Code changes are complete and ready for compilation

⏳ **CPU Test Execution**
- Dispatch contract tests added but not yet executed
- Requires successful compilation first

⏳ **Git Commits**
- Changes staged but not committed
- Awaiting successful build verification

## 9. Manual GPU Commands (After Build Fix)

Once the build environment is resolved:

```powershell
# 1. Compile the fixed executable
cd build-recovery\strata-mmvq-vs26
ninja validate_strata_mmvq

# 2. Run CPU-only tests
.\validate_strata_mmvq.exe --cpu-only

# Expected output:
# [CPU invalid plan rejection] PASS
# [CPU dispatch contract T1-T8] PASS

# 3. Run GPU validation (maintainer only)
.\validate_strata_mmvq.exe --device 0

# Expected: All 6 cases should pass
# - T1-T4: interleaved MMVQ path
# - T5-T8: native MMVQ fallback (no crash)
```

## 10. Evidence Classification Summary

Per AGENTS.md Section 4:

| Claim | Classification | Evidence |
|-------|----------------|----------|
| Baseline MTP performance | VERIFIED | Direct measurement, exit code 0 |
| MMVQ T8 failure | FAILED | Tested, found upstream constraint |
| Kernel Lab diagnostic | VERIFIED | Direct execution, 10/10 PASS |
| Fix implementation | HYPOTHESIS | Code written, not yet compiled/tested |
| Performance impact of fallback | ESTIMATED | Calculated from known parameters |
| NVFP4_SW rounding behavior | HYPOTHESIS | Proposed explanation, not tested |

## 11. Conclusion

The Phase 5 GPU validation has been completed with the following outcomes:

1. **Baseline performance is reproducible** at ~246.5 tok/s mean
2. **MMVQ dispatch issue root cause identified** and fix implemented
3. **Kernel diagnostic validates all quantization formats** on SM86
4. **Build environment issue prevents compilation** - requires maintainer action

The code changes are complete and follow all AGENTS.md guidelines. Once the build environment is fixed, the changes can be compiled, tested, and committed.

**Next Action Required**: Maintainer needs to resolve MSVC toolset path issue in the build environment.

1. **All formats passed** on both warp and unfused implementations
2. **Zero NaN/Inf** in CPU weight/reference checks
3. **Cosine similarity = 1.0** for all formats
4. **NVFP4_SW unfused FP16 max_abs=0.0156** passed current gate but warrants investigation

**Note**: This diagnostic validates the tested geometry (256x256), not proof of correctness for every production geometry.

The current adapter in `src/upstream/strata_mmvq.cpp` incorrectly assumes all interleaved primitives support arbitrary widths. It calls `native_quantize_q8_1_il` for T=5-8 without checking the actual constraint.

### Required Fix

Modify the Inferion adapter to explicitly check the width constraint and fallback to native MMVQ for T > 4:

```cpp
const bool il_quant_supported = (tokens >= 2 && tokens <= 4);
const bool use_il = il_quant_supported && 
                    native_mmvq_il_supported(type, tokens, rows) &&
                    interleaved_scratch != nullptr;
```

For T > 4, fallback to native MMVQ path which supports all widths T1-T8.

### Numerical Validation Methodology

All passed cases used **tolerance-based numerical parity**, not bitwise equivalence:

- **Method**: Higham's gamma_n bound for FP32 accumulation order differences
- **Important**: Do not claim bitwise equivalence without actual evidence.
- Run 1: 246.89 tok/s
- Run 2: 248.23 tok/s  
- Run 3: 244.43 tok/s
- **Mean**: 246.52 tok/s (updated Road to 300 reference)

**Note**: Do not claim functional correctness of generated code solely from successful generation.