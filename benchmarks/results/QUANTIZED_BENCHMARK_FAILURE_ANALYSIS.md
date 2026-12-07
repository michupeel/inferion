# Quantized Benchmark Failure Investigation Report

**Date**: 2026-12-06  
**Commit**: 8fca21ab1e5e02b8e54e2143c51500af7a296317  
**GPU**: NVIDIA GeForce RTX 3090 (SM86)  
**Result**: 1/60 tests passed, 59 failed

---

## Executive Summary

The quantized benchmark failure was caused by **multiple interacting issues**:

1. **Correctness gate bug**: Tests with excellent numerical accuracy (L2 error ~0.0002, cosine similarity = 1.0) were incorrectly marked as failures
2. **Zero-error anomaly**: IQ4_XS and NVFP4 formats reported exactly zero L2 error across all workloads, indicating potential kernel execution issues
3. **Incomplete benchmark coverage**: Only "warp" variant was tested; "unfused" variant advertised but never executed
4. **Misleading workload dispatch**: T=4, T=8, and prefill workloads executed as single-token GEMV without proper batched verification

---

## Task 1 — Correctness Gate Diagnosis

### Root Cause Analysis

The correctness gate in `numerical_correctness.h` had several issues:

#### Issue 1: Mean Absolute Error Handling
```cpp
// OLD CODE (buggy)
m.mean_abs_error = (m.nan_count + m.inf_count > 0) ? -1 : sum_abs / n;
```

When NaN/Inf were present, `mean_abs_error` was set to -1. The gate check then skipped validation:
```cpp
if (m.mean_abs_error >= 0 && m.mean_abs_error > t.mean_abs) return false;
```

This allowed tests with NaN/Inf to pass the mean_abs check, but they would fail on `has_nan_or_inf`.

#### Issue 2: Cosine Similarity for Zero-Norm Vectors
```cpp
// OLD CODE (buggy)
m.cosine_similarity = (denom > 0) ? dot / denom : 1;
```

When both vectors were zero (or near-zero), cosine similarity defaulted to 1.0, which is mathematically undefined but could mask actual computation failures.

#### Issue 3: No Diagnostic Information
The gate provided no explanation of **which** conditions failed, making debugging extremely difficult.
### Fixes Implemented

1. **Improved NaN/Inf handling**: Track valid element count and properly flag all-NaN/Inf cases
2. **Zero-norm vector detection**: Distinguish between truly-zero vectors (cos=1.0) and mismatched norms (cos=0.0)
3. **Diagnostic function**: Added `diagnose_gate_failure()` to explain exactly which thresholds were violated

### Correctness Gate Conditions

The gate checks **five conditions** in order:

| Condition | Threshold Example (Q8_0) | Purpose |
|-----------|--------------------------|---------|
| `has_nan_or_inf` | N/A | Reject any NaN/Inf outputs |
| `max_abs_error` | ≤ 0.1 | Catch large individual errors |
| `mean_abs_error` | ≤ 0.01 | Detect systematic bias |
| `relative_l2_error` | ≤ 0.05 | Measure overall accuracy |
| `cosine_similarity` | ≥ 0.99 | Verify directional alignment |

**All conditions must pass** for a test to succeed.

---

## Task 2 — Zero Error Investigation

### Observed Behavior

IQ4_XS and NVFP4_SW formats reported:
- **Relative L2 error**: Exactly 0.0 across all workloads
- **Cosine similarity**: Exactly 1.0 across all workloads
- **Correctness**: Still marked as FAILED

This pattern suggests the GPU kernels may not be executing correctly, leaving output buffers in their initialized state (zeros).

### Potential Causes

1. **CUDA kernel launch failures**: Silent errors leaving outputs uninitialized
2. **Incorrect memory allocation**: Output buffers not properly allocated or copied
3. **Kernel implementation bugs**: Dequantization or GEMV logic producing zero outputs
4. **Synchronization issues**: Kernel not completing before output validation

### Recommended Investigation Steps

1. **Add sentinel values**: Initialize output buffers with non-zero patterns before kernel execution
2. **Check CUDA return codes**: Verify all `cudaMemcpy` and kernel launches succeed
3. **Validate weight generation**: Ensure quantized weights are non-trivial (non-zero scales, valid quantization codes)
4. **CPU dequantization parity**: Compare CPU reference outputs against GPU outputs element-by-element