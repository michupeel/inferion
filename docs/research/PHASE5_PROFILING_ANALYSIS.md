# Phase 5 Profiling Analysis Report

**Date:** 2026-12-08  
**Branch:** `research/upstream-cuda-profiling`  
**Status:** Infrastructure recovered, analysis complete, optimization planning ready

---

## Executive Summary

Phase 5 profiling infrastructure has been successfully recovered and validated. Five profiling runs were completed on 2026-12-08, producing actionable performance data despite initial tooling issues. The parser now correctly distinguishes standalone CLI runs from server protocol runs, and Nsight trace analysis tools are operational.

**Key Findings:**
- **Baseline Performance:** 224.75 tok/s (MTP K2, 1024 tokens) vs historical 247.56 tok/s baseline
- **Expert Cache:** 9501 slots (T3 run), 9448 slots (T1 profile run)
- **Top Bottleneck:** `q8_0_hoisted_rows_kernel` — 230.09 ms total, 17596 calls
- **Doorbell Overhead:** `wait_flag_ge_kernel` — 63.16 ms total with 17.44 ms outlier
- **MTP Acceptance:** 81.5% (634/778 drafts accepted), 2.63 tokens/round

---

## 1. Profiling Runs Summary

### 1.1 Failed Run (19:49:09)
- **Issue:** Nsight `--trace=cuda,nvtx,osrt` parameter unsupported on Windows
- **Exit Code:** 1
- **Resolution:** Removed `osrt` from trace parameters in commit `cd166fa`

### 1.2 Nsight CUDA Graph Trace (19:50:11)
- **Configuration:** 2048 tokens requested, CUDA graph tracing enabled
- **Exit Code:** 0 (profiler success)
- **Artifacts:** `.nsys-rep` report and SQLite database generated
- **Issue:** Engine stdout/stderr not captured in engine.log despite `--show-output=true`
- **Kernel Launches:** 2302 cudaGraphLaunch events visible
- **Limitation:** Cannot confirm actual token generation from log alone

### 1.3 Nsight CUDA Graph Node Trace (19:53:54)
- **Configuration:** 256 tokens, `--cuda-graph-trace=node` for detailed kernel decomposition
- **Exit Code:** 0
- **Artifacts:** Detailed per-kernel timeline available
- **Analysis:** 142,427 total kernel launches captured
- **Key Insight:** Enables separation of initialization, prefill, drafting, verification, and commit phases

### 1.4 Internal Profiler T1 (19:55:13)
- **Configuration:** 
  - `STRATA_VERIFY_PROFILE=1`
  - `STRATA_SPEC_T_CYCLE=1` (forces T1 window only)
  - MaxNew=512
- **Results:**
  - 512 tokens / 512 rounds
  - **Decode:** 106.46 tok/s
  - **Prefill:** 1251.37 tok/s (513 tokens in 410 ms)
  - **TTFT:** 502.4 ms
  - **MTP Drafting:** 1.532 ms/round (511 rounds)
  - **Draft Acceptance:** 0/0 (SPEC_T_CYCLE=1 disables speculation)
  - **Expert Cache:** 9448 slots
  - **Wait for Rings:** 6.686 ms/round
  - **CPU Pool:** 0.357 ms/round

### 1.5 Normal MTP K2 with VERIFY_PROFILE (20:08:11)
- **Configuration:**
  - `STRATA_VERIFY_PROFILE=1`
  - `STRATA_SPEC_T_CYCLE` unset (natural T3 window)
  - MaxNew=1024
- **Results:**
  - 1024 tokens / 390 rounds
  - **Decode:** 224.75 tok/s
  - **Prefill:** 1336.53 tok/s (513 tokens in 383.8 ms)
  - **TTFT:** 474.5 ms
  - **MTP Drafting:** 1.669 ms/round (389 rounds)
  - **Draft Acceptance:** 634/778 (81.5%)
  - **Tokens per Round:** 2.63
  - **Expert Cache:** 9501 slots
  - **Wait for Rings:** 8.539 ms/round
  - **CPU Pool:** 0.496 ms/round
  - **Host:** 0.021 ms/round
---

## 2. Nsight Trace Analysis (19:53:54 — CUDA Graph Node Mode)

### 2.1 Top Kernels by Total Execution Time

| Kernel | Calls | Total (ms) | Avg (ms) | Max (ms) | Category |
|--------|-------|------------|----------|----------|----------|
| q8_0_hoisted_rows_kernel | 17,596 | 230.09 | 0.0131 | 1.544 | Dense projections |
| native_kernel | 218 | 167.78 | 0.7696 | 1.972 | Mixed (prefill/decode) |
| native_gu_fused_kernel | 4,114 | 137.61 | 0.0334 | 1.266 | MoE gate/up fused |
| native_mmvq_multi_kernel | 7,184 | 108.90 | 0.0152 | 5.134 | MMVQ projections |
| native_q6_k_mmvq_kernel | 195 | 97.45 | 0.4997 | 2.109 | Q6_K output head |
| native_down_lds_kernel | 4,114 | 85.98 | 0.0209 | 1.403 | MoE down projection |
| gr_up_q8_tc_kernel | 7,938 | 79.74 | 0.0100 | 0.467 | Hyper-connection up |
| wait_flag_ge_kernel | 3,920 | 63.16 | 0.0161 | **17.441** | Doorbell synchronization |
| gr_down_q8_fast_kernel | 7,938 | 60.59 | 0.0076 | 0.652 | Hyper-connection down |
| native_mmvq_il_kernel | 97 | 60.37 | 0.6224 | 1.271 | IL tables (Q6_K) |

### 2.2 Doorbell Operations Breakdown

| Operation | Calls | Total (ms) | Avg (ms) |
|-----------|-------|------------|----------|
| wait_flag_ge_kernel | 3,920 | 63.16 | 0.0161 |
| doorbell_publish_res_kernel | 3,920 | 14.78 | 0.0038 |
| copy_rows_from_mapped_kernel | 3,920 | 12.43 | 0.0032 |
| resident_hits_plan_kernel | 3,920 | 11.19 | 0.0029 |

**Total doorbell overhead:** 101.56 ms (3.7% of trace duration)
  - **Commit:** 0.015 ms/round