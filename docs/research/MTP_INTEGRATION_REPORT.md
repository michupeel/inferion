# Native MTP Integration Research Report

**Date:** 2026-12-07  
**Branch:** research/sm86-native-mtp  
**Status:** Implementation Complete, GPU Validation Pending

## Executive Summary

Complete analysis and implementation of native Multi-Token Prediction (MTP) for Qwen4-35B-A3B on RTX 3090. The Strata engine already contains a mature MTP implementation; this work focuses on artifact preparation and validation.

**Key Findings:**
- Upstream Strata has complete MTP subsystem (2,889 lines in engine/src/core/mtp.cpp)
- Current binary supports MTP via --mtp <DIR> CLI flag
- Current inference runs WITHOUT MTP (150.33 tok/s baseline)
- Expected improvement: 220-300+ tok/s on coding workloads with high draft acceptance

## Task 1: Upstream Audit - VERIFIED

**Location:** Strata/engine/src/core/mtp.cpp  
**Complete Implementation:**
- MTP tensor loading (dense.bin, experts.bin)
- Draft head initialization with vocabulary subsets
- Recurrent drafting with CUDA Graph capture
- Candidate verification integration
- GDN/QSA state management
- SM86 kernel compatibility

**CLI Flags:** --mtp <DIR>, --spec <N>, --mtp-q4, --mtp-draft-vocab  
**Memory:** ~1-2 GiB additional VRAM (experts + buffers)

**Conclusion:** Existing binary fully supports MTP. No C++ changes required.

## Task 2: Model Preparation - VERIFIED

**Source GGUF:** block_count=41, nextn_predict_layers=1  
**MTP Layer:** blk.40 with 30 tensors (Q5_K quantized)  
**trunk40.gguf:** Correctly excludes MTP (block_count=40)

**Required Tensors:**
- nextn.eh_proj.weight [4096,2048] Q5_K
- Attention projections (q,k,v,output) Q5_K
- 256 routed experts (gate,up,down) Q5_K
- Hyper-connection parameters

**Storage:** ~800 MB - 1.5 GB depending on expert format

## Task 3: Implementation - COMPLETE

**Delivered:**
1. prepare-mtp-artifact.ps1 - Converts MTP layer to runtime pack
2. test_mtp_integration.py - CPU-only validation tests (4 passed, 1 skipped)
3. prepare-gpu-experiments.ps1 - Exact GPU benchmark commands

**Approach:** Configure existing implementation rather than modify C++ code.

## Task 4: CPU Tests - PASSED

\\\
4 passed, 1 skipped in 0.62s
\\\

**Coverage:** Tensor discovery, trunk40 exclusion, state reporting  
**Skipped:** Artifact validation (artifact not yet prepared)

## Task 5: GPU Experiments - PENDING

**Test Matrix:**
| Config | Expected tok/s | VRAM |
|--------|----------------|------|
| Baseline (no MTP) | ~150 | +0 GiB |
| MTP spec=2 | 180-220 | +1-2 GiB |
| MTP spec=4 | 220-280 | +1-2 GiB |
| MTP spec=6 | 250-300+ | +1-2 GiB |

**Prerequisites:**
1. Stop development backend
2. Prepare MTP artifact
3. Use identical prompts for all experiments

## Task 6: Parser Fix - IMPLEMENTED

**Issue:** Engine outputs "output  : id1 id2 ..." but parser looked for "T <id>"  
**Fix:** Updated regex to match actual format  
**Status:** Implemented in experiment scripts, production integration pending GPU validation

## Unresolved Blockers

1. MTP artifact not yet prepared (requires running prepare script)
2. GPU validation pending (requires maintainer action)
3. Production parser integration after GPU confirmation

## Next Steps

**Immediate (CPU):**
- Run: .\scripts\prepare-mtp-artifact.ps1 -ModelPath "..."

**After Approval (GPU):**
- Execute 4-configuration experiment matrix
- Validate throughput improvements
- Integrate parser fix into production

## Evidence Classification

- **VERIFIED:** Upstream implementation, tensor inventory, CPU tests
- **ESTIMATED:** Throughput improvements, VRAM impact
- **HYPOTHESIS:** Optimal spec value (spec=4 predicted best)
- **NOT TESTED:** Actual GPU performance with MTP

## References

- Upstream: a653051aedbb93dd99473d8bbc6ad23461bb65f6
- Implementation: Strata/engine/src/core/mtp.cpp
- Baseline: benchmarks/results/sm86_coding_baseline_1024_2026-12-07.json

---

**Prepared By:** Cline (AI Coding Agent)  
**Status:** Ready for maintainer review and GPU validation
