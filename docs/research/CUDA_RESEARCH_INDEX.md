# Native CUDA Research Index

**Purpose:** Canonical record of every native CUDA experiment performed in this repository,
so that completed work is not repeated and negative results remain visible.

**Convention:** Each entry states what was tested, the outcome classification, and whether a
proposed follow-up would genuinely add new evidence or merely repeat finished research.

## Outcome classifications

| Classification | Meaning |
|---|---|
| `RESOLVED` | The question was answered; no further work needed on that specific issue |
| `UNRESOLVED_CPU_COMPLETE` | CPU-side work is done and verified; GPU execution never happened |
| `NEGATIVE_RESULT` | Tested and found not to work or not to help; preserved deliberately |
| `SUPERSEDED` | Later work replaced the approach entirely |
| `NOT_TESTED` | Identified but never investigated |

---

## Phase 0 — Kernel lab (research branch `research/ampere-kernel-lab`)

### 0.1 FP16 GEMV vertical slice

- **Commits:** `18b1362`, `9045fed`, `c978e7b`
- **Files:** `src/kernels/sm86/gemv_fp16.cuh`, `include/inferion/kernels/bench_harness.h`,
  `benchmarks/kernels/kernel_lab_fp16.cu`
- **Outcome:** `RESOLVED` for CPU validation. The harness, workload definitions and latency
  distribution statistics are complete and tested.
- **Evidence:** `docs/benchmarks/fp16_baseline_18b1362.json`

### 0.2 Quantized GEMV kernels (Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4)

- **Commits:** `d21913a`, `7028215`, `9d35bfe`
- **Outcome:** `COMPILED_GPU_UNTESTED`. All kernels compile for SM86 and pass CPU numerical
  checks. No GPU execution result is recorded for any of them.

### 0.3 GGML block-size and dequantization correctness

- **Commit:** `b714358` — "correct GGML quantization block sizes and dequantization algorithms"
- **Outcome:** `RESOLVED`. Block sizes and dequantization now match pinned GGML references.
- **Evidence:** `test_ggml_reference.exe` reports Q6_K 256/256 and NVFP4_SW 128/128 weights
  matching pinned GGML, exit code 0.

### 0.4 First quantized benchmark run — failure

- **Commit:** `8fca21a`
- **Outcome:** `NEGATIVE_RESULT`, preserved deliberately. 1 of 60 tests passed; 59 failed.
- **Evidence:** `benchmarks/results/kernel_lab_quantized_2026-12-06T18_51_30Z.json` and
  `..._19_24_28Z.json`

### 0.5 Correctness gate bug — RESOLVED

- **Commit:** `88115b5` — "correct numerical correctness gate and add unit tests"
- **Question:** Were the 59 failures real kernel defects?
- **Answer:** No. Tests with excellent accuracy (L2 ≈ 0.0002, cosine = 1.0) were rejected by a
  buggy gate. Root causes: NaN/Inf handling set `mean_abs_error` to -1 which skipped validation,
  and zero-norm vectors defaulted cosine similarity to 1.0.
- **Outcome:** `RESOLVED`. Do not re-investigate the gate itself.
- **Evidence:** 13 CPU-only unit tests in `tests/unit/test_numerical_correctness.cpp`, all
  passing (verified: exit code 0, "ALL TESTS PASSED").

### 0.6 Quantized fixture and reference parity — RESOLVED

- **Commit:** `4b2e313` — "repair quantized fixture and reference parity"
- **Outcome:** `RESOLVED`. Added `src/kernels/sm86/quantized_fixtures.h` (265 lines) and
  `tests/quantization/ggml_reference_fixtures.h` (249 lines).
- **Evidence:** `test_fixture_generators.exe` passes for NVFP4_SW at seeds 42 and 137 with zero
  NaN and zero Inf, exit code 0.

### 0.7 FP16 output rounding in parity — RESOLVED

- **Commit:** `c938cce` — "account for fp16 output rounding in gemv parity"
- **Question:** Why did parity comparisons fail even with correct kernels?
- **Answer:** The reference accumulated in higher precision than the FP16 output path, so exact
  comparison was invalid.
- **Outcome:** `RESOLVED`. Added `include/inferion/kernels/half_dot_product.h` to round the
  reference through FP16 before comparison.
- **Evidence:** `test_half_dot_product.exe` passes, exit code 0.

### 0.8 Zero-error anomaly in IQ4_XS and NVFP4 — UNRESOLVED_CPU_COMPLETE

- **Observed:** Both formats reported exactly zero relative L2 error and cosine similarity of
  1.0 across all workloads while still failing the gate.
- **Leading hypothesis:** GPU kernels did not execute, leaving output buffers at zero
  initialization.
- **What was completed:** CPU-side analysis, gate fixes, fixture repair, diagnostic executable
  (`benchmarks/kernels/kernel_lab_diagnostic.cu`), and designed sentinel-value instrumentation.
- **What was NOT completed:** GPU execution of the diagnostic. Sentinel values were never
  written, so kernel execution was never confirmed or excluded.
- **Outcome:** `UNRESOLVED_CPU_COMPLETE`.
- **Would a repeat add evidence?** **Yes — but only on GPU.** The CPU side is exhausted. A
  genuinely new result requires running the existing diagnostic executable with sentinel-value
  initialization on an RTX 3090 and recording whether buffers change. This must be executed
  manually by the maintainer via `scripts/run-kernel-lab.ps1` after stopping the inference
  backend; the development agent must not run it.

### 0.9 Benchmark dispatch issues — DOCUMENTED, NOT FIXED

- **Findings:** Only the "warp" variant was tested although "unfused" was advertised; T=4, T=8
  and prefill workloads executed as single-token GEMV under misleading names; JSON output lacked
  workload metadata.
- **Outcome:** `NOT_TESTED` for corrected dispatch. Metadata enhancement landed in `9045fed`,
  but the variant and workload-name problems were documented rather than repaired.
- **Implication:** Historical performance numbers from the quantized benchmark may not reflect
  actual batched operations.

### 0.10 Windows build restoration — RESOLVED

- **Commit:** `bfad9d2` — "restore Windows compilation with explicit MSVC/SDK paths"
- **Outcome:** `RESOLVED`.
---

## Phase 1–3 — Inference and performance (superseded the kernel-lab path)

### Why these supersede Phase 0 for performance claims

Commit `d1e9af2` integrated the pinned Strata Qwen4 engine and SM86 MMVQ. From that point every
measured throughput figure comes from the upstream engine, not from Inferion kernels. The kernel
lab remains valuable as numerical-validation infrastructure but produces no production results.

### 1.1 First native prefill and decode on SM86

- **Commits:** `a5211a5`, `18235f3`, `ce98341`
- **Outcome:** `RESOLVED`. First successful prefill, first decode, first verified response.
- **Evidence:** `benchmarks/results/qwen4_sm86_first_prefill_2026-12-07.md`,
  `qwen4_sm86_first_decode_2026-12-07.json`

### 1.2 EOS termination validation — RESOLVED

- **Commits:** `430b96a`, `6178c54`
- **Outcome:** `RESOLVED`. Native EOS termination verified on SM86.
- **Evidence:** `benchmarks/results/qwen4_sm86_eos_validation_2026-12-07.json`

### 1.3 Coding workload baseline — RESOLVED

- **Commits:** `b8908fd`, `411b7d3`
- **Result:** 150.33 tok/s with coherent code generation at 1024 tokens.
- **Evidence:** `benchmarks/results/sm86_coding_baseline_1024_2026-12-07.json`, consolidated in
  `benchmarks/results/consolidated_runs.json`

### 1.4 Repetitive suffix speculation at 307 tok/s — NEGATIVE_RESULT for representativeness

- **Commit:** `a2c2522`
- **Result:** 307.0 tok/s measured, but on a repetitive prompt that inflates draft acceptance.
- **Outcome:** `NEGATIVE_RESULT` as a performance claim; preserved because the measurement is
  real and the reason it is not representative must stay visible.
- **Evidence:** `benchmarks/results/sm86_suffix_speculation_307tps_2026-12-07.json`; retained in
  `consolidated_runs.json` under configuration `repetitive-baseline-no-mtp`.

### 1.5 Benchmark loop state bug — RESOLVED

- **Commit:** `87a6e7c` — "move run state initialization outside benchmark loops"
- **Outcome:** `RESOLVED`. Run state was being reset inside the loop, corrupting measurements.

### 1.6 Native MTP integration — RESOLVED for function

- **Commits:** `9e12bcc`, `4ecafe7`
- **Outcome:** `RESOLVED`. MTP artifact preparation and validation implemented; the draft layer
  engages correctly at runtime.
- **Evidence:** `tests/unit/test_mtp_integration.py` (5 tests),
  `docs/research/MTP_INTEGRATION_REPORT.md`

### 1.7 MTP throughput results — RESOLVED, target not met

- **Commit:** `fa4e286`
- **Results:** Short coding 233.56 tok/s (MTP K1). Long coding best 248.48 tok/s (MTP K2 + suffix).
- **Outcome:** `RESOLVED` as measurement. The 300 tok/s target remains **unachieved**.

---

## What genuinely remains open

| Item | Status | Requires GPU? | Adds new evidence if repeated? |
|---|---|---|---|
| IQ4_XS/NVFP4 zero-error anomaly | `UNRESOLVED_CPU_COMPLETE` | **Yes** | Yes, but only via GPU diagnostic run |
| Corrected benchmark dispatch (warp/unfused, T=4/T=8) | `NOT_TESTED` | Yes | Yes — never executed correctly |
| Q6_K 10x slowdown investigation | `NOT_TESTED` | Yes | Yes — never investigated |
| PR #8149 runtime incorporation audit | `NOT_TESTED` | No (static analysis) | Yes — pure code reading |
| Nsight Systems profiling of Strata runtime | `NOT_TESTED` | **Yes** | Yes — no profile exists |

## What must NOT be repeated

- Investigating the correctness gate logic — resolved in `88115b5`, 13 tests pass
- Rebuilding or re-verifying GGML block sizes — resolved in `b714358`, reference parity passes
- Fixing FP16 rounding in parity comparisons — resolved in `c938cce`
- Repairing quantized fixture generation — resolved in `4b2e313`
- Re-measuring the 150 tok/s baseline or the 307 tok/s repetitive result — both recorded

## Reproduction notes

CPU-only verification available without GPU access:

```powershell
python -m pytest tests/ -q          # 87 passed, 6 skipped (skips need a real GGUF)
.\build-recovery\test_numerical_correctness.exe
.\build-recovery\test_ggml_reference.exe
.\build-recovery\test_fixture_generators.exe
```

GPU work requires the maintainer to stop the inference backend first and run
`scripts/run-kernel-lab.ps1`. The development agent must not start GPU workloads.