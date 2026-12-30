# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Shared production log parser (`scripts/parse_engine_log.py`) for Strata engine output
- CPU-only unit tests for log parser (17 tests, all passing)
- Benchmark methodology documentation (`benchmarks/README.md`)
- Canonical roadmap (`ROADMAP.md`) with phase-by-phase status
- Upstream component inventory tracking in `docs/provenance.json`
- Phase 5 research documents: upstream subsystem comparison, PR #8149 active-path matrix
  (with switch attribution correction), qwengine integration candidate inventory,
  wait-for-rings latency analysis, ranked optimization backlog, heterogeneous GPU
  architecture comparison, maintainer execution guide
- Profiling infrastructure (`scripts/profiling/`): tool detection, baseline runtime profile,
  Nsight Systems capture, targeted Nsight Compute profiling, result extraction/aggregation,
  ablation experiment runner; SM86 ablation matrix (`benchmarks/ablation/sm86_ablation_matrix.json`)
- Phase 5F adversarial and model-relevant fixture validation
  (`tests/quantization/test_phase5f_fixtures.cpp`, registered in CTest)
- Functional coding benchmark suite with isolated subprocess evaluation
  (`benchmarks/coding/`, `scripts/coding-benchmark/evaluate_generated.py`)
- Verified 2026-12-09 expert-residency benchmark record
  (`benchmarks/results/qwen4_sm86_expert_residency_1024tok_2026-12-09.json`): four single-run
  probes at 513-token prompt / 1024 generated tokens on RTX 3090 SM86. Best short run 244.07
  tok/s at 9666/10240 expert slots. All metrics re-verified against the raw local logs.
- Repaired manual residency harness (`scripts/experiments/sprint02b-manual-tests.ps1`):
  explicit experiment selection, dry-run mode, mandatory `--ple-gguf`, preflight path and
  RAM/commit/GPU safety checks, timestamped logs, environment restoration, no automatic
  GPU execution and no process termination.
- Verified 2026-12-29 native MTP checkpoint record
  (`benchmarks/results/qwen4_sm86_native_mtp_v35_2026-12-29.json`): short A/B probe
  (old vs. updated MTP, historical cache) plus a spec 2–6 long-coding sweep with
  three spec-6 confirmations. Best measured long-coding throughput 296.50 tok/s,
  three-run mean 292.40 tok/s (range 290.30–296.50). Every run preserved individually.
- CPU-only regression tests for the manual residency harness
  (`tests/harness/test_sprint02b_harness.ps1`, 44 checks): native stderr handling,
  Spec propagation 2–6, default Spec 3, metadata recording, dry-run safety, preflight
  preservation. Runs against a stub engine; no GPU workload.
- Provenance for the updated Qwen4 model revision
  (`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`, Unsloth Dynamic v3.5) and the updated
  native IQ4_NL MTP artifact in `docs/provenance.json`; harness metadata now records
  prepared artifact id and pin, shard header hashes, MTP source and format, PLE source,
  prompt id hash/count, and the actual expert-slot count accepted by the engine.

### Changed
- Manual residency harness: `-Spec` parameterizes the speculative verification
  window (2–6, default 3) instead of a hardcoded 3; `-SkipGpuCheck` now explicitly
  skips only the GPU idleness query (host memory and path preflights still run).
- Updated `.gitignore` to exclude machine-specific inference results and build artifacts
- Repository status updated from "Discovery phase" to active research with verified benchmarks
- Corrected overstated research conclusions in `docs/research/`: cache occupancy is not a
  hit rate, missing slots are not per-round CPU expert executions, the measured 1.731 ms/round
  MTP figure is not a lower bound, aggregate kernel/host times are not automatically removable
  critical-path latency, and production catch-up trimming is not strictly identical to the
  Q4Lite Tail Refresh experiment. Tail Refresh remains rejected.
- Recorded that `STRATA_WDDM_VRAM_FLOOR=1024` does not reduce the actual VRAM reserve
  (verified 2026-12-09); only `--vram-reserve-mib N` overrides the engine's default policy.
- `scripts/parse_engine_log.py`: fixed an inverted condition in the `NO_TERMINATION_LINE`
  check that contradicted its own documented intent and failed its unit test.

### Fixed
- Manual residency harness: native engine stderr no longer aborts the run under
  PowerShell 5.1 (error-action scoping around the native invocation); the engine
  exit code is now always propagated and recorded.

### Verified Benchmark Results (Phase 3)
- **Best long coding throughput (2026-12-29):** 296.50 tok/s (MTP spec 6, no suffix,
  updated native IQ4_NL MTP, 8192 tokens); three-run mean 292.40 tok/s
  (range 290.30–296.50). Improvement over the historical record: ~19.33%, not
  attributable to the MTP update alone.
- **Historical record:** 248.48 tok/s (MTP K2 + suffix, 8192 tokens)
- **Mean K2 without suffix:** 247.56 tok/s
- **Improvement over baseline:** ~35.94% (from 182.78 tok/s no-MTP baseline)
- **Status:** COHERENT_LONG_CODE_GENERATION_PASS (coherence inspected CPU-only;
  functional correctness still not established)

### Notes
- This project is in the **Research / Experimental phase**
- All performance results reflect the integrated upstream Strata engine, not original Inferion CUDA kernels
- The 300 tok/s target remains unachieved on representative workloads (current
  best 296.50 tok/s, three-run mean 292.40 tok/s)
- Functional correctness of generated code has NOT been established
- Full expert residency and zero-doorbell graph performance remain **NOT TESTED**
- Spec 7–8 are permitted by the production CLI cap (8) by static analysis but
  remain **NOT TESTED** at runtime
- The 8192-token long-coding baseline is a separate workload from the 1024-token
  residency probes and is not superseded by them
- See [ROADMAP.md](ROADMAP.md) for detailed phase status and next steps

## [0.0.0] - 2026-12-07 (milestone/first-inference-sm86)

### Added
- First native Qwen4-35B-A3B inference on RTX 3090 (SM86)
- Integrated Strata GGUF backend (engine version 0.1.75.0)
- Model preparation pipeline and inference runner scripts
- Baseline decode throughput: 150.33 tok/s
- Native MTP integration with draft depth sweep
- Long coding benchmark suite (8192 tokens, 16384 context)
- CPU-only numerical correctness framework
- Quantized GEMV kernel implementations (FP16, Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4)

### Verified
- Coherent code generation on SM86
- EOS handling and termination detection
- MTP runtime activity confirmation
- Draft acceptance rates up to 92.6% (MTP K1, spec=2)