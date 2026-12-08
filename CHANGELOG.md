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

### Changed
- Updated `.gitignore` to exclude machine-specific inference results and build artifacts
- Repository status updated from "Discovery phase" to active research with verified benchmarks

### Verified Benchmark Results (Phase 3)
- **Best long coding throughput:** 248.48 tok/s (MTP K2 + suffix, 8192 tokens)
- **Mean K2 without suffix:** 247.56 tok/s
- **Improvement over baseline:** ~35.94% (from 182.78 tok/s no-MTP baseline)
- **Status:** COHERENT_LONG_CODE_GENERATION_PASS

### Notes
- This project is in the **Research / Experimental phase**
- All performance results reflect the integrated upstream Strata engine, not original Inferion CUDA kernels
- The 300 tok/s target remains unachieved on representative workloads
- Functional correctness of generated code has NOT been established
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