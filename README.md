# qwengine-ampere

**Status: Experimental / Research Phase**

High-performance CUDA inference engine for Qwen4-35B-A3B, targeting NVIDIA Ampere (SM86) and heterogeneous Ampere–Blackwell GPU configurations.

## Overview

qwengine-ampere is an independent research and engineering effort to port and optimize the Qwen4-35B-A3B inference pipeline for NVIDIA Ampere GPUs (RTX 3090, SM86) and mixed Ampere–Blackwell multi-GPU setups. The project draws inspiration from existing inference engines but is not officially affiliated with NVIDIA, Qwen, qwengine, or Strata.

### Key Research Areas

- **SM86 Kernel Porting**: Adapting Blackwell-specific CUDA kernels (NVFP4, FP8 MMA, PDL) to Ampere-compatible software fallbacks
- **Heterogeneous Multi-GPU**: Layer-split inference across GPUs of different architectures without P2P
- **Speculative Decoding**: DFlash2 block-diffusion drafter and MTP draft layer optimization for Ampere
- **Memory Management**: Expert cache tuning, PLE table mmap strategies, and KV cache quantization under constrained VRAM

## Current State

This project is in the **Discovery phase**. No end-to-end inference implementation exists yet. The following artifacts document the architectural analysis:

- [DISCOVERY.md](docs/research/DISCOVERY.md) — Full codebase audit and Blackwell dependency mapping
- [KERNEL_COMPATIBILITY_MATRIX.md](docs/research/KERNEL_COMPATIBILITY_MATRIX.md) — SM86 compatibility for 38 kernel components
- [STRATA_PR8149_ANALYSIS.md](docs/research/STRATA_PR8149_ANALYSIS.md) — Analysis of Strata PR #8149 SM86 solutions
- [AMPERE_PORT_ARCHITECTURE.md](docs/architecture/AMPERE_PORT_ARCHITECTURE.md) — Five candidate port architectures
- [VRAM_BUDGET.md](docs/research/VRAM_BUDGET.md) — Memory budget analysis per architecture option
- [LICENSE_COMPATIBILITY.md](docs/research/LICENSE_COMPATIBILITY.md) — Apache-2.0 / MIT compatibility verification
- [BENCHMARK_PROTOCOL.md](docs/research/BENCHMARK_PROTOCOL.md) — Reproducible benchmark methodology
- [IMPLEMENTATION_ROADMAP.md](docs/roadmap/IMPLEMENTATION_ROADMAP.md) — Phased implementation plan

## Target Hardware

| GPU | Architecture | VRAM | Bandwidth | Status |
|-----|-------------|------|-----------|--------|
| RTX 3090 | Ampere SM86 | 24 GB GDDR6X | 936 GB/s | Primary target |
| RTX 5060 Ti | Blackwell SM120 | 16 GB GDDR7 | ~448 GB/s | Secondary / multi-GPU |

## Model

Qwen4-35B-A3B (`qwen4_moe` architecture):
- 40 decoder layers (30 GDN + 10 QSA)
- 256 NVFP4 routed experts per layer, top-8 softmax routing
- Hidden size 2048, 4 gated-residual streams, vocab 248,320

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Disclaimer

This is a research project. No performance claims, hardware support, or numerical correctness guarantees are made until validated by reproducible benchmarks on the target hardware. Research targets described in documentation are not achieved results.