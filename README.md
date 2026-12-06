# Inferion

**Status: Experimental / Research Phase**

High-performance LLM inference. Built for consumer GPUs.

## Overview

Inferion is an independent research and engineering effort to port and optimize the Qwen4-35B-A3B inference pipeline for NVIDIA Ampere GPUs (RTX 3090, SM86) and mixed Ampere–Blackwell multi-GPU setups. The project studies, adapts, integrates, and extends existing open-source implementations — it is not a clean-room implementation. Inferion is not officially affiliated with NVIDIA, Qwen, qwengine, or Strata.

### Key Research Areas

- **SM86 Kernel Porting**: Adapting Blackwell-specific CUDA kernels (NVFP4, FP8 MMA, PDL) to Ampere-compatible software fallbacks
- **Heterogeneous Multi-GPU**: Layer-split inference across GPUs of different architectures without P2P
- **Speculative Decoding**: DFlash2 block-diffusion drafter and MTP draft layer optimization for Ampere
- **Memory Management**: Expert cache tuning, PLE table mmap strategies, and KV cache quantization under constrained VRAM

## Current State

Inferion builds a pinned Strata q4lite baseline for Qwen4-35B-A3B on SM86
and a separate Strata native MMVQ backend. The original kernel lab remains the
research reference. See [the upstream-first integration decision](docs/architecture/UPSTREAM_FIRST_INFERENCE.md)
for build options, CPU tests and manual GPU validation. RTX 3090 end-to-end
inference and throughput remain validation milestones.

The discovery artifacts document the earlier architectural analysis:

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

## Acknowledgements & Upstream Projects

Inferion is an independently maintained project that studies, adapts, integrates, and extends existing open-source implementations. It is **not** a clean-room implementation. We gratefully acknowledge the following upstream projects and contributors whose work made this research possible:

### qwengine (Apache-2.0)
- **Author:** satellitedown
- **Repository:** https://github.com/satellitedown/qwengine
- **Pinned commit:** `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` (main)
- qwengine is itself derived from fngine, ingine, Cinference (derived from NInfer). See qwengine/NOTICE for full attribution.
- Inferion draws architectural inspiration from qwengine's inference pipeline, kernel architecture, DFlash2 speculative decoding, GDN recurrent layers, QSA sparse attention, and MoE routing.

### Strata (MIT)
- **Author:** Niko1221 and contributors
- **Repository:** https://github.com/Niko1221/Strata
- **Pinned commit:** `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (pr8149 branch)
- PR #8149 contains SM86-specific optimizations analyzed in this project, including MMVQ interleaved tables measured on RTX 3090, fused CUDA kernels, and w4a8 NVFP4 paths.

### Strata PR #8149 Contributors
The following commits from Strata PR #8149 are analyzed as reference implementations:
- `a653051ae` — perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5
- `4872b41b2` — dflash2/cuda: support >8-row wide verify commits
- `4e993789b` — dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86
- `e1fa87592` — kernels/cuda: add sm_86 80+ SM interleaved MMVQ tables
- `19c0a9e00` — kernels/cuda: specialize prompt_attn_i8v3 for G <= 8
- `9119a1588` — dflash2/cuda: generalize head/hidden geometry for Qwen4-35B-A3B
- `2c7f9f557` — prefill/cuda: raise kMaxBatch to 256
- `b36142e94` — prefill/cuda: enable fused IQ4_XS down projection on sm_80+
- `a19e29c38` — kernels/cuda: fuse QSA attention output gate + FP16 epilogue

### Other Upstream References
- **ggml** (MIT) — Copyright (c) 2023-2026 The ggml authors; referenced via Strata's GGUF reader
- **DFlash2 kernels by tjm8874** (MIT) — Copyright (c) 2026 Jesús Gulfo; referenced via Strata notices
- **Qwen team, Alibaba Cloud** — Qwen4 tokenizer reference files (Apache-2.0)

Full per-component provenance is recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/provenance.json](docs/provenance.json).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Repository

- **Project:** Inferion
- **Repository:** https://github.com/michupeel/inferion
- **Maintainer:** michupeel
- **CLI:** `inferion`
- **C++ namespace:** `inferion`
- **CMake project:** `Inferion`
- **Environment variable prefix:** `INFERION_`

## Disclaimer

This is a research project. No performance claims, hardware support, or numerical correctness guarantees are made until validated by reproducible benchmarks on the target hardware. Research targets described in documentation are not achieved results.