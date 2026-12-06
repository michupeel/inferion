# Third-Party Notices

This document records the licensing provenance of all third-party components
studied, referenced, or adapted in this project.

**Inferion is not a clean-room implementation.** It studies, adapts, integrates,
and extends existing open-source implementations. Every reused or adapted component
must be recorded here with full provenance details.

## Provenance Classification

Each component is classified as one of:
- **Directly reused** — Source code copied verbatim from upstream
- **Adapted/modified** — Upstream implementation modified for Inferion's needs
- **Independently implemented** — Written from scratch by Inferion authors
- **Architectural inspiration** — Design patterns studied but not code-copied
- **Scientific reference** — Academic or technical reference only
- **Third-party benchmark claim** — Performance data cited from upstream

## Upstream Projects Studied (Discovery Phase)

### qwengine

| Field | Value |
|-------|-------|
| Project | qwengine |
| Author | satellitedown |
| Repository | https://github.com/satellitedown/qwengine |
| License | Apache-2.0 |
| SPDX Identifier | Apache-2.0 |
| Pinned Commit | `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` |
| Branch | main |
| Classification | Architectural inspiration; no code copied at Discovery phase |

qwengine's own NOTICE file attributes derivation from:
- **fngine** (Apache-2.0) — https://github.com/satellitedown/fngine
- **ingine** (Apache-2.0) — https://github.com/satellitedown/ingine-batch
- **Cinference** (Apache-2.0) — https://github.com/satellitedown/cinference
- **NInfer** (Apache-2.0, by Neroued) — https://github.com/Neroued/ninfer

qwengine vendors the following MIT-licensed dependencies:
- cpp-httplib (MIT) — Copyright (c) 2017 yhirose
- llama-jinja (MIT) — Copyright (c) 2023-2026 The ggml authors
- nlohmann/json (MIT) — Copyright (c) 2013-2025 Niels Lohmann
- spdlog (MIT) — Copyright (c) 2016-present Gabi Melman and contributors
- utf8proc (MIT/Public Domain) — Original Public Software Group notices

### Strata

| Field | Value |
|-------|-------|
| Project | Strata |
| Author | Niko1221 and contributors |
| Repository | https://github.com/Niko1221/Strata |
| License | MIT |
| SPDX Identifier | MIT |
| Pinned Commit | `a653051aedbb93dd99473d8bbc6ad23461bb65f6` |
| Branch | pr8149 |
| PR Base | `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800` (main) |
| Classification | Architectural inspiration and reference implementations; no code copied at Discovery phase |

PR #8149 commits analyzed:
- `a653051ae` — perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5
- `4872b41b2` — dflash2/cuda: support >8-row wide verify commits
- `4e993789b` — dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86
- `e1fa87592` — kernels/cuda: add sm_86 80+ SM interleaved MMVQ tables
- `19c0a9e00` — kernels/cuda: specialize prompt_attn_i8v3 for G <= 8
- `9119a1588` — dflash2/cuda: generalize head/hidden geometry for Qwen4-35B-A3B
- `2c7f9f557` — prefill/cuda: raise kMaxBatch to 256
- `b36142e94` — prefill/cuda: enable fused IQ4_XS down projection on sm_80+
- `a19e29c38` — kernels/cuda: fuse QSA attention output gate + FP16 epilogue

### Additional Upstream References

| Project | Author | License | Notes |
|---------|--------|---------|-------|
| ggml | The ggml authors | MIT | Referenced via Strata's GGUF reader |
| DFlash2 kernels | Jesús Gulfo (tjm8874) | MIT | Referenced via Strata notices |
| Qwen4 tokenizer files | Qwen team, Alibaba Cloud | Apache-2.0 | Reference data only |

## Model Weights

Model weights are **not included** in this repository and are governed by
their own licenses:

- **Qwen4-35B-A3B** base model: Qwen Community License
- **NVFP4 quantizations**: Various (see upstream repositories)
- **GGUF quantizations**: Various (see upstream repositories)

## Adapted Components

*No source code has been copied, adapted, or reused from upstream projects at the Discovery phase. This section will be updated as implementation proceeds.*

Each adapted component will include:
- Upstream project and author
- Original license and SPDX identifier
- Pinned commit SHA
- Source path in upstream repository
- Local destination path
- Summary of modifications
- Required redistribution notices
- Verification status

**Never assume that the repository's root license automatically covers every embedded third-party component.** Components with unresolved licensing obligations must be quarantined.

Machine-readable provenance is maintained in [docs/provenance.json](docs/provenance.json).