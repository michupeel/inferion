# Inferion

**Experimental CUDA inference research for Qwen4-35B-A3B on consumer GPUs.**

Inferion is a research and engineering project targeting high-throughput LLM
inference of the Qwen4-35B-A3B Mixture-of-Experts model on NVIDIA Ampere
hardware (RTX 3090, SM86). The project integrates, studies, and extends
existing open-source inference engines — it is not a clean-room implementation.

> **Status: Research / Experimental Phase**
>
> This project does not claim production readiness, functional correctness of
> generated output, or guaranteed numerical parity. All benchmark results
> reflect the integrated upstream Strata engine, not original Inferion CUDA
> kernels. The 300 tok/s target remains unachieved on representative workloads.

---

## Current Performance

**296.50 tok/s** peak decode throughput on a single RTX 3090 (SM86),
measured 2026-12-29 with the updated native MTP artifact. Three-run
mean: **292.40 tok/s** (range 290.30–296.50). That is **98.83% of the
300 tok/s target** — the target remains unachieved.

| Parameter | Value |
|-----------|-------|
| GPU | Single NVIDIA GeForce RTX 3090, 24 GiB, SM86 (Ampere), driver 621.24 |
| Model | Qwen4-35B-A3B, Unsloth UD-Q4_K_S GGUF |
| Model revision | `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda` (Unsloth Dynamic v3.5) |
| MTP | Updated native IQ4_NL MTP artifact |
| Workload | Coding prompt: 513 prompt tokens, 8192 generated tokens |
| Context capacity | 16384 tokens |
| Speculative verification width | 6 (`--spec 6`) |
| Sampling | Greedy; suffix drafting disabled; automatic expert cache |
| Engine | Pinned upstream Strata `a653051aedbb93dd99473d8bbc6ad23461bb65f6` |

### Progression (8192-token long-coding workload)

Historical milestones on the same workload. Configurations differ (MTP
version, suffix drafting, window width), so these are milestones, not a
controlled A/B comparison. One block ≈ 10 tok/s.

| Milestone | Decode tok/s | Progression |
|---|---:|---|
| Baseline, no MTP (Dec 8) | 182.78 | ██████████████████ |
| MTP K2 + suffix — historical record (Dec 8) | 248.48 | █████████████████████████ |
| Spec 6 three-run mean, updated MTP (Dec 29) | 292.40 | █████████████████████████████ |
| Spec 6 peak, updated MTP (Dec 29) | 296.50 | ██████████████████████████████ |

### Verification-width sweep (2026-12-29, comparable)

Same workload, same updated MTP artifact, same automatic expert cache —
only the speculative verification width varies. Single runs except
spec 6 (three runs):

| Spec | Decode tok/s | Acceptance | Tokens / round |
|---:|---:|---:|---:|
| 2 | 227.06 | 0.963 | 1.96 |
| 3 | 264.37 | 0.929 | 2.86 |
| 4 | 285.67 | 0.880 | 3.64 |
| 5 | 280.34 | 0.813 | 4.25 |
| 6 | 296.50 | 0.787 | 4.93 |

Evidence: [qwen4_sm86_native_mtp_v35_2026-12-29.json](https://github.com/michupeel/inferion/blob/perf/production-mtp-tail-refresh/benchmarks/results/qwen4_sm86_native_mtp_v35_2026-12-29.json)
on the active research branch
([perf/production-mtp-tail-refresh](https://github.com/michupeel/inferion/tree/perf/production-mtp-tail-refresh)),
checkpoint commit `20590c9`.

### Research status

- **SM86 native MMVQ validation:** passed (width-fix-v2 GPU parity cases, IQ4_XS and Q6_K).
- **Updated native MTP:** GPU-benchmarked (2026-12-29 sweep above).
- **Spec 7–8:** runtime validation pending (CLI cap analysis permits 8; untested).
- **Full expert residency / zero-doorbell:** not tested.
- **Functional coding correctness:** not established.
- **Greedy numerical parity:** not established.

### Roadmap sequence

The roadmap order is unchanged: **Phase A** — RTX 3090 / Ampere
optimization; **Phase B** — RTX 5060 Ti / Blackwell optimization;
**Phase C** — heterogeneous Ampere + Blackwell execution. See
[ROADMAP.md](ROADMAP.md).

### Relationship to upstream Strata

Every throughput number on this page was measured with the pinned
upstream [Strata](https://github.com/Niko1221/Strata) engine (MIT,
Niko1221 and contributors). Inferion contributes build integration,
MTP artifact preparation, benchmark tooling, and analysis — no
Inferion CUDA kernel is reflected in these numbers, and the
December 29 improvement over the historical record is **not**
attributable to the MTP update alone (window width, MTP artifact,
and workstation display configuration all changed together).

---

## Table of Contents

1. [Current Performance](#current-performance)
2. [Motivation and Vision](#motivation-and-vision)
3. [Current Development Status](#current-development-status)
4. [Verified Capabilities](#verified-capabilities)
5. [Hardware Requirements](#hardware-requirements)
6. [Supported Model and Quantization](#supported-model-and-quantization)
7. [Architecture Overview](#architecture-overview)
8. [Reproducible Benchmark Results](#reproducible-benchmark-results)
9. [Build Prerequisites](#build-prerequisites)
10. [Installation and Model Preparation](#installation-and-model-preparation)
11. [Quick-Start Inference](#quick-start-inference)
12. [MTP Configuration](#mtp-configuration)
13. [Documentation Index](#documentation-index)
14. [Roadmap](#roadmap)
15. [Contributing](#contributing)
16. [Upstream Acknowledgments](#upstream-acknowledgments)
17. [Licensing and Provenance](#licensing-and-provenance)

---

## Motivation and Vision

Consumer GPUs offer substantial memory bandwidth at accessible price points,
but lack the specialized hardware instructions (NVFP4, FP8 MMA, PDL) available
on datacenter accelerators. Inferion explores whether a carefully engineered
software stack can extract maximum inference throughput from consumer Ampere
hardware for modern Mixture-of-Experts models.

**Long-term vision:**

- Demonstrate that RTX 3090-class GPUs can serve large MoE models at practical
  token generation rates through software optimization alone
- Contribute validated SM86-compatible kernel implementations back to the
  open-source ecosystem
- Establish reproducible benchmark methodology for consumer GPU inference
- Enable heterogeneous multi-GPU setups (Ampere + Blackwell) for expanded
  expert capacity without P2P requirements

Inferion is not affiliated with NVIDIA, Alibaba Cloud / Qwen team, qwengine,
or Strata. It is an independent research effort.

---

## Current Development Status

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | CUDA Kernel Research (SM86 kernel lab) | Completed — research artifacts only |
| 1 | Native Model Inference (first token on RTX 3090) | **Completed** |
| 2 | Performance Baseline | **Completed** |
| 3 | Native MTP Integration and Sweep | **Completed** |
| 4 | Repository Consolidation | **In Progress** |
| 5 | Upstream Research & CUDA Profiling | Planned |
| 6 | Inferion Native Performance Optimizations | Planned |

### What the current results represent

All verified throughput numbers in this document were measured using the
**integrated upstream Strata GGUF engine** (version 0.1.75.0, pinned at
commit `a653051ae`). These are **not** the result of original Inferion CUDA
kernels. The Inferion kernel lab (Phase 0) produced research artifacts that
are not integrated into the production inference path.

Inferion's contribution to date is:
- Build integration and packaging of Strata q4lite for SM86
- MTP artifact preparation and configuration sweep infrastructure
- Benchmark methodology, log parsing, and reproducibility tooling
- Architectural analysis and kernel compatibility mapping

---

## Verified Capabilities

All results below are **VERIFIED** by direct measurement on the documented
hardware. Evidence classification follows project governance rules.

| Capability | Status | Evidence |
|------------|--------|----------|
| Model loading (Qwen4-35B-A3B GGUF) | VERIFIED | Successful inference runs |
| Token generation with EOS handling | VERIFIED | Coherent output observed |
| Baseline decode throughput | VERIFIED | 150.33 tok/s measured |
| MTP speculative decoding (spec 2–6) | VERIFIED | Draft acceptance confirmed (2026-12-29 sweep) |
| Long coding benchmark (8192 tokens) | VERIFIED | 296.50 tok/s peak measured (2026-12-29, spec 6) |
| Prefill throughput | VERIFIED | 658.49 tok/s measured |
| Functional correctness of output | **NOT ESTABLISHED** | No controlled quality study |
| Numerical parity (greedy bit-exact) | NOT TESTED | Planned for Phase 5 |
| Production readiness | NO | Research project |

---

## Hardware Requirements

### Primary Target (all verified benchmarks)

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA RTX 3090, 24 GiB GDDR6X |
| Architecture | SM86 (Ampere) |
| Memory Bandwidth | 936 GB/s |
| System RAM | ≥ 32 GiB (64 GiB recommended for expert tiering) |
| Storage | ~20 GiB free for model artifacts |

### Secondary Target (not yet benchmarked end-to-end)

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA RTX 5060 Ti, 16 GiB GDDR7 |
| Architecture | SM120 (Blackwell) |
| Role | Heterogeneous multi-GPU research (Phase 8) |

### Software Environment (verified configuration)

| Component | Version |
|-----------|---------|
| OS | Windows 11 |
| CUDA Toolkit | 13.0 |
| Compiler | MSVC 19.50 (Visual Studio BuildTools) |
| CMake | ≥ 3.18 |
| Ninja | Latest |

---

## Supported Model and Quantization

### Model: Qwen4-35B-A3B

Architecture type: `qwen4_moe`

| Parameter | Value |
|-----------|-------|
| Decoder layers | 40 (30 GDN + 10 QSA) |
| Routed experts per layer | 256 NVFP4, top-8 softmax routing |
| Hidden size | 2048 |
| Gated-residual streams | 4 |
| Vocabulary size | 248,320 |

### Quantization Status

| Format | Status | Notes |
|--------|--------|-------|
| Unsloth UD-Q4_K_S (GGUF) | **Verified** | Used in all benchmarks |
| Native MMVQ (IQ4_XS, Q6_K) | Build verified | Parity testing pending GPU access |
| NVFP4 GPTQ | Research only | Software decode on SM86 |
| FP16 / BF16 | Not tested | Memory constraints |

Model weights are **not included** in this repository and must be obtained
separately under their respective licenses.

---

## Architecture Overview

```mermaid
graph TD
    subgraph User Interface
        CLI[Inferion CLI Scripts]
        LOG[Log Parser<br/>parse_engine_log.py]
    end

    subgraph Inferion Integration Layer
        BUILD[CMake Build System<br/>StrataQ4Lite.cmake]
        PREP[Model Preparation<br/>prepare-model.ps1]
        BENCH[Benchmark Infrastructure<br/>run-inference.ps1]
    end

    subgraph Upstream Strata Engine [v0.1.75.0]
        Q4LITE[q4lite Core<br/>Model Loading + GGUF Reader]
        GEMV[Quantized GEMV/MMVQ<br/>IQ4_XS, Q6_K, Q8_0]
        GDN[GDN Recurrent Layers<br/>30 layers]
        QSA[QSA Sparse Attention<br/>10 layers]
        MOE[MoE Expert Routing<br/>256 experts top-8]
        MTP[MTP Speculative Decoding<br/>Draft + Verify]
        KV[KV Cache + State<br/>Elastic Memory]
    end

    subgraph Hardware
        GPU[NVIDIA RTX 3090<br/>SM86, 24 GiB]
    end

    subgraph Research Artifacts [Not Integrated]
        KLAB[Inferion Kernel Lab<br/>FP16 Q8_0 Q4_K Q6_K NVFP4 GEMV]
    end

    CLI --> BUILD
    PREP --> Q4LITE
    BENCH --> CLI
    LOG --> BENCH

    BUILD --> Q4LITE
    Q4LITE --> GEMV
    Q4LITE --> GDN
    Q4LITE --> QSA
    Q4LITE --> MOE
    Q4LITE --> MTP
    Q4LITE --> KV

    GEMV --> GPU
    GDN --> GPU
    QSA --> GPU
    MOE --> GPU
    MTP --> GPU
    KV --> GPU

    KLAB -.->|Not in inference path| GPU
```

**Legend:**
- Blue-highlighted subgraphs: Inferion-owned integration and tooling
- Unstyled boxes: Upstream Strata engine components (MIT license)
- Dashed box: Research artifacts not integrated into the inference path

---

## Reproducible Benchmark Results

All measurements performed on RTX 3090 with the integrated upstream Strata
engine. See [benchmarks/README.md](benchmarks/README.md) for full methodology.

### Short Coding Benchmark (1024 tokens generated, 84-token prompt)

| Configuration | Decode tok/s | Source |
|---------------|-------------:|--------|
| No MTP, suffix enabled (baseline) | 150.33 | Upstream Strata engine |
| MTP K1, spec=2 | 233.56 | Upstream Strata engine |
| MTP K2, spec=3 | 247.30 | Upstream Strata engine |

### Long Coding Benchmark (8192 tokens generated, 16384 context)

| Configuration | Decode tok/s | Drafts Accepted/Proposed | Source |
|---------------|-------------:|-------------------------:|--------|
| No MTP, suffix enabled (baseline) | 182.78 | 2511 / 5108 | Upstream Strata engine |
| **MTP K2 + suffix** (historical record) | **248.48** | 5127 / 6201 | Upstream Strata engine |
| MTP K2, no suffix (mean) | 247.56 | — | Upstream Strata engine |
| MTP spec 6, no suffix (2026-12-29, v3.5 MTP) | **296.50** | 6534 / 8305 | Upstream Strata engine |
| MTP spec 6, no suffix (three-run mean, 2026-12-29) | 292.40 | — | Upstream Strata engine |

### Key Observations

- Best measured throughput: **296.50 tok/s** (MTP spec 6, no suffix,
  updated native IQ4_NL MTP, 2026-12-29); three-run mean **292.40 tok/s**
  (range 290.30–296.50)
- Improvement over the historical 248.48 tok/s record: **+19.33%**, but not
  attributable to the MTP update alone — the wider verification window, the
  updated MTP artifact, and the workstation display move all changed
  together
- Prefill throughput: 658.49 tok/s (84 tokens in 127.6 ms)
- Wider windows (spec 4–6) are currently the strongest measured draft
  configuration; spec 3 remains the harness default

### Important Distinctions

| Category | Description |
|----------|-------------|
| Upstream Strata performance | All tok/s numbers above — achieved by the pinned Strata engine |
| Inferion integration work | Build system, MTP setup, benchmark tooling, log parsing |
| Inferion experimental kernels | Kernel lab artifacts — **not** reflected in any throughput number |

### Target Not Yet Achieved

The project's stated target of **300 fresh tokens/s** on representative
coding workloads remains unachieved. The gap from the current best of
296.50 tok/s is ~1.2%, but that measurement combines several confounded
changes (see Key Observations); closing the gap through controlled,
profiling-guided optimization remains Phase 6 work.

---

## Build Prerequisites

### Required

| Dependency | Minimum Version | Notes |
|------------|-----------------|-------|
| NVIDIA GPU | SM86 (RTX 3090) | Required for inference |
| CUDA Toolkit | 12.0+ (verified: 13.0) | Must include nvcc |
| C++ Compiler | MSVC 19.30+ or GCC 11+ | C++20 support required |
| CMake | 3.18 | Build system |
| Ninja | Any recent | Generator for CMake |
| Python | 3.10+ | Tooling and log parsing |

### Optional

| Dependency | Purpose |
|------------|---------|
| NVIDIA Nsight Systems | Profiling (Phase 5) |
| NVIDIA Nsight Compute | Kernel analysis (Phase 5) |

### Verified Build Configuration

The verified build uses CUDA 13.0 with MSVC 19.50. This pairing requires an
explicit NVCC version-guard override:

```
-DCMAKE_CUDA_FLAGS=--allow-unsupported-compiler
```

---

## Installation and Model Preparation

### 1. Clone the Repository

```bash
git clone https://github.com/michupeel/inferion.git
cd inferion
```

### 2. Obtain Upstream Dependencies

The project requires pinned upstream references (not vendored by default):

- **Strata** at commit `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (pr8149 branch)
- **qwengine** at commit `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` (main branch)

Place these checkouts in the repository root as `Strata/` and `qwengine/`.
See [docs/research/UPSTREAM_SOURCES.md](docs/research/UPSTREAM_SOURCES.md) for
full acquisition instructions.

### 3. Build the Engine

```powershell
# Windows (verified configuration)
.\scripts\build.bat -DINFERION_ENABLE_STRATA_Q4LITE=ON -DINFERION_STRATA_MMVQ=ON

# Run CPU-only tests
ctest --test-dir build-recovery --output-on-failure
```

Set `INFERION_MSVC_PATH` if your MSVC installation is not at the default
location. Set `INFERION_BUILD_DIR` to override the output directory.

### 4. Prepare Model Artifacts

Model weights are **not included**. Obtain Qwen4-35B-A3B GGUF files separately
(e.g., from Unsloth or other quantization providers).

```powershell
# Inspect and validate model files (CPU-only, no conversion)
.\scripts\prepare-model.ps1 -ModelDir "path\to\Qwen4-35B-A3B-GGUF"

# Full conversion (requires stopping any active inference backend first)
.\scripts\prepare-model.ps1 -ModelDir "path\to\Qwen4-35B-A3B-GGUF" -Convert
```

The preparation script validates headers, checks disk/RAM headroom, and
reports the exact commands for full conversion. It never executes GPU workloads.

### 5. Prepare MTP Artifact (Optional)

For speculative decoding with Multi-Token Prediction:

```powershell
.\scripts\prepare-mtp-artifact.ps1
```

---

## Quick-Start Inference

### Basic Inference

```powershell
.\scripts\run-inference.ps1 `
    -ModelPath "path\to\prepared-model" `
    -Prompt "Write a Python function to sort a list." `
    -MaxTokens 256 `
    -ContextSize 4096
```

The script performs CPU-only preflight checks (memory, artifact validation)
before requesting explicit confirmation for GPU execution.

### Benchmark Mode

For fixed-length generation without early EOS termination:

```powershell
.\scripts\run-inference.ps1 `
    -ModelPath "path\to\prepared-model" `
    -Prompt "Write a comprehensive async HTTP client." `
    -MaxTokens 8192 `
    -ContextSize 16384 `
    -BenchmarkMode
```

### Parse Results

```powershell
python scripts/parse_engine_log.py inference-output.log
```

---

## MTP Configuration

Multi-Token Prediction (MTP) enables speculative decoding by generating draft
tokens with a lightweight sidecar model, then verifying them against the main
model in parallel.

### Verified Configurations

| Parameter | Best Measured Value | Notes |
|-----------|---------------------|-------|
| Draft depth (K) | 2 | Strongest configuration tested |
| Speculation width | 3 | Used with K2 in benchmarks |
| Suffix drafter | Enabled | Additional throughput gain |
| Draft acceptance rate | Up to 92.6% | MTP K1, spec=2 |

### Configuration Notes

- K2 provides the best measured improvement (+35.94% over baseline)
- The suffix drafter provides additional gains on repetitive code patterns
- Higher K values (K3–K5) were tested but did not improve throughput
- MTP artifact uses IQ4_NL expert quantization for the draft model

### Enabling MTP

MTP is enabled through the Strata engine's speculation parameters. See
[docs/research/MTP_INTEGRATION_REPORT.md](docs/research/MTP_INTEGRATION_REPORT.md)
for detailed configuration and integration notes.

---

## Documentation Index

| Document | Description |
|----------|-------------|
| [ROADMAP.md](ROADMAP.md) | Phase-by-phase project roadmap |
| [CHANGELOG.md](CHANGELOG.md) | Version history and changes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guidelines |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Licensing provenance for all components |
| [benchmarks/README.md](benchmarks/README.md) | Benchmark methodology and results format |
| [docs/architecture/UPSTREAM_FIRST_INFERENCE.md](docs/architecture/UPSTREAM_FIRST_INFERENCE.md) | Integration architecture decision |
| [docs/research/DISCOVERY.md](docs/research/DISCOVERY.md) | Full codebase audit and Blackwell dependency mapping |
| [docs/research/KERNEL_COMPATIBILITY_MATRIX.md](docs/research/KERNEL_COMPATIBILITY_MATRIX.md) | SM86 compatibility for 38 kernel components |
| [docs/research/BENCHMARK_PROTOCOL.md](docs/research/BENCHMARK_PROTOCOL.md) | Reproducible benchmark methodology |
| [docs/research/VRAM_BUDGET.md](docs/research/VRAM_BUDGET.md) | Memory budget analysis |
| [docs/research/UPSTREAM_SOURCES.md](docs/research/UPSTREAM_SOURCES.md) | Upstream repository references and pins |
| [docs/research/MTP_INTEGRATION_REPORT.md](docs/research/MTP_INTEGRATION_REPORT.md) | MTP integration details |
| [docs/research/UPSTREAM_COMPONENT_INVENTORY.md](docs/research/UPSTREAM_COMPONENT_INVENTORY.md) | Per-component revision, license and integration status |
| [docs/research/CUDA_RESEARCH_INDEX.md](docs/research/CUDA_RESEARCH_INDEX.md) | Canonical record of every native CUDA experiment and its outcome |
| [benchmarks/results/consolidated_runs.json](benchmarks/results/consolidated_runs.json) | Machine-readable record of all 15 measured runs |
| [docs/provenance.json](docs/provenance.json) | Machine-readable component provenance |

---

## Roadmap

The full project roadmap is maintained in [ROADMAP.md](ROADMAP.md).

**Current active phase:** Phase 4 — Repository Consolidation

**Next milestones:**
1. GPU diagnostic for IQ4_XS/NVFP4 kernel anomaly (Phase 0 artifact)
2. Nsight Systems profiling of integrated Strata runtime
3. Identification of top-5 kernels by runtime contribution
4. Evaluation of PR #8149 optimizations present in current binary

**Performance target:** 300 fresh tokens/s on representative coding workloads
(Phase 6). Current best: 296.50 tok/s (2026-12-29, spec 6; three-run mean
292.40 tok/s). Gap: ~1.2%.

---

## Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes.

### Key Guidelines

- All repository content must be in English (source, docs, commits, issues)
- Use conventional commit format: `type(scope): description`
- All technical claims require evidence classification (VERIFIED / ESTIMATED / HYPOTHESIS / FAILED / NOT TESTED)
- Benchmark results must include full reproduction metadata (commit SHA, hardware, software versions, workload definition)
- Never selectively remove valid measurements to inflate performance claims
- Cite upstream sources with pinned commit SHAs

### Branch Naming

`feat/*`, `perf/*`, `research/*`, `fix/*`, `docs/*`, `build/*`, `chore/*`

---

## Upstream Acknowledgments

Inferion studies, adapts, integrates, and extends existing open-source
implementations. It is **not** a clean-room implementation.

### Strata (MIT License)

- **Author:** Niko1221 and contributors
- **Repository:** https://github.com/Niko1221/Strata
- **Pinned commit:** `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (pr8149 branch)
- **Contribution to Inferion:** Complete Qwen4-35B-A3B inference engine, SM86
  kernel optimizations, MTP speculation, MMVQ backends

### qwengine (Apache-2.0 License)

- **Author:** satellitedown
- **Repository:** https://github.com/satellitedown/qwengine
- **Pinned commit:** `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` (main branch)
- **Contribution to Inferion:** Architectural reference for Qwen4 inference
  pipeline, DFlash2 speculative decoding, GDN/QSA/MoE design patterns

### Additional References

- **ggml** (MIT) — Copyright (c) 2023–2026 The ggml authors; referenced via Strata's GGUF reader
- **DFlash2 kernels by tjm8874** (MIT) — Copyright (c) 2026 Jesús Gulfo; referenced via Strata notices
- **Qwen team, Alibaba Cloud** — Qwen4 tokenizer reference files (Apache-2.0)

Full per-component provenance is recorded in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
and [docs/provenance.json](docs/provenance.json).

---

## Licensing and Provenance

### Project License

Inferion is proposed under the **Apache License 2.0**. See [LICENSE](LICENSE)
and [NOTICE](NOTICE).

### Upstream License Obligations

This project incorporates or references components under multiple licenses:

| Component | License | Obligation |
|-----------|---------|------------|
| Strata | MIT | Preserve copyright notices; cannot be replaced with Apache-2.0 |
| qwengine | Apache-2.0 | Compatible with project license |
| ggml (via Strata) | MIT | Preserve original notices |
| Zstandard (via Strata) | BSD-3-Clause | Preserve Meta copyright |

**Never assume the repository's root license automatically covers embedded
third-party components.** Components with unresolved licensing obligations are
quarantined until resolved.

### Provenance Tracking

All imported and adapted components are tracked with:
- Exact upstream repository URL and commit SHA
- Original file paths and author attribution
- Classification (directly reused / adapted / architectural inspiration)
- Local modification record

See [docs/provenance.json](docs/provenance.json) for machine-readable tracking.

---

## Disclaimer

This is a research project. No performance claims, hardware support guarantees,
or numerical correctness assurances are made beyond the specific verified
measurements documented above. Research targets described in documentation and
roadmap materials are aspirational goals, not achieved results. The project
does not claim functional correctness of generated model output.
