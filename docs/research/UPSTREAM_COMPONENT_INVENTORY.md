# Upstream Component Inventory

**Status:** VERIFIED by direct inspection of local repositories and Git history
**Machine-readable manifest:** `docs/provenance.json`
**Scope:** Every external component studied, referenced, integrated, or adapted by Inferion

This document records what each upstream component is, where its code lives, how it is
licensed, which revision was used, and — critically — **how it participates in the
production inference path**. All benchmark numbers published for Inferion reflect the
integrated upstream Strata engine, not original Inferion CUDA kernels.

## Integration status vocabulary

| Status | Meaning |
|---|---|
| `ACTIVE_PRODUCTION` | Executes on every inference run and produces measured results |
| `INTEGRATED_INACTIVE` | Built and linked into the repository but not exercised by the production path |
| `COMPILED_GPU_UNTESTED` | Compiles and passes CPU-side checks; GPU execution never validated |
| `REFERENCE_ONLY` | Read and analysed for design knowledge; no code linked or copied |
| `SUPERSEDED` | Historical experiment retained for evidence, not part of any current path |

---

## 1. Strata (pinned build dependency)

| Field | Value |
|---|---|
| Repository | `https://github.com/Niko1221/Strata.git` |
| Pinned revision | `a653051aedbb93dd99473d8bbc6ad23461bb65f6` |
| Branch | `pr8149` |
| Author of pinned commit | RubenTorney |
| Commit date | 2026-12-05 |
| License | **MIT** — `Copyright (c) 2026 Niko1221 and the Strata contributors` |
| SPDX identifier | `MIT` |
| Code copied into Inferion | No |
| Integration status | `ACTIVE_PRODUCTION` |

### Verification performed

The pinned revision was confirmed against the local clone at `Strata/`:

```
git -C Strata rev-parse HEAD
a653051aedbb93dd99473d8bbc6ad23461bb65f6
```

The license was read directly from `Strata/LICENSE`. Surrounding commits confirm the branch
carries Ampere-specific work:

- `a653051ae` — perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5 & fused 2-session decode
- `4872b41b2` — dflash2/cuda: support >8-row wide verify commits for --lookup-max-t 12/16
- `4e993789b` — dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86

### Source files consumed by Inferion

| Path | Role |
|---|---|
| `Strata/terminal/tools/qwen4_split_gguf.py` | GGUF splitting during model preparation |
| `Strata/terminal/tools/iq_pack.py` | Importance quantization packing |
| `Strata/terminal/tools/qwen4_mtp_rt.py` | MTP draft-layer runtime artifact conversion |
| `Strata/terminal/tools/_paths.py` | Pinned GGUF reader library resolution |
| Built `strata.exe` under `build-recovery/qwen4-gguf-v19.50/` | The engine producing every measured result |

### Hardware architecture support

SM86 (Ampere, RTX 3090) is the validated target of this branch. The pinned commit message
explicitly names `sm_86` tuning for GEMM variants and SMEM tensor-core paths.

### Evidence available

- All 15 archived engine logs under `build-recovery/` were produced by this engine
- Consolidated per-run records in `benchmarks/results/consolidated_runs.json`
- Best measured long-coding throughput: **248.48 tok/s** (MTP K2 + suffix, 8192 tokens)

### Limitations that must not be overstated

- Functional correctness of generated code was **not established** for any run
- Output coherence was assessed only from inspected excerpts and repetition diagnostics
- Historical GPU clock, driver version, CUDA version and engine-binary digest are
  **unknown** for past runs and are recorded as such rather than estimated

### Potential future use

Phase 5 candidates: Nsight Systems profiling of the integrated runtime to identify top
kernels by runtime contribution, and measurement of wait-for-rings latency.

---

## 2. Strata PR #8149 (SM86 optimization branch)

| Field | Value |
|---|---|
| Relationship | Branch `pr8149` of the pinned Strata repository above |
| Base commit | `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800` |
| License | MIT (inherited from Strata) |
| Code copied into Inferion | No |
| Integration status | `ACTIVE_PRODUCTION` (as the pinned revision) / `REFERENCE_ONLY` (for unmerged ideas) |

### What this branch contains

Analysis is recorded in `docs/research/STRATA_PR8149_ANALYSIS.md`. Components relevant to
the Ampere port:

- **DFlash2** — speculative decoding drafter with wide verify commits
- **Wide-64 / MMVQ** — interleaved lookup tables for SM86
- **QSA** — `block_scores` optimization and fused epilogue
- **GDN** — dispatch paths and adaptive split
- **Fused CUDA kernels** on SM80+
- **NVFP4** alternatives for Ampere (no native hardware support on SM86)

### Critical distinction still unresolved

The branch mixes optimizations **incorporated into the built binary** with material that is
**reference-only**. Which specific PR #8149 code paths execute in the production `strata.exe`
has **not** been determined by direct instrumentation. This is a Phase 5 investigation item,
not a completed finding.

### Evidence available

- Branch commit list verified locally
- Static analysis documented in `docs/research/STRATA_PR8149_ANALYSIS.md`

### Limitations

- No runtime profiling has confirmed which kernels execute
- Claims about performance contribution of individual PR components remain hypotheses

---

## 3. qwengine (architectural reference)

| Field | Value |
|---|---|
| Repository | `https://github.com/satellitedown/qwengine.git` |
| Pinned revision | `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` |
| Author of pinned commit | satellitedown |
| Commit date | 2026-12-06 |
| License | **Apache-2.0** — verified from `qwengine/LICENSE` |
| SPDX identifier | `Apache-2.0` |
| Code copied into Inferion | No |
| Integration status | `REFERENCE_ONLY` |

### Verification performed

```
git -C qwengine rev-parse HEAD
93bb63a8dc88311b7d2fa682ee0d9b8169db8065
```

License read directly from the local clone. The repository is Apache-2.0, compatible with
Inferion's proposed Apache-2.0 licensing.

### Components studied

| Path | Relevance |
|---|---|
| `ablate_qwen4.py` | Qwen4 ablation methodology |
| `bake_nvfp4_abliteration.py` | NVFP4 weight baking approach |
| `build_draft_vocab.py` | Draft vocabulary construction |
| `search_gdn_surgical.py` | GDN surgical search |
| `download_model.py` | Model acquisition workflow |

### Transitive attributions

qwengine derives from fngine, ingine, Cinference and NInfer. These are recorded in
`docs/provenance.json`. No qwengine code is linked into Inferion, so no derivative-work
obligation attaches to the Inferion source tree; attribution is preserved because the
architecture was studied.

### Vendored dependencies observed in qwengine

cpp-httplib (MIT), llama-jinja (MIT), nlohmann/json (MIT), spdlog (MIT), utf8proc
(MIT/Public Domain). These are **not** vendored into Inferion.

### Potential future use

Reference for Qwen4 architecture decisions and ablation methodology. No planned code reuse.

---

## 4. q4lite (Strata quantization subsystem)

| Field | Value |
|---|---|
| Repository | `https://github.com/Niko1221/Strata` — **not** a separate project |
| Pinned revision | `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (same pin as Strata) |
| Authors | Niko1221 and Strata contributors |
| License | **MIT** — inherited from the pinned Strata tree; verified in `docs/provenance.json` |
| Classification | `external-unmodified-build` |
| Code copied into Inferion | No — built unmodified from the pinned upstream paths |
| Integration status | `INTEGRATED_INACTIVE` |

### Clarification of an earlier misstatement

q4lite was initially recorded here as an unpinned component with unverified licensing. Direct
inspection of `docs/provenance.json` shows it is a subsystem **inside** the pinned Strata
repository at the verified MIT revision, not a third-party project. The licensing question is
therefore resolved and no quarantine is required.

### Upstream paths built by Inferion

Recorded in `docs/provenance.json` under `adapted_components`:

- `engine/src/q4lite/` (with `CMakeLists.txt`, `q4_mixer_sources.cmake`)
- `engine/src/artifact/{strata_reader.cpp,gguf_reader.cpp,dequant.cpp}`
- `engine/src/quant/sk_codecs.cpp`
- `engine/src/platform/{direct_file.cpp,memory.cpp}`
- `engine/src/core/vmm.cpp`
- `engine/src/kernels/ngram.cpp`, `engine/src/ngram/ple_reader.cpp`
- `engine/src/ling32/*` CUDA and CPU expert kernels
- `engine/src/kernels/cuda/{mla_latent_attn,native_rope,native_qsa*}.cu`
- `engine/include/strata/`
- `engine/tests/q4lite/`, `engine/tests/quant/`
- `engine/third_party/zstd-dec/`

### Inferion-side build integration

- `cmake/StrataQ4Lite.cmake`
- `cmake/StrataQ4LiteTests.cmake`
- Build directories `build-recovery/q4lite-v19.50/` and `build-recovery/strata-q4lite/`

### Integration status detail

The subsystem configures and builds, but no measured inference result is attributable to it
specifically. The production measurements come from the Qwen4 GGUF engine path, not q4lite.
Classification is `INTEGRATED_INACTIVE`.

### Evidence available

- Build scaffolding exists and configures
- Provenance entry records exact upstream paths and the MIT license
- No measured inference result attributable to q4lite specifically

---

## 5. Native MMVQ (SM86 lookup tables)

| Field | Value |
|---|---|
| Origin | Strata PR #8149 Wide-64/MMVQ concept, re-expressed in Inferion-owned code |
| License | Apache-2.0 (Inferion), informed by MIT-licensed upstream design |
| Integration status | `INTEGRATED_INACTIVE` |

### Source files

| Path | Role |
|---|---|
| `include/inferion/upstream/strata_mmvq.h` | Public interface |
| `src/upstream/strata_mmvq.cpp` | Implementation wrapper |
| `cmake/StrataMmvq.cmake` | Build integration |
| `tests/upstream/validate_strata_mmvq.cpp` | Validation harness (213 lines) |

### Integration status detail

The MMVQ wrapper is compiled and linked, and a validation executable exists. However:

- It is **not** on the production inference path; the engine uses its own MMVQ implementation
- No GPU execution of the Inferion-owned wrapper has been validated
- Classification is therefore `INTEGRATED_INACTIVE`, not `ACTIVE_PRODUCTION`

### Evidence available

- Compiles cleanly
- Validation harness present but GPU results not recorded

---

## 6. GGML quantization references

| Field | Value |
|---|---|
| Origin | GGML / llama.cpp block quantization formats |
| License | MIT (upstream); Inferion reimplementation is Apache-2.0 |
| Integration status | `COMPILED_GPU_UNTESTED` for most formats |

### Source files in Inferion

| Path | Role |
|---|---|
| `src/kernels/sm86/ggml_quant_types.h` | Block type definitions and dequantization |
| `src/kernels/sm86/quantized_fixtures.h` | Deterministic test fixtures |
| `tests/quantization/ggml_reference_fixtures.h` | FP64 reference vectors |

### Numerical validation history

This area has a documented failure-and-repair record that must be preserved:

1. **Commit `8fca21a`** — first quantized GEMV benchmark; 1/60 tests passed, 59 failed
2. **Commit `b714358`** — corrected GGML block sizes and dequantization algorithms
3. **Commit `88115b5`** — fixed the correctness gate that rejected tests with excellent
   accuracy (L2 ≈ 0.0002, cosine = 1.0) due to NaN/Inf handling and zero-norm cosine bugs
4. **Commit `4b2e313`** — repaired quantized fixtures and reference parity; added
   `quantized_fixtures.h` and `ggml_reference_fixtures.h`
5. **Commit `c938cce`** — accounted for FP16 output rounding in GEMV parity via
   `include/inferion/kernels/half_dot_product.h`

### Unresolved numerical issue

IQ4_XS and NVFP4_SW reported **exactly zero** relative L2 error and cosine similarity of 1.0
across all workloads while still failing the gate. The leading hypothesis is that the GPU
kernels did not execute, leaving output buffers at their zero initialization.

This was investigated on the CPU side and found to be partly a gate implementation bug, but
**GPU-side confirmation was never obtained**. Sentinel-value instrumentation was designed but
not executed because it requires GPU access. See
`benchmarks/results/QUANTIZED_BENCHMARK_FAILURE_ANALYSIS.md`.

### Evidence available

- 13 CPU-only correctness-gate unit tests passing (`tests/unit/test_numerical_correctness.cpp`)
- Two quantized benchmark JSON records from 2026-12-06
- Failure analysis and investigation summary documents

---

## 7. Inferion native kernels (original work)

| Field | Value |
|---|---|
| License | Apache-2.0 (Inferion original) |
| Integration status | `COMPILED_GPU_UNTESTED` |
| Production role | **None** — research artifacts only |

### Source files

| Path | Format | CPU validation | GPU validation |
|---|---|---|---|
| `src/kernels/sm86/gemv_fp16.cuh` | FP16 | Passed | Not recorded |
| `src/kernels/sm86/gemv_q8_0.cuh` | Q8_0 | Passed | Not recorded |
| `src/kernels/sm86/gemv_q4k.cuh` | Q4_K | Passed | Not recorded |
| `src/kernels/sm86/gemv_q6k.cuh` | Q6_K | Passed | Not recorded |
| `src/kernels/sm86/gemv_iq4xs.cuh` | IQ4_XS | Passed | **Zero-error anomaly** |
| `src/kernels/sm86/gemv_nvfp4.cuh` | NVFP4 (software) | Passed | **Zero-error anomaly** |

Supporting infrastructure:

- `include/inferion/kernels/bench_harness.h`, `src/kernels/common/bench_harness.cpp`
- `include/inferion/kernels/numerical_correctness.h` — five-condition correctness gate
- `include/inferion/kernels/model_workloads.h` — Qwen4-35B-A3B dimensions
- `include/inferion/kernels/half_dot_product.h` — FP16 rounding-aware parity

### Explicit statement of non-integration

These kernels are **not** used by the production inference path. Every published Inferion
throughput figure comes from the upstream Strata engine. No claim may attribute Strata
performance to these kernels.

### Evidence available

- All kernels compile for SM86
- CPU numerical correctness framework passes 13/13 tests
- Two quantized benchmark runs recorded, both showing the gate-failure pattern above

---

## Summary matrix

| Component | Revision | License | Status | Produces measured results? |
|---|---|---|---|---|
| Strata (pinned) | `a653051ae` | MIT | `ACTIVE_PRODUCTION` | **Yes — all of them** |
| Strata PR #8149 | branch of above | MIT | `ACTIVE_PRODUCTION` / `REFERENCE_ONLY` | Yes, via the pinned build |
| qwengine | `93bb63a8` | Apache-2.0 | `REFERENCE_ONLY` | No |
| q4lite | `a653051ae` (Strata) | MIT | `INTEGRATED_INACTIVE` | No |
| Native MMVQ wrapper | Inferion-owned | Apache-2.0 | `INTEGRATED_INACTIVE` | No |
| GGML quantization refs | reimplementation | MIT upstream | `COMPILED_GPU_UNTESTED` | No |
| Inferion native kernels | Inferion-owned | Apache-2.0 | `COMPILED_GPU_UNTESTED` | No |

## Open blockers

1. **PR #8149 incorporation is not instrumented.** Which upstream optimizations actually
   execute in `strata.exe` remains undetermined; the branch mixes production code with
   reference-only material.
2. **IQ4_XS/NVFP4 zero-error anomaly lacks GPU confirmation.** Sentinel-value diagnostics are
   designed but unexecuted because they require GPU access, which the development agent must
   not consume while the inference backend is running.

## Licensing conclusion

All components trace to either MIT (Strata and its subsystems, including q4lite) or
Apache-2.0 (qwengine). Both are compatible with Inferion's proposed Apache-2.0 license. No
component is vendored into the Inferion source tree; upstream code is built from pinned
revisions and referenced for design knowledge only. Original Inferion work — the native
kernels, benchmark harness, correctness gate and tooling — is Apache-2.0.

No licensing quarantine is required.