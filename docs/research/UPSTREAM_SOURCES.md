# Upstream Sources

This document records the exact upstream revisions studied during the Discovery phase.
These repositories are maintained as separately managed, pinned references and are **not**
committed to this repository (see `.gitignore`).

## qwengine

| Field | Value |
|-------|-------|
| Repository | https://github.com/satellitedown/qwengine |
| License | Apache-2.0 |
| Pinned Commit | `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` |
| Branch | `main` |
| Checkout Command | `git clone https://github.com/satellitedown/qwengine.git && cd qwengine && git checkout 93bb63a8dc88311b7d2fa682ee0d9b8169db8065` |

### Purpose
Primary reference for Qwen4-35B-A3B inference architecture, kernel implementations,
DFlash2 speculative decoding, GDN recurrent layers, QSA sparse attention, and MoE routing.

### Key Files Studied
- `src/core/model_dims.h` — Model dimension constants
- `src/kernels/common/mma.cuh` — Tensor Core MMA primitives (Blackwell dependencies)
- `src/kernels/common/pdl.cuh` — Programmatic Dependent Launch (SM90+ only)
- `src/kernels/moe/moe_decode.cu` — NVFP4 MoE decode kernels
- `src/kernels/dflash/dflash.h` — DFlash2 drafter interface
- `src/kernels/gdn/gdn.h` — Gated DeltaNet interface
- `CMakeLists.txt` — Build configuration (hard-coded sm_120a)

## Strata

| Field | Value |
|-------|-------|
| Repository | https://github.com/Niko1221/Strata |
| License | MIT |
| Pinned Commit | `a653051aedbb93dd99473d8bbc6ad23461bb65f6` |
| Branch | `pr8149` |
| PR Base Commit | `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800` (main) |
| Checkout Command | `git clone https://github.com/Niko1221/Strata.git && cd Strata && git checkout a653051aedbb93dd99473d8bbc6ad23461bb65f6` |

### Purpose
Reference for SM86-compatible kernel solutions, MMVQ interleaved matvec tables,
Wide-64 optimizations, fused CUDA kernels, and multi-GPU layer split strategies.

### PR #8149 Commits Analyzed
| Commit | Description |
|--------|-------------|
| `a653051ae` | perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5 & fused 2-session decode |
| `4872b41b2` | dflash2/cuda: support >8-row wide verify commits for --lookup-max-t 12/16 |
| `4e993789b` | dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86 |
| `e1fa87592` | kernels/cuda: add sm_86 80+ SM interleaved MMVQ tables and hoisted multi-row Q8_0 kernel |
| `19c0a9e00` | kernels/cuda: specialize prompt_attn_i8v3 for G <= 8 with m8n8k16 and 4 blocks/SM |
| `9119a1588` | dflash2/cuda: generalize head/hidden geometry to support Qwen4-35B-A3B drafters |
| `2c7f9f557` | prefill/cuda: raise kMaxBatch to 256 for single-launch 256-expert MoE prefill |
| `b36142e94` | prefill/cuda: enable fused IQ4_XS down projection on sm_80+ when n_ff % 256 == 0 |
| `a19e29c38` | kernels/cuda: fuse QSA attention output gate + FP16 epilogue on sm_80+ |

### Key Files Studied
- `docs/NVFP4.md` — NVFP4 quantization alternatives (w4a8 works on SM75+)
- `docs/MMVQ_IL_TABLE.md` — Interleaved matvec table structure and SM86 measurements
- `docs/QSAROWS.md` — QSA block scores optimization for decode windows
- `docs/GDN_CONTRACT.md` — GDN prompt-path contract and numerical tiers
- `docs/QWEN4_35B.md` — Qwen4-35B-A3B on multi-GPU setups
- `engine/src/kernels/cuda/native_mmvq.cu` — MMVQ implementation with SM86 tables

## Acquisition Instructions

To reproduce the Discovery phase analysis:

```bash
# Clone and pin qwengine
git clone https://github.com/satellitedown/qwengine.git
cd qwengine
git checkout 93bb63a8dc88311b7d2fa682ee0d9b8169db8065

# Clone and pin Strata (PR #8149 branch)
cd ..
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout a653051aedbb93dd99473d8bbc6ad23461bb65f6
```

**Note:** These repositories are excluded from version control via `.gitignore`
and should be acquired separately for reference purposes only.