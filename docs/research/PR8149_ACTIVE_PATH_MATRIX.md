# PR #8149 Active-Path Matrix — Phase 5B

**Status:** Static analysis + archived-log evidence. VERIFIED where cited; HYPOTHESIS marked.
No GPU execution was performed. All Strata paths relative to `Strata/engine/`.
**Pin:** `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (branch `pr8149`, base `f60fcb314`).
**Production binary:** `build-recovery/qwen4-gguf-v19.50/strata-qwen4-gguf/strata.exe`,
built 2026-12-06 from this exact tree (VERIFIED: build directory timestamps,
`cmake/StrataQwen4Gguf.cmake` passes `-DSTRATA_GEOMETRY=q4_lite`).

## 1. What "PR #8149" actually contains — attribution correction

The branch `pr8149` carries exactly 10 commits beyond its base `f60fcb314` (VERIFIED:
`git log f60fcb314..a653051ae`):

| Commit | Subject | Component |
|---|---|---|
| `a653051ae` | perf/sm86: Solo Wide-64 coalesced SMEM Q8_0 TC, adaptive GDN split, SuffixDrafter v5 & fused 2-session decode | MMVQ/Q8_0 TC, GDN, drafter, verify |
| `4872b41b2` | dflash2/cuda: support >8-row wide verify commits | DFlash2 |
| `4e993789b` | dflash2/cuda: tune Q4_0 and Q8_0 GEMM variants for sm_86 | DFlash2 |
| `e1fa87592` | kernels/cuda: add sm_86 80+ SM interleaved MMVQ tables and hoisted multi-row Q8_0 kernel | MMVQ IL tables (`kIlRows_861`, `kIlRows58_861`) |
| `19c0a9e00` | kernels/cuda: specialize prompt_attn_i8v3 for G <= 8 with m8n8k16 | QSA prompt attention |
| `9119a1588` | dflash2/cuda: generalize head/hidden geometry for Qwen4-35B-A3B | DFlash2 |
| `2c7f9f557` | prefill/cuda: raise kMaxBatch to 256 | Prefill MoE |
| `b36142e94` | prefill/cuda: fused IQ4_XS down projection on sm_80+ | Prefill fused |
| `a19e29c38` | kernels/cuda: fuse QSA attention output gate + FP16 epilogue on sm_80+ | QSA |
| `e30f5d4d9` | program: balance near-tie multi-GPU auto layer splits | Multi-GPU (unused here) |

**Critical attribution finding (VERIFIED):** none of the 19 runtime speed switches originated
in these 10 commits. Every switch's first appearance in `src/` predates the PR base
`f60fcb314` (2026-12-05):

| Switch | Origin commit | Date | Pre-base? |
|---|---|---|---|
| ADAPT_LAG, CPU_IQ_ALL_EXACT1, SIDE_MIXER, GU_SWIGLU, B6_MMVQ_ROWS, DEQUANT_SIDE, LFUSE, PLE_COMPACT, PLE_COPY_STREAM, HC_UPMIX, EXP_MODE | `4058aa782` (layout move for 0.2.16; earliest surviving history) | 2026-11-17 | Yes |
| ATTN_DAILY | kernel `731528beb` | 2026-10-12 | Yes |
| QSA_ROWS | kernel `5b6c93987` | 2026-10-12 | Yes |
| GR_UP75 | kernel `80872d434` | 2026-10-12 | Yes |
| Q80_ROWS1 | `e6efa2b16` / table default `f66d9de85` | 2026-11-19 | Yes |
| PREFILL_CPU_SHARE_NT | `16c3fa0cd` / table `431a26db1` | 2026-11-19…21 | Yes |
| VERIFY_DEVICE_HITS | `a14c910fe` / table `431a26db1` | 2026-11-21 | Yes |
| SMALL_UNR | `534802c8d`, SM86 table entry via `a389331b9` (qwen4-opt) | 2026-11-22 / 2026-12-04 | Yes |
| QFUSE | table `431a26db1`; SM86 activation via `a389331b9` (qwen4-opt, q4_lite-gated) | 2026-11-21 / 2026-12-04 | Yes |

**Conclusion (VERIFIED):** the 19-switch SM86 stack is inherited Strata mainline work
## 2. The 19-switch runtime matrix

The engine prints the active set at startup (VERIFIED: line 1 of every archived log):
`strata: sm_86 (Ampere): 19 exact speed switches on by default (STRATA_SM86_PERF=0 turns them
off; a switch you set is kept): ...`. The table below merges the defaults table
(`src/core/nv_defaults.cpp:42-86`), the read sites, and archived-log evidence.

"Compiled in" = the reading code is in the pinned tree that built the binary (always true —
one binary, all paths compiled). "Runtime evidence" = an archived production log line that
proves the path executed in the reference configuration.

| # | Switch | Default (SM86) | Read site(s) | Controlled path | Runtime evidence in reference logs |
|---|---|---|---|---|---|
| 1 | ADAPT_LAG | `2` | `program/generate.cpp:2321` | Expert-tier copy lag: swaps get two windows to land before use; affects adaptive tier determinism | "adaptive tier 964 experts swapped ... (every 4 rounds)" — tier active |
| 2 | CPU_IQ_ALL_EXACT1 | `1` | `kernels/cpu/native_expert.cpp:589` | CPU IQ expert path uses the exact-1 kernel for all cases | Announced once via stderr "GATE=STRATA_CPU_IQ_ALL_EXACT1 active=1" when hit; ~0.06 CPU experts/layer/round so rarely hit |
| 3 | SIDE_MIXER | `2` | `core/verify.cpp:287` | Mixer input-only GDN gates + QSA indexer on graph branch(es) beside the main window graph | Window graph active; branch structure visible in Nsight capture (pending) |
| 4 | ATTN_DAILY | `1` | `kernels/cuda/qsa_decode_attn.cu:920` | Daily decode attention (attn_chunk_kernel_pre75 + merge v2) for QSA layers | 10 QSA layers ran in prefill+decode; per-kernel confirmation pending profiling |
| 5 | GR_UP75 | `1` | `kernels/cuda/fused_gr.cu:1567` | Hyper-connection up projection with hoisted row loads | Staged HC read confirmed by log line "strata hc: ... runs as staged" |
| 6 | GU_SWIGLU | `1` | `kernels/cuda/iq_kernels.cu:4685` | Routed-expert gate/up + SwiGLU + q8_1 blocks in one launch (`native_gu_swiglu_kernel`) | Expert path active every round; kernel-level confirmation pending |
| 7 | QSA_ROWS | `1` | `kernels/cuda/qsa_select.cu:2032,2204` | block_scores with queries in registers, 6 shuffles/block | QSA layers active; per-kernel confirmation pending |
| 8 | B6_MMVQ_ROWS | `1` | `kernels/cuda/native_mmvq.cu:1250` | Dense multi-column MMVQ layout with activation blocks of every column | Dense projections run every round; kernel-level confirmation pending |
| 9 | DEQUANT_SIDE | `1` | `prefill/gemm.cu:741` | Dense GEMM dequantization on a side stream (two scratches) vs serial | Prefill + decode dense GEMMs; side-stream overlap visible in Nsight (pending) |
| 10 | LFUSE | `1` | `core/verify.cpp:136` (+gate/pair sub-switches :199-200) | Fused gated combine and kv-append q8 steps; combine requires all-resident or n>1 with q4_opt (`verify.cpp:1726-1729`) | Combine path condition met (q4_opt build, decode batches); kernel-level confirmation pending |
| 11 | PLE_COMPACT | `1` | `prefill/prefill.cpp:298` | Raw IQ4_NL PLE rows dequantized on device vs host decode | "PLE direct read probe: 154544 rows/s" — PLE active every window |
| 12 | PLE_COPY_STREAM | `1` | `prefill/prefill.cpp:304` | PLE raw rows copied on a dedicated stream instead of the compute stream | Same as above; stream separation visible in Nsight (pending) |
| 13 | HC_UPMIX | `1` | `prefill/prefill.cpp:989` | Fused HC up-projection + mix (gr_upmix), chunks of 33+ tokens | **Prefill-path fusion; decode window uses the staged read instead** (log: "runs as staged"). Expected decode impact: none |
| 14 | Q80_ROWS1 | `1` | `kernels/cuda/native_mmvq.cu:1401` | One-row-per-block Q8_0 dense kernel (two-row kernel's bits) | Q8_0 dense reads active (HC_Q8 Q8_0 projections confirmed in log) |
| 15 | EXP_MODE | `8` | `kernels/cuda/iq_kernels.cu:6893,6939` | Grouped native experts mode-8 layout | Expert compute every round; layout confirmed by "native pack ... experts" load lines |
| 16 | PREFILL_CPU_SHARE_NT | `32` | `prefill/prefill.cpp:724-726` | CPU prefill share thread count / chunk policy | Log: "CPU share rule ... 7 pool workers: chunks up to 3072 tokens take the share" — active in prefill only |
| 17 | QFUSE | `1` (q4_lite-gated) | `core/verify.cpp:331`; self-commit interaction `:334,1685` | Fused HC-read q8_1 group counters; in q4_lite builds the one-token self-commit is kept (`STRATA_QFUSE_BLOCKS_SELF_COMMIT` false when q4_opt enabled) | Decode windows active; interaction is q4_lite-specific — ablation must record token-identity, not just speed |
| 18 | SMALL_UNR | `3` (q4_lite-gated) | `kernels/cuda/native_bf16.cu:381`, `verify_kernels.cu:1305` | Bit 0: bf16 router read; bit 1: GDN a/b projection constant-trip loops | Router + GDN run every round; kernel-level confirmation pending |
| 19 | VERIFY_DEVICE_HITS | `1` (VRAM > threshold) | `core/verify.cpp:1527-1534`, `core/expert_source.cpp:5782,7384` | GPU builds its own VRAM hit plan; host only marks kind[]; forces pcie_frac 0 | Log line 2: "STRATA_VERIFY_DEVICE_HITS=1 -> pcie_frac 0.00" and "token graph hit path: 9622 resident experts, decided on the device" — **explicitly active** |

Additional runtime-set switch not in the 19: **STRATA_HC_Q8=1** auto-armed by
`NativeDense::apply_hc_q8_default` because the UD GGUF carries Q8_0 HC projections
(VERIFIED: `core/native_dense.cpp:692-700`; log line "strata: STRATA_HC_Q8=1: 0.34 GiB of
Q8_0 hyper-connection projections for the verify read"). It changes bits (rounding-level) and
is part of the true reference configuration; ablations must keep it as-is unless testing it
deliberately.
(October–December 2026), partially tuned by the qwen4-opt commit `a389331b9`
("sm_86 decode/prefill/MTP optimizations for Qwen4-35B-A3B on 1xRTX 3090", in the pin's
ancestry). PR #8149's own contributions are the 10 commits above — IL tables, DFlash2
geometry/wide-verify, prompt-attention specialization, prefill fusions — not the switch stack.
## 3. Compile-time evidence

- `STRATA_Q4_OPT=1` is defined by `cmake/strata_geometry.cmake:46-51` exactly when
  `STRATA_GEOMETRY=q4_lite` + CUDA + not HIP — the production build's configuration
  (VERIFIED). This gates the qwen4-opt decode/prefill/MTP changes and the SM86 QFUSE/SMALL_UNR
  defaults (`nv_defaults.cpp:74-84`). `STRATA_Q4_OPT=0` in the environment disables them at
  runtime for A/B on the same binary.
- CUDA architectures: `CMAKE_CUDA_ARCHITECTURES=86` only (VERIFIED: CMakeCache.txt).
- Build flags: Release, `--allow-unsupported-compiler` NVCC guard (CUDA 13.0 + MSVC 19.50).

## 4. Interaction notes that constrain ablation

1. **QFUSE vs GR_UP75 vs self-commit (VERIFIED, `nv_defaults.cpp:60-62,74-84`,
   `verify.cpp:334,1685`):** on non-q4_lite shapes QFUSE=1 overrides GR_UP75 and disables the
   one-token self-commit (~5% partial-VRAM decode regression, upstream #6583). In this q4_lite
   build the self-commit is kept, so QFUSE and GR_UP75 coexist. Ablating QFUSE here tests a
   different configuration than upstream's warning describes — record both speed and token
   identity.
2. **HC_UPMIX is a prefill-path fusion (VERIFIED: `prefill.cpp:989` context, chunks of 33+
   tokens):** decode throughput ablation should show ~zero effect; if it does not, the run was
   contaminated. Use it as a positive control.
3. **PREFILL_CPU_SHARE_NT affects prefill only (VERIFIED: `prefill.cpp:724`):** same
   positive-control logic; decode tok/s must be unchanged when it is ablated.
4. **ADAPT_LAG trades determinism for speed (VERIFIED: `nv_defaults.cpp:47-51`):** with it, a
   swapped-in expert can run on GPU or CPU by copy timing, making repeat runs differ. Any
   ablation involving ADAPT_LAG must compare token sequences, not only throughput.
5. **LFUSE combine gate (VERIFIED: `verify.cpp:1726-1729`):** requires all-resident or
   (n>1 and q4_opt). The reference run was not fully resident (9622/10240 slots; "320 of 10240
   experts are not on it" in the no-MTP log), so the n>1 q4_opt branch governs. T=1-only windows
   would take a different path.
6. **VERIFY_DEVICE_HITS forces pcie_frac 0 (VERIFIED: log line 2):** ablating it re-enables
   PCIe flag waits — expect a large regression; it is a keep, not a candidate.

## 5. Ablation methodology (for maintainer GPU execution)

Reference configuration: the archived long-coding run
`mtp-spec3-no-suffix-2026-12-08T12-55-10` (MTP IQ4_NL, --spec 3, --suffix-draft 0, greedy,
513 prompt tokens, 8192 generated, 16384 context; 246.89 tok/s, wait-for-rings 7.871 ms/round).

Rules:
- One switch per run, set explicitly to its off value in the environment (a user-set value is
  never overridden by the defaults table — VERIFIED: `nv_defaults.cpp:240`).
- Keep every other switch at its SM86 default; do not stack ablations in round 1.
- Record for every run: decode tok/s, wait-for-rings, pool, host, commit ms/round, MTP
  ms/round drafting, drafts accepted/proposed, tokens-per-round, and the output token IDs
  (token identity vs reference).
- Minimum 2 repetitions per ablation; interleaved A/B order to cancel thermal drift.
- Preflight: stop the development backend, verify GPU idle, record VRAM/RAM/commit headroom.

Priority tiers (based on measured upstream deltas in the defaults table and reference-run
relevance; HYPOTHESIS until measured here):

| Tier | Switches | Rationale |
|---|---|---|
| T1 — decode critical path | GU_SWIGLU, EXP_MODE, SIDE_MIXER, QFUSE, SMALL_UNR, LFUSE, B6_MMVQ_ROWS, Q80_ROWS1 | Execute every decode round on the expert/dense path |
| T2 — window structure | ATTN_DAILY, QSA_ROWS, GR_UP75, VERIFY_DEVICE_HITS, ADAPT_LAG | Change window graph shape, attention kernel, or tier policy |
| T3 — pipeline/PLE (expected ~0 decode effect; controls) | DEQUANT_SIDE, PLE_COMPACT, PLE_COPY_STREAM, HC_UPMIX, PREFILL_CPU_SHARE_NT, CPU_IQ_ALL_EXACT1 | Prefill/PLE/host-path fusions; ablation doubles as contamination control |

Group runs (round 2, only after T1 singles): {fused-expert group: GU_SWIGLU+LFUSE+EXP_MODE},
{window-branch group: SIDE_MIXER+QSA_ROWS+ATTN_DAILY}, and the full-stack control
`STRATA_SM86_PERF=0` (all 19 off) to bound the total stack contribution on this exact
hardware and workload.

The generated experiment definitions live in `benchmarks/ablation/sm86_ablation_matrix.json`
(machine-readable, consumed by `scripts/profiling/run-ablation.ps1`).
Any statement that "the 19 switches came from PR #8149" is incorrect and must not be repeated.