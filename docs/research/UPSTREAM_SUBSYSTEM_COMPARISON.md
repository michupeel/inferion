# Upstream Subsystem Comparison — Strata vs qwengine vs Inferion

**Status:** Static source audit (Phase 5A). VERIFIED where a file/symbol citation is given;
HYPOTHESIS where marked. No GPU measurement was performed for this document.
**Pins:** Strata `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (branch `pr8149`),
qwengine `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` (main). Both verified against the local
clones with `git rev-parse HEAD`.
**Purpose:** Go beyond `UPSTREAM_COMPONENT_INVENTORY.md` (which records revision/license/status)
with a per-subsystem technical comparison of the two upstream engines and the Inferion kernel
lab. All Strata paths are relative to `Strata/engine/`; all qwengine paths to `qwengine/src/`.

## Evidence vocabulary

- **VERIFIED** — read directly in the pinned source at the cited path/symbol.
- **HYPOTHESIS** — plausible inference from source structure, not yet measured.
- Performance numbers quoted from upstream documentation are upstream claims on upstream
  hardware; they are labeled with their source and are not Inferion measurements.

## Production-path note

Every verified Inferion throughput number comes from the production binary
`build-recovery/qwen4-gguf-v19.50/strata-qwen4-gguf/strata.exe`, built unmodified from the
pinned Strata `engine/` tree with `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86`
(VERIFIED: `cmake/StrataQwen4Gguf.cmake`, `build-recovery/qwen4-gguf-v19.50/CMakeCache.txt`).
The q4lite standalone target and the Inferion MMVQ wrapper are built but not on that path
(`INTEGRATED_INACTIVE` per the component inventory).

---

## 1. Quantized GEMV / MMVQ (decode dense projections)

| Aspect | Strata (production) | qwengine | Inferion kernel lab |
|---|---|---|---|
| Primary symbol | `native_mmvq` family, `src/kernels/cuda/native_mmvq.cu` | `src/kernels/linear/linear_bf16.cu`, `linear_output.cuh` (BF16 MMA) + NVFP4 paths | `src/kernels/sm86/gemv_*.cuh` (Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4_SW; FP16) |
| Architecture support | SM60–SM121 selected at runtime; SM86 tables measured on RTX 3090/A4000 (VERIFIED: `kIlRows_861` at `native_mmvq.cu:4032`, comment "read off mmvq_il_parity --bench --emit-table on an RTX 3090 (82 SMs)") | Build refuses every arch except `120a` (VERIFIED: root `CMakeLists.txt` FATAL_ERROR) | SM86 only, research artifacts |
| Quantization formats | IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K (+Q8_0 dense); interleaved lookup tables (IL) per format/token-count/row-class | NVFP4 (hardware E2M1 on Blackwell), BF16; software decode required off-SM100 | Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4 software (`e2m1_doubled_value` + UE4M3 scales) |
| Tensor geometry | 1–8 token windows (verify), IL tables for 2–4 and wide 5–8 paths (`kIlRows58_861`, `native_mmvq.cu:4131`) | T=1..8 decode graphs, one graph per width (VERIFIED: `model/step_graph.h` header comment) | T=1 GEMV only; no batched MMQ |
| Memory layout | Row-major quantized blocks; IL interleaving reorders rows per warp table | Weights pre-baked for MMA tiles (`linear/quantize.cu`) | Plain GGML block rows |
| Algorithm | Dequant-to-register dot products with IL row interleave; bitwise-identical to plain kernel when IL on (upstream claim, `docs/MMVQ_IL_TABLE.md`) | Dequant NVFP4→BF16 tiles → BF16 MMA (`moe_prefill.cu` header) | Scalar/warp FP32 accumulate, FP16 store |
| Required instructions | Standard FP32 FMA + shuffles; no Blackwell dependency on the SM86 path | `cvt.rn.bf16x2.e2m1x2`, `mma...e2m1...ue4m3` (SM100+/SM120a) in `common/mma.cuh:107-114`, `linear/quantize.cu:59` | FP32 FMA, shuffles only |
| Launch config | Per-table warp-row counts; dispatch by `dev_class()` (`native_mmvq.cu:1362`) | Fixed per kernel | unfused: 256 threads/1 row each; warp: 8 warps/block, 1 row/warp |
| Sync model | Stream-ordered; graph-capturable | Graph-capturable launchers (VERIFIED: `dflash.h` header) | Default stream |
| Correctness evidence | Upstream parity harnesses (`mmvq_il_parity`, `mmvq_multi_parity`) built here but GPU-unrun in Inferion | Upstream claims; not validated here | CPU fixture replay reproduces 60/60 historical gate decisions (VERIFIED: `UPSTREAM_FIRST_INFERENCE.md`); GPU runs pending sentinel diagnostic |
| Performance evidence | Upstream: IL tables +1–4% on SM86-class cards (upstream claim) | Upstream RTX 5090 numbers only | None on GPU |
| Integration requirement | Already in production binary | Full port needed (arch gate + instruction replacements) | Would replace nothing today; parity-first candidate |

**Finding A1 (VERIFIED):** The production binary already contains SM86-measured MMVQ IL tables
(`kIlRows_861`, `kIlRows58_861`) selected at runtime when the device reports 80+ SMs
(`native_mmvq.cu:4291-4293`, `STRATA_MMVQ_IL_861`). The RTX 3090 (82 SMs) qualifies. Whether
the IL path is exercised in the current workload mix is a runtime question for Phase 5D
profiling, not a source question.

**Finding A2 (VERIFIED):** qwengine's linear-algebra core cannot compile for SM86 without
editing its architecture gate and replacing three instruction families (E2M1 conversion,
NVFP4 MMA, PDL). Its BF16 GEMM structure is a design reference, not a drop-in.
## 2. Small-batch GEMM (verify windows T=2..8)

- **Strata:** verify windows run through the same MMVQ family with wide IL tables
  (`kIlRows58_861`); DFlash2 wide verify commits extend beyond 8 rows
  (commit `4872b41b2`, VERIFIED in branch log). GEMM variants for Q4_0/Q8_0 tuned for sm_86
  (commit `4e993789b`).
- **qwengine:** one CUDA graph per width T=1..8 covering the whole step
  (VERIFIED: `model/step_graph.h`). No separate small-GEMM kernels; everything is inside the
  captured graph.
- **Inferion:** none. Kernel lab is T=1 only.
- **Hypothesis H-A2-1:** For the 300 tok/s goal, verify-window efficiency at T=3 (the current
  reference configuration) matters more than T=1 GEMV speed, because 2.65 tokens/round are
  produced per window (VERIFIED from the reference log). Profiling must separate T=1 from T>1
  windows; `STRATA_VERIFY_PROFILE` already reports per-window-width GPU stage times
  (VERIFIED: `verify.cpp:3759` `profile_by_t_report`, gated with `STRATA_SPEC_T_CYCLE`).

## 3. Tensor Core utilization

- **Strata SM86 path:** Q8_0 "Solo Wide-64 coalesced SMEM" tensor-core kernel named in the
  pinned commit subject (VERIFIED: commit message); `dense_i8_tc.cu` exists in the MMVQ build
  set (VERIFIED: `docs/provenance.json` upstream paths). INT8 `mma.sync m8n8k16` specialization
  for prompt attention at G<=8 (commit `19c0a9e00`).
- **qwengine:** BF16 MMA everywhere (`common/mma.cuh`), NVFP4 MMA on Blackwell only.
- **Inferion:** no tensor-core kernels; FP32 FMA only.
- **HYPOTHESIS H-A3-1:** The production decode is dominated by memory-bound expert reads, not
  compute; TC utilization gains would apply mainly to dense projections and prefill. Profiling
  (Phase 5D) must confirm before investing here.

## 4. MoE routing and expert gate/up/down

| Aspect | Strata | qwengine | Inferion |
|---|---|---|---|
| Router | 257-row gate (256 experts + shared), top-8 softmax renormalized | Identical geometry (VERIFIED: `kernels/moe/moe.h` header: "256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512"; router stride 257) | Workload shape recorded (`model_workloads.h` kRouterRows=257) |
| Expert compute | Grouped native expert kernels; layout selectable via `STRATA_EXP_MODE` (mode 8 default on SM86 table, VERIFIED: `nv_defaults.cpp:71`; read at `iq_kernels.cu:6893`) | NVFP4 decode into BF16 MMA tiles (`moe_decode.cu`, `moe_prefill.cu`) | None |
| Fused gate/up+SwiGLU | `STRATA_GU_SWIGLU=1` fuses gate/up, SwiGLU and q8_1 blocks in one launch (`native_gu_swiglu_kernel`, VERIFIED: `iq_kernels.cu:3224,4680-4685`) | Separate kernels inside the step graph | None |
| Expert residency | VRAM expert cache + RAM/file tiers; adaptive swap (`STRATA_ADAPT_LAG`); on-device hit planning (`STRATA_VERIFY_DEVICE_HITS`) | Single-GPU resident weights (safetensors) | N/A |
| Evidence in production log | "R4 hit path ON", "token graph hit path: 9622 resident experts, decided on the device" (VERIFIED: archived long-coding log) | — | — |

**Finding A4-1 (VERIFIED):** The reference run had 9622/9622 cache slots resident and
~0.06 CPU-expert misses per layer per round (archived log line "verify window ... CPU experts
0.06 distinct / 0.06 routed per layer"). Expert *residency* is not the bottleneck at this
configuration; expert *compute and dispatch inside the window* are inside the wait-for-rings
span (see `WAIT_FOR_RINGS_ANALYSIS.md`).

## 5. Fused SwiGLU / activation quantization

- **Strata:** `STRATA_GU_SWIGLU=1` (SM86 default, VERIFIED: `nv_defaults.cpp:57` with measured
  drop-one deltas "-0.8, -1.4" percent on A4000/3060); q8_1 activation images written by the
  fused expert path; `STRATA_LFUSE=1` fuses the gated combine and kv-append q8 steps
  (VERIFIED: `verify.cpp:136` `g_lfuse()`, `kv_q8.hpp:31`, `native_mmvq.hpp:157`).
- **qwengine:** SwiGLU inside MoE decode kernels; no separate switch.
- **Inferion:** none.

## 6. Expert weight layout

- **Strata:** `STRATA_EXP_MODE` selects among grouped-native-expert layouts; mode 8 is the
  SM86/SM120/GB10 default and is described as "exact against the CUDA layout on UD-Q4_K_XL"
  (VERIFIED: `nv_defaults.cpp:128-129` comment; `iq_kernels.cu:5989-6006,6891-6939`). The
  production model mixes IQ4_XS/Q5_K (8 layers) and Q4_K/Q5_K (32 layers) expert types
  (VERIFIED: `prepared.json` `expert_types`).
- **qwengine:** NVFP4 group-16 layout with UE4M3 scales (`qsa/nvfp4_group16_codec.cuh`,
  `linear/quantize.cu`).
- **Inferion:** GGML block layouts only in the lab.
## 7. GDN recurrence (30 layers)

- **Strata:** dispatch hierarchy TC scan → chunked → key-head → cols-pipe
  (VERIFIED: `docs/GDN_CONTRACT.md` via PR analysis §5); adaptive GDN split in the pinned
  commit; `STRATA_GDN_TC`/`STRATA_GDN_CHUNKED` are Linux-CUDA defaults elsewhere, not in the
  SM86 table (VERIFIED: absent from the SM86 list in `nv_defaults.cpp:44-73`).
- **qwengine:** BF16/FP32 recurrence, conv1d, gating — all SM86-compatible arithmetic; only
  PDL calls need stubs (VERIFIED: `kernels/gdn/*`, `common/pdl.cuh`; compatibility matrix §11).
- **Inferion:** none.

## 8. QSA attention (10 layers)

- **Strata:** `STRATA_QSA_ROWS=1` register-resident query block_scores (VERIFIED:
  `qsa_select.cu:2032,2204`; upstream RTX 3060 measurement -33% at T=4 in `docs/QSAROWS.md`);
  fused output gate + FP16 epilogue (commit `a19e29c38`); Daily decode attention via
  `STRATA_ATTN_DAILY=1` (VERIFIED: `qsa_decode_attn.cu:920`; SM86 default in the table).
  Production log confirms "QSA layers: norm + rope in one pass on, attention gate in the
  attention epilogue off" — i.e. the fused-epilogue variant is NOT active in this build's
  QSA path as configured (VERIFIED: archived log line; HYPOTHESIS: it is gated by a separate
  switch or geometry check, to confirm in Phase 5B ablation).
- **qwengine:** BF16 paged attention with online softmax, Hadamard d256, FP8 row codec and
  NVFP4 group-16 codec files present (`kernels/qsa/*`); the FP8/NVFP4 codecs need SM89+/SM100+
  replacements on Ampere.
- **Inferion:** none.

## 9. Hyper-connections (gated residual, 4 streams)

- **Strata:** staged HC read is active in production ("the hyper-connection read runs as
  staged ... checked bit for bit against the plain read on this card", VERIFIED: archived log);
  `STRATA_HC_UPMIX=1` fuses up-projection+mix (SM86 default, VERIFIED: `nv_defaults.cpp:69`;
  read at `prefill.cpp:989`); `STRATA_HC_Q8=1` auto-arms for Q8_0-carrying GGUF files
  (VERIFIED: `native_dense.cpp:692-700`; production log shows it active). The SM90-only
  cluster-based `gr_norm_down_kernel` issue from the compatibility matrix does not block this
  path on SM86 because the staged read is the selected implementation here.
- **qwengine:** `kernels/gr/gr.cu` uses `__cluster_dims__(4,1,1)` (line 190) and FP8 E4M3
  decode (lines 151-153) — SM90+/SM89+ respectively; needs global-memory reduction and
  software FP8 decode on Ampere (VERIFIED).
- **Inferion:** none.

## 10. RMSNorm / output head

- **Strata:** production log shows "experimental native Q6_K head, 417177600 bytes" — the
  output head runs as a native quantized kernel (VERIFIED: archived log). Vocab 248320 ×
  stream-hidden 8192 is the largest single projection; it is inside the wait-for-rings span.
- **qwengine:** `kernels/head/` — argmax, embed gather, sampling, speculative round, all
  graph-capturable; BF16/FP32 only (VERIFIED).
- **Inferion:** output_head workload recorded in `model_workloads.h` (skipped in quick
  profiles); no kernel.
## 11. MTP drafting and speculative verification

- **Strata:** MTP sidecar loaded via `--mtp DIR`; production log: "draft layer loaded
  (native IQ4_NL/IQ4_NL), 536 MiB of VRAM", "1.724 ms/round drafting (3092 rounds)"
  (VERIFIED: archived log). Verification is the CUDA-graphed window with per-layer doorbells;
  `STRATA_VERIFY_DEVICE_HITS=1` moves hit planning on-device (VERIFIED: log line 2 and
  `verify.cpp:1527-1534`). Suffix drafter v5 fused 2-session decode in the pinned commit.
- **qwengine:** MTP bridge + two autoregressive draft steps inside the same per-width graph
  (VERIFIED: `step_graph.h` header); DFlash2 with Qwen4 geometry native (16Q/2KV/2048).
- **Inferion:** artifact preparation and sweep infrastructure only (`prepare-mtp-artifact.ps1`,
  `tests/unit/test_mtp_integration.py`).

## 12. CUDA Graphs

- **Strata:** verify windows are captured graphs launched per round with doorbell synchronization
  (VERIFIED: `verify.cpp` run loops; "window up to 3 tokens, 41.5 MiB of device buffers" in
  the log). `STRATA_VERIFY_ASYNC_LAUNCH` exists for Windows Strix Halo only.
- **qwengine:** one graph per width T=1..8 with topology signatures preventing executable
  reuse across incompatible topologies (VERIFIED: `core/decode_graph.h`).
- **Inferion:** none.
- **HYPOTHESIS H-A12-1:** Graph launch overhead is small relative to the 7.8 ms window; the
  win would come from removing inter-layer host participation, which the doorbell design
  already minimizes. Profiling must quantify before any change.

## 13. Persistent kernels / streams / synchronization

- **Strata:** multiple streams (compute `cs_`, copy `copy_`, PLE copy stream under
  `STRATA_PLE_COPY_STREAM`), mapped-memory doorbells (`h_seq_`, `h_flagA_`), WDDM flush via
  periodic `cudaStreamQuery` every 2 ms inside spin waits (VERIFIED: `verify.cpp:6267-6284,
  6897-6909`). No persistent-kernel decode found in the pinned tree for this path.
- **qwengine:** PDL (`griddepcontrol`) for inter-kernel overlap — SM90+ only; on Ampere these
  become no-ops (VERIFIED: `common/pdl.cuh`; compatibility matrix).
- **Inferion:** default-stream lab kernels.

## 14. Memory allocation and expert residency

- **Strata:** pinned host arena (`cudaHostRegister PORTABLE`, large pages refused on this
  system — VERIFIED: archived log), VRAM expert cache sized by free VRAM minus WDDM reserve
  (1280 MiB kept on Windows, `STRATA_WDDM_VRAM_FLOOR`), RAM/file tiers with prefetch counters.
- **qwengine:** arena + device-mapped host memory for PLE staging (VERIFIED: `core/arena.h`,
  `core/host_memory.h` includes in `step_graph.h`).
- **Inferion:** none.

## 15. Prefill and PCIe transfers

- **Strata:** fused K-quant prompt kernels active ("32 of 40 layers on the fused kernels and 8
  on the int8 kernels", VERIFIED: archived log); CPU prefill share armed
  (`STRATA_PREFILL_CPU_SHARE_NT=32` in the SM86 table; production log shows the share ON with
  3072-token chunk limit); PCIe probe 26.8 GB/s measured at startup; `pcie_frac` forced to 0
  by on-device hit planning.
- **qwengine:** prefill inside its own graphs; NVFP4 w4a4 prefill is Blackwell-only.
- **Inferion:** none. Prefill measured at 1511–1572 tok/s in archived logs — not the target
  problem (decode is).

## Summary of cross-cutting findings

1. **(VERIFIED)** The production engine is a complete, SM86-tuned system: IL MMVQ tables,
   fused expert paths, staged HC read, on-device hit planning, native Q6_K head. Optimization
   must start from measurement of what actually dominates the window, not from adding kernels.
2. **(VERIFIED)** qwengine's value is architectural: per-width full-step graphs, DFlash2 with
   native Qwen4 geometry, PDL-based overlap, bitmap QSA selection. Its kernels are not
   SM86-compilable as-is (arch gate + 3 instruction families).
3. **(VERIFIED)** Inferion's own kernels remain research artifacts; none is on the production
   path. The nearest-term original contribution is validation infrastructure and ablation,
   not kernel replacement.
4. **(HYPOTHESIS)** The dominant cost is inside the verify window (GPU expert + dense compute
   plus per-layer doorbell cadence), consistent with wait-for-rings ≈ 7.85 ms/round vs
   pool 0.27 ms/round in every archived run. Phase 5D/5E must decompose it before any
   candidate is ranked final.