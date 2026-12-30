# Qwengine Integration Candidate Inventory — Phase 5C

**Status:** Static source audit. VERIFIED where a file/symbol citation is given; HYPOTHESIS
marked. No GPU execution; no throughput projections.
**Pin:** qwengine `93bb63a8dc88311b7d2fa682ee0d9b8169db8065` (main), Apache-2.0, derived from
fngine / ingine / Cinference / NInfer (all Apache-2.0; VERIFIED: `qwengine/NOTICE`).
**Mandate:** do not dismiss qwengine for targeting SM120a. Classify every candidate as
Blackwell-only, architecture-independent, Ampere-adaptable, or future RTX 5060 Ti reuse.

## Classification summary

| # | Candidate | Path | Class | Ampere effort | Value |
|---|---|---|---|---|---|
| Q1 | Per-width full-step CUDA graphs | `src/core/decode_graph.{h,cpp}`, `src/model/step_graph.{h,cpp}` | Architecture-independent design | Medium (design adoption, not code) | High — removes per-round host participation |
| Q2 | MoE decode kernel structure (route→up→down pipeline) | `src/kernels/moe/moe_decode.cu`, `moe.h` | Algorithm portable; weight format Blackwell-bound | High (NVFP4→software decode or GGML formats) | Medium — Strata already has fused expert path |
| Q3 | DFlash2 with native Qwen4 geometry | `src/kernels/dflash/dflash.{h,cu}` | Mostly portable; one FP8 supplement kernel SM89+ | Medium | Medium — Strata MTP already active; DFlash2 is an alternative drafter |
| Q4 | Head kernels (argmax/sampling/spec-round/MTP-round) | `src/kernels/head/*` | Architecture-independent (BF16/FP32 only, VERIFIED: no mma/fp8/e2m1 in `sampling_device.cuh`) | Low | Medium — graph-capturable, deterministic design patterns |
| Q5 | QSA bitmap top-k selection | `src/kernels/qsa/indexer.cu:326-521` | Algorithm portable; block scoring uses BF16 MMA (SM80+ OK) | Medium | Medium — alternative to Strata block_scores path |
| Q6 | PDL overlap pattern | `src/kernels/common/pdl.cuh` | **Blackwell/Hopper-only** (`griddepcontrol`, VERIFIED line 38-40) | Stub-only on Ampere | Low for SM86; relevant for RTX 5060 Ti |
| Q7 | NVFP4 hardware decode + MMA | `common/mma.cuh:107-114`, `linear/quantize.cu:59` | **Blackwell-only** (`cvt.rn.bf16x2.e2m1x2`, `mma...e2m1...ue4m3`) | Not portable; software alternative exists in Strata w4a8 | None for SM86; direct reuse on RTX 5060 Ti |
| Q8 | GR cluster kernel | `src/kernels/gr/gr.cu:190` (`__cluster_dims__(4,1,1)`) + FP8 E4M3 (lines 151-153) | **SM90+/SM89+** | High (global-memory reduction + software FP8) | Low — Strata staged HC read already active and verified on this card |
| Q9 | BF16 MMA helper set (m16n8k16 f32-accum) | `common/mma.cuh:37-46` | **Architecture-independent** (SM80+ instruction, VERIFIED) | Low | Medium — building block for any original Inferion TC kernel |
| Q10 | Score/id total-order key | `common/score_id_order.cuh` | Architecture-independent (pure integer/FP logic) | Low | Low-Medium — deterministic tie-break pattern for routing/selection |
## Detailed candidate proposals

### Q1 — Per-width full-step CUDA graphs (design adoption)

- **What it is (VERIFIED):** one captured graph per window width T=1..8 covering input refresh,
  embedding, all 40 layers, final mixer + lm_head, sampling/acceptance, GDN/PLE folds and the
  MTP bridge (`step_graph.h` header). Topology signatures prevent executable reuse across
  incompatible captures (`decode_graph.h`). PLE rows staged in device-mapped host memory before
  launch; zero host launches inside a step.
- **Why relevant:** Inferion's reference run spends ~7.85 ms/round in wait-for-rings with the
  host spin waiting on per-layer doorbells. qwengine's design removes per-layer host
  participation entirely for fully resident models. The Inferion run is NOT fully resident
  (9622/10240 slots + MTP), which is exactly why Strata keeps doorbells — the two designs solve
  different residency problems.
- **Integration proposal:** do not copy code. Adopt as the target architecture for a future
  "fully-resident decode" experiment: shrink the expert working set (or raise cache) until the
  all-resident zero-doorbell graph Strata already supports (`STRATA_VERIFY_ALL_RESIDENT`,
  `verify.cpp:1494-1506,1558-1560`) engages, then compare. Strata prints
  "(100% VRAM resident: zero-doorbell graph)" when it does — absent from all archived logs.
- **Dependencies:** none for the experiment definition; engine flag only.
- **Compatibility:** Strata's all-resident path requires every layer's every expert resident;
  current profile leaves ~618 pairs off-GPU (no-MTP log). MTP adds 536 MiB, reducing cache.
- **Effort:** Low (experiment), High (if code adoption were attempted — not proposed).
- **Validation plan:** token-identity check vs doorbell path at equal residency; wait-for-rings
  delta; VRAM accounting.
- **Measurement plan:** A/B with identical prompt/tokens; record wait-for-rings, pool, decode
  tok/s. Uses `scripts/profiling/run-ablation.ps1` infrastructure.
- **Licensing:** design knowledge only; no code transfer; attribution already in
  `docs/provenance.json`.

### Q2 — MoE decode pipeline structure

- **What it is (VERIFIED):** `moe_route_decode` (warp/token softmax top-8 over 257 logits),
  `moe_up_decode` (gate/up + SwiGLU, 4 warps × strided 128-col chunks), `moe_down_combine_decode`
  (4 experts in flight, weighted sum + shared + 4-stream GR write). Deterministic, graph-
  capturable. Weights are NVFP4 `[256][1024][1024]` + scales (`moe.h:32-41`).
- **Blackwell binding (VERIFIED):** the weight format and `Nvfp4Experts` contract require E2M1
  hardware decode for speed; on Ampere this becomes a software decode or a different format.
- **Comparison with production:** Strata's mode-8 grouped experts + GU_SWIGLU fusion already
  implement the same mathematical pipeline with IQ4_XS/Q4_K GGML formats and is measured in
  the reference run. qwengine adds nothing structurally that Strata lacks; its value is the
  clean deterministic workspace layout as a reference for future Inferion kernels.
- **Integration proposal:** REFERENCE_ONLY. If an original Inferion grouped-expert kernel is
  ever written (Phase 6 candidate), mirror qwengine's workspace decomposition and determinism
  rules, preserving Apache-2.0 attribution for any adapted code.
- **Effort if pursued:** High. **Validation:** parity vs Strata expert output on identical
  inputs (needs a harness that does not exist yet). **Licensing:** Apache-2.0 compatible;
  preserve Cinference/ingine origin headers when adapting.

### Q3 — DFlash2 drafter with native Qwen4 geometry

- **What it is (VERIFIED):** `dflash.h` constants match Qwen4-35B-A3B (16Q/2KV/HD128/rank256/
  N2560 per the PR analysis §2.3); all launchers graph-capturable; BF16/FP32 FMA arithmetic.
  One exception: `dflash_score_supplement_fp8_kernel` uses `__nv_fp8x2_e4m3` (lines 803-805),
  an SM89+ type — on SM86 it needs software FP8 decode or exclusion of the supplement path.
### Q4 — Head kernel family

- **What it is (VERIFIED):** embedding gather (zero-copy host-mapped table allowed), FP32-logit
  argmax, temperature sampling with counter RNG, single-request chain speculative verification
  over `[k+1][248320]` logits, MTP round transition. No MMA/FP8/E2M1 usage in the sampling or
  round kernels (VERIFIED by grep). All graph-capturable with device-memory dynamic values.
- **Integration proposal:** REFERENCE_ONLY for now. The speculative_round design (chain
  verification without trees/batch) matches Inferion's single-request benchmark shape and is a
  clean reference if an original Inferion verify kernel is ever written.
- **Effort:** Low to adapt patterns; none required this phase. **Licensing:** Apache-2.0;
  Cinference origin headers must be preserved on any adaptation.

### Q5 — QSA bitmap top-k selection

- **What it is (VERIFIED):** `indexer.cu` scores blocks with BF16 MMA (`mma.sync m16n8k16`,
  SM80+ — Ampere-compatible), then selects exact top-512 blocks via a 2048-word block bitmap
  with exclusive-scan ascending emission (lines 326-521), ties to lower block id via the
  score/id total-order key.
- **Comparison:** Strata's QSA path uses `block_scores` + selection kernels with the QSA_ROWS
  register optimization; both target the same top-512-of-N problem. qwengine's bitmap emission
  is a deterministic alternative worth benchmarking only if Strata's selection shows up in a
  profile as significant (it is inside wait-for-rings; Phase 5D will tell).
- **Integration proposal:** HYPOTHESIS — candidate for an original Inferion selection kernel
  if profiling implicates QSA scoring/selection. BF16 MMA is SM80+-safe; no Blackwell dependency
  in the selection logic itself.
- **Effort:** Medium. **Validation:** bitwise selection-set equality vs Strata on identical
  scores. **Licensing:** Apache-2.0 + Cinference attribution on adaptation.

### Q6/Q7/Q8 — Blackwell-only or SM89+/SM90+ components (do not port to SM86)

- **Q6 PDL** (`pdl.cuh:38-40`): `griddepcontrol.launch_dependents/.wait` — Hopper+ only. On
  Ampere these are no-op stubs (compatibility matrix §11 pattern). Relevant only if Inferion
  ever targets SM90+ or the RTX 5060 Ti (SM120).
- **Q7 NVFP4 hardware path** (`mma.cuh:107-114` `m16n8k64...e2m1...ue4m3`;
  `quantize.cu:59` `cvt.rn.bf16x2.e2m1x2`): SM100+/SM120a. **Direct-reuse candidate for the
  RTX 5060 Ti** (SM120) in the future heterogeneous phase — with the caveat that qwengine's
  build gate accepts only `120a` and the 5060 Ti is SM120 (not necessarily 120a); the gate and
  any `120a`-specific scheduling must be re-verified for the actual device before reuse.
- **Q8 GR cluster kernel** (`gr.cu:190`): thread-block clusters are SM90+; FP8 E4M3 decode is
  SM89+. Strata's staged HC read (active, bit-checked on this card per the production log) is
  the better Ampere answer today. No action.

### Q9 — BF16 MMA helpers (the one directly reusable code candidate)

- **What it is (VERIFIED):** `mma.cuh:37-46` wraps `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
  — an SM80+ instruction, fully available on SM86. Header carries Cinference modification
  attribution.
- **Integration proposal:** if Phase 6 produces an original Inferion tensor-core kernel (e.g.
  INT8/BF16 verify-window GEMM), this helper pattern can be adapted with attribution preserved
  and recorded in `docs/provenance.json`. Until then: REFERENCE_ONLY.
- **Licensing:** Apache-2.0; preserve the Cinference origin comment line when adapting.

### Q10/Q11 — Small utility patterns

- `score_id_order.cuh`: total-order (score, id) key with canonical zero — deterministic
  tie-break pattern for router top-k and block selection. Pure host/device logic, portable.
- `l2.cuh`: L2 eviction hints (`Evict::first` for weights); the PDL-fenced variant is
  Ampere-irrelevant. Portable concept via cache-streaming loads where available.
- Both REFERENCE_ONLY; adapt-with-attribution if used.

### Q12 — Recurrent-depth looping (future quality experiment)

- **What it is (VERIFIED):** commit `3caa7bc` "native CUDA-graphed recurrent-depth looping with
  multi-pass GDN/QSA and DFlash2/MTP"; `loop_ops.h` kernels are BF16/FP32, 100% graph-capturable.
- **Relevance:** this is a model-quality/depth mechanism (Open-Channel v4 HC workspace), not a
  throughput optimization. It informs the future heterogeneous/quality phases only.
  HYPOTHESIS — could trade compute for parameter efficiency; no speed claim.

### Q13/Q14 — Embedding gather and PLE codec

- Zero-copy host-mapped embedding gather: Strata already runs "token embedding IQ4_NL in mapped
  host memory" (production log) — no gap to fill.
- PLE FP8 codec: SM89+ types; Strata's IQ4_NL direct-I/O PLE is active and probed at 154k
  rows/s. No Ampere action.

## Licensing requirements for any future adaptation

1. qwengine is Apache-2.0 (compatible with Inferion's proposed license). VERIFIED: `LICENSE`.
2. Files adapted from Cinference/ingine/fngine/NInfer carry origin headers (e.g.
   `score_id_order.cuh:1`, `decode_graph.h:1-3`, `speculative_round.cu:1-2`). These headers and
   the Apache-2.0 text must be preserved verbatim in any adapted file.
3. Every adaptation must be recorded in `docs/provenance.json` with upstream path, pin,
   author attribution and local modifications, per AGENTS.md §7-8.
4. No qwengine code is currently copied into Inferion. This inventory keeps that true.

## Bottom line

The highest-value qwengine contribution to the 300 tok/s goal is **architectural, not kernel
level**: the fully-resident per-width graph design (Q1) defines the experiment that would test
whether removing doorbell participation matters at Inferion's residency level, and the BF16 MMA
helper pattern (Q9) is the only code directly reusable on Ampere. Everything else is either
Blackwell-bound (Q6/Q7/Q8), already solved in the production engine (Q2), or a future-phase
reference (Q3/Q5/Q12).
- **Relation to current stack:** the production run uses Strata MTP (IQ4_NL sidecar, 1.724
  ms/round drafting, 82.5% acceptance). DFlash2 is a different drafter family; Strata's own
  DFlash2 support exists but was geometry-locked before commit `9119a1588` generalized it.
- **Integration proposal:** HYPOTHESIS — a DFlash2-vs-MTP draft-quality comparison could raise
  tokens/round beyond 2.65. Prerequisite: Strata's generalized DFlash2 path validated on this
  model first (upstream-side work, not qwengine code). qwengine kernels themselves are not
  imported; the geometry constants and tap plan are the reusable knowledge.
- **Effort:** Medium (experiment via Strata flags) / High (kernel port). **Validation:** draft
  acceptance rate + tokens/round + token identity. **Licensing:** constants/knowledge only.
| Q11 | L2 eviction-policy helpers | `common/l2.cuh` | Portable except PDL-fenced variant comment | Low | Low |
| Q12 | Recurrent-depth looping (multi-pass GDN/QSA) | `src/kernels/loop/*`, commit `3caa7bc` | BF16/FP32, graph-capturable (VERIFIED: `loop_ops.h` header) | Medium | Hypothesis only — quality/depth experiment, not a speed candidate |
| Q13 | Zero-copy host-mapped embedding gather | `src/kernels/head/embed_gather.cu`, `head.h` | Architecture-independent | Low | Low — Strata already maps token embedding in host memory |
| Q14 | PLE FP8 row codec + mixer | `src/kernels/ple/ple.cu` | FP8 E4M3 types SM89+ (VERIFIED lines 50-52,105-106); algorithm portable | Medium (software FP8 decode) | Low — Strata PLE path active with IQ4_NL direct I/O |