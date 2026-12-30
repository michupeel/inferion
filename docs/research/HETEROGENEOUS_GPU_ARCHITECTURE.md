# Heterogeneous GPU Architecture Comparison — RTX 3090 + RTX 5060 Ti

**Status:** planning document (Phase 5 / future Phase 8). No multi-GPU implementation exists
or is proposed for this phase. The primary target remains **300 tok/s on a single RTX 3090**.
All claims below are static-analysis findings (VERIFIED where cited) or HYPOTHESIS.

## Hardware facts (VERIFIED)

| Component | RTX 3090 | RTX 5060 Ti |
|---|---|---|
| Architecture | SM86 (Ampere GA102) | SM120 (Blackwell) |
| Memory | 24 GiB GDDR6X, 936 GB/s | 16 GiB GDDR7 |
| Role today | Production inference (all verified results) | Idle; never benchmarked end-to-end |
| PCIe | Gen4 x16 (probe measured 26.8 GB/s H2D on this workstation) | Same link class; topology unmeasured |

Key constraint (VERIFIED from the reference run): the model's expert working set plus MTP
sidecar already consumes ~17 GiB of the 3090's 24 GiB, leaving 9622/10240 expert pairs
resident. Any heterogeneous scheme must account for this near-saturation.

## Candidate approaches

### H1 — Dedicated MTP drafting on the 5060 Ti

- **Idea:** move the MTP draft layer (536 MiB VRAM, 1.724 ms/round drafting) to the second GPU
  so the 3090 spends zero time drafting and the draft→verify handoff overlaps verification.
- **Evidence it could help (HYPOTHESIS):** drafting is ~17% of round time in the reference run;
  if fully overlapped with verify, up to that fraction could be recovered. Strata's MTP runs on
  its own stream already (`generate.cpp` mtp timing), so partial overlap may exist today —
  profiling must quantify actual serialization before building anything.
- **Costs/risks:** draft tokens must cross PCIe each round (small: a few KB per window); the
  5060 Ti must hold the draft layer + its own KV/state; Strata currently opens one GPU for the
  Qwen4 path (VERIFIED: `UPSTREAM_FIRST_INFERENCE.md` reuse boundaries — "q4lite opens one GPU").
  Engine support for split drafting does not exist in the pinned tree.
- **Experiment to decide:** measure MTP drafting serialization with Nsight Systems on the single
  GPU first (Phase 5D). If drafting is already overlapped, H1 is dead. If serial, prototype by
  running two engine processes (one draft-only on GPU 1) — a research spike, not a product.

### H2 — Remote expert execution (offload non-resident experts to the 5060 Ti)

- **Idea:** the ~618 non-resident expert pairs (no-MTP log) compute on the 5060 Ti instead of
  PCIe streaming from host RAM, turning a 26.8 GB/s host link into a GPU-to-GPU transfer or
  eliminating the transfer when weights live on the second card.
- **Evidence (VERIFIED context):** Strata's expert tiering already streams missing experts over
  PCIe at ~26.8 GB/s with prefetch counters; the adaptive tier swaps 964 experts per long run.
  The bottleneck is host→device bandwidth, which a second GPU with its own copy of hot experts
  could bypass — but only if the 5060 Ti holds them (16 GiB is small).
- **Risks:** GPU-to-GPU without P2P still traverses PCIe/root complex; consistency of expert
  weights across two devices; rounding differences between SM86 and SM120 kernels would change
  output bits (the engine already warns CPU vs GPU cache rounding differs — same class of issue).
- **Experiment to decide:** measure current expert-miss latency contribution inside
  wait-for-rings (Phase 5E trace). If misses are ~0.06/layer/round as logged, H2 addresses a
  negligible path and should be dropped.

### H3 — Expert residency expansion via tiered cache across GPUs

- **Idea:** treat the 5060 Ti's 16 GiB as an extension of the expert cache so more of the 10240
  pairs stay resident, approaching the all-resident zero-doorbell graph Strata already supports.
- **Evidence (VERIFIED):** Strata prints "(100% VRAM resident: zero-doorbell graph)" when every
  layer's experts are resident (`verify.cpp:1558-1560`); absent from all archived logs. The
  qwengine analysis (Q1) shows the architectural value of removing doorbell participation.
- **Risks:** same rounding/consistency concerns as H2; Strata's cache is single-device by
### H4 — Layer splitting across GPUs

- **Idea:** split the 40 layers between 3090 and 5060 Ti (Strata's `engine/src/split` does this
  for a different model family over PCIe without P2P; VERIFIED: ~100 tok/s per stream on dual
  V100 in upstream docs).
- **Assessment:** pipeline bubbles dominate at decode batch 1; the 3090 would idle while the
  5060 Ti runs its layers and vice versa unless micro-batched, which single-stream coding
  workloads cannot. Upstream multi-GPU results are for throughput-oriented serving, not this
  target. **Low priority.**

### H5 — Blackwell-native kernels from qwengine on the 5060 Ti

- **Idea:** run qwengine's SM120-targeted kernels (NVFP4 MMA, PDL overlap) on the 5060 Ti for
  the parts of the model it handles.
- **Constraints (VERIFIED):** qwengine's build gate accepts only `CMAKE_CUDA_ARCHITECTURES=120a`
  and refuses everything else; whether the RTX 5060 Ti is programmatically `120a` or plain `120`
  must be checked against CUDA 13 device properties before any reuse. qwengine also requires its
  safetensors NVFP4 weight format, which the Inferion GGUF path does not produce.
- **Assessment:** attractive only in a future where the 5060 Ti runs a full qwengine instance
  for some workload class. Not a 300-tok/s-on-3090 lever. **Future phase.**

### H6 — Communication overlap

- **Idea:** overlap any cross-GPU transfers (draft tokens, expert weights, activations) with
  compute using separate streams and events.
- **Assessment:** this is a prerequisite technique for H1-H3 rather than a standalone approach.
  Strata already uses multiple streams internally; the marginal work is engine-level scheduling
  that does not exist in the pinned tree. Defer until an experiment shows transfer time worth
  hiding.

## PCIe topology constraints (must measure before any implementation)

- Current H2D probe: 26.8 GB/s (VERIFIED from startup log). GPU-to-GPU bandwidth and whether
  the two cards share a root complex / PLX switch are **unknown** and must be measured
  (`nvidia-smi topo -m`, plus a pinned-memory copy benchmark) before choosing H1-H3.
- WDDM on Windows adds submission overhead and memory residency management; both effects are
  already visible in single-GPU logs (1280 MiB VRAM reserve, doorbell flush queries).

## Decision gate for future work

No heterogeneous experiment should start until ALL of the following are true:
1. Phase 5D/5E profiling shows a measurable cross-GPU-addressable cost inside wait-for-rings
   (drafting serialization, expert-miss latency, or doorbell cadence gaps).
2. The single-GPU ablation matrix has been executed and no switch-level win remains unexploited.
3. PCIe/GPU-to-GPU topology is measured and exceeds the per-round transfer requirement with
   margin.
4. A rounding/consistency plan exists for mixed-architecture expert execution (bit differences
   between SM86 and SM120 paths must be characterized, not assumed away).

Until then, the 300 tok/s objective is pursued exclusively on the RTX 3090 with the profiling
and ablation infrastructure prepared in this phase.
  construction; 16 GiB adds ~60% more resident capacity only if experts were evenly spread.
- **Experiment to decide:** first measure how much wait-for-rings shrinks when the all-resident
  graph IS engaged on the 3090 alone (e.g. smaller expert working set or reduced context). If
  the zero-doorbell graph yields little, cross-GPU residency will not either.