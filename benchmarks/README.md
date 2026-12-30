# Benchmark Methodology

## Hardware and Software Environment

### Verified Test Configuration

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA RTX 3090, 24 GiB GDDR6X, SM86 (Ampere) |
| CPU | AMD Ryzen 7 7700 |
| RAM | 64 GiB DDR5 |
| OS | Windows 11 |
| CUDA Toolkit | 13.0 |
| Compiler | MSVC 19.50 (Visual Studio 2019 BuildTools) |

**Note:** The second GPU (RTX 5060 Ti, SM120) has not participated in any verified full-model benchmarks. All results use only the RTX 3090.

### Engine and Model

| Component | Version/Identifier |
|-----------|-------------------|
| Backend | Integrated upstream Strata GGUF backend |
| Engine Version | 0.1.75.0 |
| Upstream Revision | `a653051aedbb93dd99473d8bbc6ad23461bb65f6` (Strata PR #8149 branch) |
| Model | Qwen4-35B-A3B |
| Quantization | Unsloth UD-Q4_K_S GGUF |
| Expert Storage | Native quantized experts |
| PLE I/O | Direct |
| MTP Artifact | IQ4_NL experts |

## Benchmark Categories

### Short Coding Benchmark

- **Prompt:** 84 tokens (Python asynchronous HTTP client implementation)
- **Maximum generation:** 1024 tokens
- **Configured context:** 2048 tokens
- **Purpose:** Rapid iteration on draft configuration parameters

### Long Coding Benchmark

- **Prompt:** 513 tokens (asynchronous Python task execution engine)
- **Maximum generation:** 8192 tokens
- **Configured context:** 16384 tokens
- **Purpose:** Sustained throughput measurement, draft acceptance stability

## Measurement Protocol

### Fresh Generated Tokens

All throughput measurements report **fresh generated tokens only**. Prompt processing (prefill) is measured separately and excluded from decode throughput calculations.

### EOS Handling

- **Interactive mode:** Uses `--stop-eos` for early termination at end-of-turn tokens (248044, 248046)
- **Benchmark mode:** Omits `--stop-eos` to run to the fixed `--max-new` length

When the engine stops at EOS, the output includes a `DONE` line with finish reason `stop`. Benchmark mode runs to length cap and reports finish reason `length`.

### Sampling Configuration

All benchmarks use **greedy sampling** (temperature=0) for deterministic, reproducible results.

### Context Allocation vs. Occupied Context

- **Configured context:** Maximum context window allocated by the engine
- **Occupied context:** Actual tokens processed (prompt + generated)

### Cache Configuration

- **Expert cache:** `auto` (engine-managed based on available VRAM)
- **PLE I/O:** `direct` (memory-mapped from disk)
- Expert cache coverage is reported as slots/total-pairs, but this is **not** a measured routing hit rate

### MTP vs. Suffix Speculation

The engine supports two speculation mechanisms:
1. **MTP (Multi-Token Prediction):** Native draft layer with learned predictions
2. **Suffix speculation:** N-gram based draft from recent context

Benchmarks report both separately. MTP activity is confirmed by `strata mtp:` lines in stderr and the `mtp` metrics line in stdout.

**Important:** Expert cache coverage (slots allocated) is distinct from measured routing hit rate. Do not conflate these metrics.

## Output Coherence Checks

Current validation status: **COHERENT_LONG_CODE_GENERATION_PASS**

- Decoded output excerpts inspected for repetitive degeneration
- Token ID files preserved for post-hoc analysis
- Different configurations generated different output sequences (expected with greedy sampling and different draft depths)

**Limitations:**
- Functional correctness of generated applications has NOT been established
- Full requested implementations were not completed (truncated at generation limit)
- No controlled identical-token replay or complete quality parity study performed

## Numerical Parity

Not yet validated for the integrated Strata backend. Future work should:
1. Compare greedy output with reference implementation (llama.cpp Q8_0)
2. Measure KL divergence on teacher-forced positions
3. Verify bit-exact parity between `--spec none` and `--spec auto` modes

## Resource Measurements

### Peak VRAM

Recorded via `nvidia-smi` before and after each run:
- Baseline (no MTP): ~17.7 GiB expert cache + model weights
- With MTP: +503 MiB for MTP artifact and buffers

**Note:** Current scripts do not measure peak VRAM during inference, only pre/post snapshots.

### System RAM and Commit

Recorded via `Win32_OperatingSystem`: available RAM before inference, commit charge during inference.

## Repetition and Aggregation

### Current Practice

- Short benchmark: Single run per configuration (for rapid iteration)
- Long benchmark: Multiple runs with different configurations
- No formal repetition protocol for statistical significance

### Future Protocol

For production benchmarks:
1. Minimum 3 repetitions per configuration
2. Report median, min, max, and standard deviation
3. Interleaved A/B testing to prevent thermal drift bias
4. Discard results under thermal throttling (>85°C)

## Recorded Result Files

| File | Workload | Notes |
|---|---|---|
| `results/consolidated_runs.json` | short-coding and long-coding (8192 tokens) | Machine-generated by `scripts/consolidate_benchmark_runs.py` |
| `results/qwen4_sm86_expert_residency_1024tok_2026-12-09.json` | 513-token prompt, 1024 generated tokens | Four single-run residency probes (A, B1, B2, B3) |
| `results/qwen4_sm86_native_mtp_v35_2026-12-29.json` | 513-token prompt, 1024 and 8192 generated tokens | December 29 native MTP checkpoint: short A/B plus spec 2–6 long-coding sweep |
| `results/sm86_*.json` | individual short/long runs | Preserved per-run records |

## 2026-12-29 Native MTP Checkpoint (Research Baseline)

Recorded in `results/qwen4_sm86_native_mtp_v35_2026-12-29.json` (every run
preserved individually). All runs: RTX 3090 SM86, GPU 0 only, greedy decoding,
suffix drafting disabled, automatic expert cache, default WDDM reserve policy
(1280 MiB), updated native IQ4_NL MTP from the December 28 Unsloth Dynamic
v3.5 revision (`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`). The workstation
display had been moved to the Ryzen integrated GPU before these runs; the
display change is **not** claimed as a cause of any measured difference.

### Short A/B probe (1024 tokens, context 4096)

| Run | Decode tok/s | Acceptance | Actual expert slots |
|---|---:|---:|---:|
| Old MTP, auto cache | 194.98 | 0.805 | 10001 |
| New MTP, auto cache | 195.02 | 0.898 | 10001 |
| Old MTP, requested cache 9666 | 204.80 | 0.791 | 9733 |
| Historical target artifact, old MTP, requested cache 9666 | 202.60 | 0.796 | 9733 |

The short-run throughput discrepancy relative to December 9 (B2 reached
244.07 tok/s) is **unresolved**; no root cause is claimed.

### Long-coding sweep (8192 tokens, context 16384)

| Spec | Decode tok/s | Acceptance | Tokens/round | Actual expert slots |
|---:|---:|---:|---:|---:|
| 2 | 227.06 | 0.963 | 1.96 | 9843 |
| 3 | 264.37 | 0.929 | 2.86 | 9842 |
| 4 | 285.67 | 0.880 | 3.64 | 9841 |
| 5 | 280.34 | 0.813 | 4.25 | 9840 |
| 6 | 296.50 | 0.787 | 4.93 | 9840 |

Confirmation runs: spec 6 → 290.40 tok/s, spec 4 → 277.19 tok/s,
spec 6 → 290.30 tok/s. Spec 6 three-run mean: **292.40 tok/s**, observed
range 290.30–296.50 tok/s.

**Current performance reference:** 296.50 tok/s maximum, 292.40 tok/s
three-run mean, under the configuration above. This supersedes the
historical 248.48 tok/s record (MTP K2 + suffix) by approximately 19.33%,
but the improvement is **not** attributable to the MTP update alone: the
wider verification window, the updated MTP artifact, the display move, and
run-to-run variance all changed together. The **300 tok/s target remains
unachieved**.

### Correctness and evidence classification

- Saved outputs were inspected CPU-only by detokenizing the recorded token
  ids: head and tail are coherent Python code on the requested task. This
  establishes coherence only; **functional correctness is NOT ESTABLISHED**
  (no generated program was executed).
- No run emitted an EOS token; all runs are length-capped.
- Old-MTP and new-MTP short runs produce different continuations despite the
  same target model, so draft acceptance does not by itself prove bit-exact
  greedy parity. **Numerical parity is NOT TESTED.**
- **Spec 7–8: static analysis only.** The production build used
  `STRATA_WINDOW_MAX_T=auto`, which resolves to 8 for CUDA, so the CLI cap
  for this harness configuration (`--suffix-draft 0`) is 8: `--spec 7` and
  `--spec 8` pass the cap check while `--spec 9` exits with an error. No
  runtime evidence exists for 7 or 8; the harness deliberately restricts
  `-Spec` to the measured range 2–6.
- Full expert residency (10240/10240 slots) and zero-doorbell graph
  performance remain **NOT TESTED**.

### Workload separation (do not merge)

The **8192-token long-coding baseline of 246.52 tok/s** (three runs: 247.56, 246.89, 248.23) is
the representative reference and is **not** replaced or superseded by the 2026-12-09 residency
probes. Those probes generate only 1024 tokens and belong to a separate, shorter workload.
Never compare the two directly or substitute one for the other.

Each 2026-12-09 residency run is a **single** execution with a **differing generated token
sequence**. The spread between them (235.29–244.07 tok/s) reflects context size, cache sizing and
sequence differences together; it is not a measured optimization delta and must not be quoted as
one. See `docs/research/SPRINT02_CANDIDATE_EVALUATION.md` §Corrections.

## Limitations of Current Results

1. **Single GPU:** All results use only RTX 3090. Multi-GPU performance untested.
2. **No functional validation:** Generated code not executed or tested for correctness.
3. **Truncated generations:** All long runs hit the 8192-token limit; full implementations not completed.
4. **No quality parity study:** Different configurations produce different outputs; no controlled comparison.
5. **Historical non-representative result:** A prior suffix-only experiment reached 307 tok/s after continuing beyond EOS into a repetitive sequence. This is preserved as research evidence but explicitly classified as **non-representative**. Do not advertise it as achieved Road to 300.
6. **Single-run residency probes:** The 2026-12-09 expert-residency runs have one repetition each and no interleaving, so they do not satisfy the future protocol above.
7. **Full expert residency NOT TESTED:** No archived run reached 10240/10240 slots with the default memory safeguards, and the zero-doorbell all-resident graph has never activated in any captured log.
8. **Unresolved short-run discrepancy:** The December 29 B2 short runs (194.98–204.80 tok/s) are materially below the December 9 B2 run (244.07 tok/s) under similar configurations. The root cause is unresolved and no cause is claimed.
9. **Spec 7–8 NOT TESTED:** Static analysis of the production CLI permits `--spec 7` and `--spec 8` (window cap 8 for the CUDA build), but no runtime run has exercised them. The manual harness restricts `-Spec` to 2–6.

## Future Benchmark Suites

Planned additions:
- Constrained executable programming tasks with unit tests
- Long-input code refactoring
- Agent-like multi-turn tasks
- Identical-token replay as a separate profiling diagnostic (never report as representative free generation throughput)

## Reproduction Instructions

### Prerequisites

1. Stop development backend and Strata inference engine
2. Ensure RTX 3090 is available (no other GPU workloads)
3. Verify model artifact exists in `build-recovery/model-cache/`
4. Verify MTP artifact exists (for MTP experiments)

### Recording Results

Results are saved to:
- `inference-results.json` (machine-specific, not committed)
- Raw logs in `build-recovery/manual-baseline/` and `build-recovery/long-coding/`

**Important:** Do not commit raw machine-specific inference results or logs containing private paths. Preserve only aggregated metrics and configuration metadata in public benchmark records.