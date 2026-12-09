# Phase 5 Maintainer Execution Guide

**Audience:** the project maintainer, after stopping the development agent and the Strata
inference backend. Every command below executes GPU workloads or profiler captures; none may be
run by the development agent while the inference backend is active (AGENTS.md §11).

## 0. Preflight (CPU-only, safe any time)

```powershell
# Detect profiling tools, record executable hash, check RAM/commit headroom.
.\scripts\profiling\detect-profiling-tools.ps1 -OutputJson benchmarks\results\profiling\tool-manifest.json
```

Expected output: JSON manifest listing Nsight Systems 2025.3.2, Nsight Compute 2025.3.0,
CUDA 13.0 nvcc, CUPTI `cupti64_2025.3.0.dll`, nvidia-smi driver info, WPR availability, and the
production executable SHA-256. No GPU workload is executed.

## 1. Environment variables (set once per session)

```powershell
$env:INFERION_MODEL_DIR = "<directory containing the two Qwen4-35B-A3B-UD-Q4_K_S GGUF shards>"
# Optional overrides (defaults resolve inside the repository):
# $env:INFERION_STRATA_EXE    = "<path to strata.exe>"
# $env:INFERION_ARTIFACT_DIR  = "<prepared artifact directory>"
# $env:INFERION_MTP_DIR       = "<MTP artifact directory>"
# $env:INFERION_PROMPT_IDS    = "<file with comma-separated prompt token ids>"
```

The default artifact/MTP/prompt-ids paths point at the repository's `build-recovery` layout;
override only if your layout differs. No private absolute path is ever committed.

## 2. GPU safety checks (manual, before any run)

```powershell
nvidia-smi   # confirm both GPUs idle (< 2048 MiB used each), no compute processes
Get-Content benchmarks\state.json   # review last recorded state
```

The profiling scripts refuse to start when GPU memory exceeds 2048 MiB on any device. Do not
override this. Monitor temperature/VRAM during runs; stop on instability (AGENTS.md §11).

## 3. Baseline runtime profile (R1 data collection)

```powershell
# Short capture for timeline analysis (recommended first):
.\scripts\profiling\run-baseline-profile.ps1 -Nsys -MaxNew 2048

# Full-length baseline without profiler overhead:
.\scripts\profiling\run-baseline-profile.ps1 -MaxNew 8192
```

Outputs under `benchmarks/results/profiling/<label>_<timestamp>/`:
- `engine.log` — full stdout+stderr (or nsys-wrapped log).
- `engine-metrics.json` — parsed metrics via `scripts/parse_engine_log.py`.
- `nsys-trace.nsys-rep` + `nsys-stats*.csv` (with `-Nsys`).
- `run-metadata.json` — exact command, git commits, exit code.

## 4. Engine-internal decomposition runs (no profiler)

```powershell
# Per-window-width GPU stage times:
$env:STRATA_VERIFY_PROFILE = "1"; $env:STRATA_SPEC_T_CYCLE = "1"
.\scripts\profiling\run-baseline-profile.ps1 -MaxNew 512
Remove-Item Env:STRATA_VERIFY_PROFILE, Env:STRATA_SPEC_T_CYCLE

# Doorbell cadence breadcrumbs (short run only):
$env:STRATA_VERIFY_TRACE = "1"
.\scripts\profiling\run-baseline-profile.ps1 -MaxNew 256
Remove-Item Env:STRATA_VERIFY_TRACE
```

These hooks are off by default and preserve numerical behavior; see
`docs/research/WAIT_FOR_RINGS_ANALYSIS.md` §3 for what each produces.

## 5. Targeted Nsight Compute (after step 3 identifies kernel names)

```powershell
.\scripts\profiling\run-ncu-profile.ps1 -MaxNew 64 -KernelRegex "<regex from nsys stats>" -LaunchCount 20
```

Kernel replay is slow; keep MaxNew small. Outputs: `ncu-report.ncu-rep`, `ncu-details.csv`.

## 6. Ablation matrix (R4/R5 quantification)

```powershell
# Tier 1 singles (decode critical path), 2 repetitions each:
.\scripts\profiling\run-ablation.ps1 -Tiers 1 -Repetitions 2 -Interleave

# Tier 2 (window structure):
.\scripts\profiling\run-ablation.ps1 -Tiers 2 -Repetitions 2 -Interleave

# Full-stack control (all 19 switches off):
.\scripts\profiling\run-ablation.ps1 -ExperimentId CTRL-sm86-perf-off -Repetitions 2
```

Each run produces `engine.log`, `engine-metrics.json` and the run directory listed in
`ablation-summary.json`. Record token identity against the reference for determinism-sensitive
switches (ADAPT_LAG, QFUSE) — see `docs/research/PR8149_ACTIVE_PATH_MATRIX.md` §4.

## 7. Result extraction and aggregation (CPU-only)

```powershell
.\scripts\profiling\extract-profile-results.ps1 -RunDir <run-dir> -OutputJson <run-dir>\report.json
python scripts\parse_engine_log.py <engine.log>   # individual log inspection
```

## 8. Numerical validation (Phase 5F, maintainer GPU)

The CPU-side fixture validation already passes in CI-style builds:

```powershell
# In an isolated build directory (never overwrite the production build):
.\build-phase5f\test_phase5f_fixtures.exe            # CPU-only, all fixtures
.\build-phase5f\kernel_lab_diagnostic.exe            # GPU sentinel diagnostic (maintainer)
.\build-recovery\mmvq-width-fix-v2\validate_strata_mmvq.exe --device 0   # MMVQ parity (maintainer)
```

The sentinel diagnostic answers the IQ4_XS/NVFP4 zero-error anomaly: if output rows still hold
-999.0 after launch, the kernel did not execute. Record results in `benchmarks/results/`.

## 9. Expert residency harness (Sprint 02B)

`scripts/experiments/sprint02b-manual-tests.ps1` builds and runs **one** explicitly selected
residency experiment against the production executable.

```powershell
# Dry run first: validates paths and prints the resolved command. No GPU workload.
.\scripts\experiments\sprint02b-manual-tests.ps1 -Experiment B2-Matching

# Actual run (requires -Execute; preflight then enforces RAM/commit/GPU safety).
.\scripts\experiments\sprint02b-manual-tests.ps1 -Experiment B2-Matching -Execute
```

Experiments: `A-Control`, `B1-Matching`, `B2-Matching`, `Smoke`, `ZeroDoorbell`,
`GraphControl`, `GraphResident`, `LongCoding8192`, `Custom`. Overridable:
`-MaxContext`, `-MaxNew`, `-ExpertCache`, `-VramReserveMib`, `-Label`, `-ResultsDir`.

Environment overrides for non-default paths: `INFERION_STRATA_EXE`, `INFERION_ARTIFACT_DIR`,
`INFERION_MTP_DIR`, `INFERION_PROMPT_IDS`, `INFERION_RESULTS_DIR`, `INFERION_PLE_GGUF`,
`INFERION_MODEL_DIR`. No private absolute path is hardcoded.

Rules the harness enforces:
- `--ple-gguf` is mandatory. Without it the engine silently skips layer 1's PLE and changes
  every number downstream.
- It never sets `STRATA_*` variables, so baseline conditions are preserved.
- It never terminates a process and never chains experiments.
- The VRAM reserve is only changed when `-VramReserveMib` is passed explicitly.

### VRAM reserve: what actually works

Verified 2026-12-09:

- `STRATA_WDDM_VRAM_FLOOR=1024` did **not** reduce the actual reserve. The run still logged
  `keeping 1280 MiB VRAM reserve` and reserved 1280 MiB. The variable is a **floor** on the
  engine's own policy, not a setter.
- `--vram-reserve-mib N` **does** override the default policy; the engine says so in the same
  log line. Only use it deliberately, and label the run as a non-default configuration.

Do not reduce the WDDM reserve preemptively.

## 10. After completion

- Commit any new result JSONs (aggregate metrics only; no raw logs with private paths).
- Update `benchmarks/state.json` with the latest run directory and findings.
- Restart the development backend and Strata; the agent will inspect
  `benchmarks/results/profiling/` and continue from the recorded state.

## What NOT to do

- Do not run any script above while the development inference backend is active.
- Do not modify GPU clocks, voltage or power limits.
- Do not overwrite `build-recovery/qwen4-gguf-v19.50/strata-qwen4-gguf/strata.exe` or the
  prepared model artifacts.
- Do not commit raw engine logs containing private filesystem paths; preserve aggregated metrics
  and configuration metadata only.
- Do not disable the WDDM reserve wholesale; it exists to stop the driver paging expert memory
  to host RAM, and paging would negate any measurement.