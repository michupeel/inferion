<#
.SYNOPSIS
Full expert residency experiment for Sprint 02B - Manual GPU Test Procedure.

.DESCRIPTION
Tests whether full expert residency (10240/10240 slots) enables the zero-doorbell
CUDA Graph and produces measurable improvement.

THIS SCRIPT PREPARES COMMANDS. It does NOT execute GPU workloads.
The maintainer must stop all inference backends before manual execution.
#>

Write-Host @"

================================================================================
SPRINT 02B: FULL EXPERT RESIDENCY EXPERIMENT
================================================================================
Write-Host @"
EXPERIMENT A COMMAND:
--------------------------------------------------------------------------------
# Existing production baseline with automatic cache sizing
`$env:STRATA_VERIFY_DEVICE_HITS = "1"
`$env:STRATA_SM86_PERF = "1"

& "D:\inferion\build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" `
    --pack "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\pack" `
    --native "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --native-dense-gguf "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --expert-profile "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\profile.bin" `
    --expert-cache auto `
    --ple-io direct `
    --spec 3 `
    --suffix-draft 0 `
    --prefill 256 `
    --tokens (Get-Content "D:\inferion\build-recovery\long-coding\prompt-ids.txt" -Raw).Trim() `
    --max-new 512 `
    --max-context 16384 `
    --gpu 0 `
    --greedy `
    --stop-eos `
    --mtp "D:\inferion\build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" `
    --draft mtp `
    *>&1 | Tee-Object -FilePath "D:\inferion\benchmarks\results\sprint02b-control-$(Get-Date -Format 'yyyy-MM-ddTHH-mm-ss').log"

EXPECTED LOG OUTPUT:
  - "expert cache 9508 slots" or similar (not 10240)
  - "doorbell graph" or no "zero-doorbell" mention
  - Decode: ~246 tok/s

MONITORING (run in separate window):
  nvidia-smi dmon -s mu -c 30

================================================================================
EXPERIMENT B: FULL RESIDENCY SMOKE TEST
================================================================================

FORCES full residency with reduced WDDM safety reserve.
Short 128-token generation to verify graph selection.

EXPERIMENT B COMMAND:
--------------------------------------------------------------------------------
# Force 10240 slots with reduced safety margin
`$env:STRATA_WDDM_VRAM_FLOOR = "0"      # Disable WDDM paging prevention
`$env:STRATA_VERIFY_DEVICE_HITS = "1"
`$env:STRATA_SM86_PERF = "1"

& "D:\inferion\build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" `
    --pack "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\pack" `
    --native "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --native-dense-gguf "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --expert-profile "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\profile.bin" `
    --expert-cache 10240 `
    --ple-io direct `
    --spec 3 `
    --suffix-draft 0 `
Write-Host @"

================================================================================
EXPERIMENT C: CONTROLLED COMPARISON (if B succeeds)
================================================================================

Compare doorbell vs all-resident with IDENTICAL configuration.
If B required context reduction, run matching control at same context.

NOTE: Adjust --max-context if Experiment B required reduction.
Both experiments MUST use same context for fair comparison.

EXPERIMENT C1: Doorbell graph baseline (matching context)
--------------------------------------------------------------------------------
`$env:STRATA_VERIFY_DEVICE_HITS = "1"
`$env:STRATA_SM86_PERF = "1"

& "D:\inferion\build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" `
    --pack "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\pack" `
    --native "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --native-dense-gguf "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --expert-profile "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\profile.bin" `
    --expert-cache auto `
    --ple-io direct `
    --spec 3 `
    --suffix-draft 0 `
    --prefill 256 `
    --tokens (Get-Content "D:\inferion\build-recovery\long-coding\prompt-ids.txt" -Raw).Trim() `
    --max-new 1024 `
    --max-context 12288 `
    --gpu 0 `
    --greedy `
    --stop-eos `
    --mtp "D:\inferion\build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" `
    --draft mtp `
    *>&1 | Tee-Object -FilePath "D:\inferion\benchmarks\results\sprint02b-compare-doorbell-$(Get-Date -Format 'yyyy-MM-ddTHH-mm-ss').log"

EXPERIMENT C2: All-resident graph (matching context)
--------------------------------------------------------------------------------
`$env:STRATA_WDDM_VRAM_FLOOR = "0"
`$env:STRATA_VERIFY_DEVICE_HITS = "1"
`$env:STRATA_SM86_PERF = "1"

& "D:\inferion\build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" `
    --pack "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\pack" `
    --native "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --native-dense-gguf "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --expert-profile "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\profile.bin" `
Write-Host @"

================================================================================
EXPERIMENT D: REPRESENTATIVE BENCHMARK (if C shows promise)
================================================================================

Full 8192-token coding benchmark with production configuration.
ONLY execute if Experiment C demonstrates measurable improvement.

NOTE: May require context reduction if full residency doesn't fit at 16384.

EXPERIMENT D COMMAND:
--------------------------------------------------------------------------------
`$env:STRATA_WDDM_VRAM_FLOOR = "0"
`$env:STRATA_VERIFY_DEVICE_HITS = "1"
`$env:STRATA_SM86_PERF = "1"

& "D:\inferion\build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" `
    --pack "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\pack" `
    --native "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --native-dense-gguf "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\trunk40.gguf" `
    --expert-profile "D:\inferion\build-recovery\model-cache\b6655e2d1da0d11e250f\profile.bin" `
    --expert-cache 10240 `
    --ple-io direct `
    --spec 3 `
    --suffix-draft 0 `
    --prefill 256 `
    --tokens (Get-Content "D:\inferion\build-recovery\long-coding\prompt-ids.txt" -Raw).Trim() `
    --max-new 8192 `
    --max-context 16384 `
    --gpu 0 `
    --greedy `
    --stop-eos `
    --mtp "D:\inferion\build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" `
    --draft mtp `
    *>&1 | Tee-Object -FilePath "D:\inferion\benchmarks\results\sprint02b-full-benchmark-$(Get-Date -Format 'yyyy-MM-ddTHH-mm-ss').log"
Write-Host @"

================================================================================
EXECUTION WORKFLOW
================================================================================

PREREQUISITES:
  1. Stop ALL inference backends (Cline, Strata, LM Studio, etc.)
  2. Verify GPU idle: nvidia-smi shows no compute processes
  3. Verify GPU memory free: nvidia-smi shows > 20 GiB free
  4. Close GPU-intensive applications (games, video editors, etc.)

EXECUTION ORDER:
  1. Experiment A (control) - establish current baseline
  2. Experiment B (smoke test) - verify full residency works
  3. IF B SUCCEEDS: Experiment C (comparison) - measure improvement
  4. IF C SHOWS GAIN: Experiment D (full benchmark) - representative data

DECISION POINTS:
  After B: If allocation fails or graph doesn't activate, STOP.
          Full residency cannot be achieved safely.
  
  After C: If no improvement or degradation, STOP.
          All-resident graph doesn't help this workload.
  
  After D: Collect results and compare against baseline.

LOG ANALYSIS COMMANDS:
  # Extract key metrics from any experiment log
  python scripts\parse_engine_log.py <log-file> --expected-tokens <max-new>
  
  # Check for all-resident graph activation
  Select-String -Path <log-file> -Pattern "zero-doorbell|all-resident"
  
  # Extract decode throughput
  Select-String -Path <log-file> -Pattern "tok/s|tokens per second"

CONFIGURATION CLEANUP:
  After each experiment, ensure environment is clean:
    Remove-Item Env:STRATA_WDDM_VRAM_FLOOR -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_VERIFY_DEVICE_HITS -ErrorAction SilentlyContinue
    Remove-Item Env:STRATA_SM86_PERF -ErrorAction SilentlyContinue

================================================================================
EXPECTED OUTCOMES
================================================================================

SCENARIO 1: Full residency fails (Experiment B fails)
  - Most likely if VRAM deficit cannot be covered
  - Result: Doorbell graph remains production baseline
  - Next: Investigate other optimization candidates

SCENARIO 2: Full residency works, no improvement (Experiment C neutral)
  - Graph activates but doesn't reduce latency
  - Result: Doorbell overhead is negligible for this workload
  - Next: Focus on other latency sources (MTP chain, verification)

SCENARIO 3: Full residency works, measurable improvement (Experiment C/D gain)
  - Zero-doorbell graph reduces per-round latency
  - Result: Production configuration change recommended
  - Next: Validate at scale, prepare production rollout

MEMORY SHORTFALL ANALYSIS:
  Current deficit: ~1.29 GiB
  Available reduction options:
    1. WDDM reserve: 1280 MiB -> 0 MiB (risky, may cause paging)
    2. Context: 16384 -> 12288 tokens (saves ~200-400 MiB)
    3. Post-cache: 192 MiB (minimal reduction possible)
  
  BEST CASE: WDDM reserve elimination covers deficit
  FALLBACK: WDDM + context reduction combined
  RISK: Paging would negate any optimization benefit

================================================================================
DELIVERABLE SUMMARY
================================================================================

This document provides:
  [OK] Exact PowerShell commands for 4 controlled experiments
  [OK] Monitoring commands for GPU and system safety
  [OK] Explicit abort conditions
  [OK] Log analysis commands
  [OK] Configuration cleanup procedures
  [OK] Decision points and expected outcomes

NOT PROVIDED:
  [X] Automatic GPU execution (maintainer must run manually)
  [X] New CUDA kernels (using existing production implementation)
  [X] Code changes (configuration-only experiments)

NEXT STEPS FOR MAINTAINER:
  1. Review memory budget analysis above
  2. Stop all inference backends
  3. Execute Experiment A to establish baseline
  4. Execute Experiment B to test feasibility
  5. Proceed to C/D only if B succeeds
  6. Collect results and evaluate against acceptance criteria

================================================================================
"@ -ForegroundColor Cyan

Remove-Item Env:STRATA_WDDM_VRAM_FLOOR -ErrorAction SilentlyContinue

COLLECT:
  python scripts\parse_engine_log.py <log-file> --expected-tokens 8192

================================================================================
MONITORING AND SAFETY
================================================================================

GPU MONITORING (run in separate window during all experiments):
  nvidia-smi dmon -s mu -c 60

WATCH FOR:
  - memory.used: should approach 22-23 GiB for full residency
  - memory.free: should not drop below 500 MiB
  - Shared GPU memory: MUST stay near 0 (indicates paging)
  - GPU temperature: should stay below 85C
  - Power draw: normal for inference (200-350W)

ABORT CONDITIONS (stop experiment immediately):
  [CRITICAL] CUDA out of memory allocation error
  [CRITICAL] Shared GPU memory > 100 MiB sustained for 10+ seconds
  [CRITICAL] Application crash, hang, or system instability
  [WARNING] GPU temperature > 85C for more than 30 seconds
  [WARNING] Throughput degradation > 20% below baseline
  [WARNING] Any unexpected error messages

"@ -ForegroundColor Yellow
    --expert-cache 10240 `
    --ple-io direct `
    --spec 3 `
    --suffix-draft 0 `
    --prefill 256 `
    --tokens (Get-Content "D:\inferion\build-recovery\long-coding\prompt-ids.txt" -Raw).Trim() `
    --max-new 1024 `
    --max-context 12288 `
    --gpu 0 `
    --greedy `
    --stop-eos `
    --mtp "D:\inferion\build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" `
    --draft mtp `
    *>&1 | Tee-Object -FilePath "D:\inferion\benchmarks\results\sprint02b-compare-resident-$(Get-Date -Format 'yyyy-MM-ddTHH-mm-ss').log"

Remove-Item Env:STRATA_WDDM_VRAM_FLOOR -ErrorAction SilentlyContinue

COLLECT METRICS:
  python scripts\parse_engine_log.py <log-file> --expected-tokens 1024

COMPARE:
  - Decode throughput (tok/s)
  - MTP acceptance rate
  - Tokens per round
  - MTP latency (ms/round)
  - Total execution time

"@ -ForegroundColor Cyan
    --prefill 256 `
    --tokens (Get-Content "D:\inferion\build-recovery\long-coding\prompt-ids.txt" -Raw).Trim() `
    --max-new 128 `
    --max-context 16384 `
    --gpu 0 `
    --greedy `
    --stop-eos `
    --mtp "D:\inferion\build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" `
    --draft mtp `
    *>&1 | Tee-Object -FilePath "D:\inferion\benchmarks\results\sprint02b-smoke-$(Get-Date -Format 'yyyy-MM-ddTHH-mm-ss').log"

# Clean up environment
Remove-Item Env:STRATA_WDDM_VRAM_FLOOR -ErrorAction SilentlyContinue

VERIFY IN LOG (success criteria):
  [OK] "expert cache 10240 slots" (not 9508)
  [OK] "100% VRAM resident: zero-doorbell graph"
  [OK] "all-resident graph selected"
  [FAIL] Any CUDA allocation error
  [FAIL] Shared GPU memory > 100 MiB sustained

ABORT CONDITIONS:
  - CUDA out of memory error
  - Application crash or hang
  - Sustained shared GPU memory increase (paging indicator)
  - GPU temperature > 85C

"@ -ForegroundColor Yellow

MEMORY BUDGET ANALYSIS:
  Total VRAM:                    24.0 GiB (RTX 3090)
  Free at startup:               18.74 GiB
  Expert arena total:            18.00 GiB (10240 slots)
  Current cache (auto):          16.71 GiB (9508 slots)
  Additional needed:             ~1.3 GiB for full residency
  
  WDDM Safety Reserve:           1280 MiB
  Post-cache allocation:         192 MiB
  MTP artifact:                  536 MiB
  
CONSTRAINT:
  Engine auto-policy reduced cache 9842 -> 9508 slots for VRAM safety.
  Full residency requires reducing safety margin or context size.

================================================================================
EXPERIMENT A: CONTROL (existing production configuration)
================================================================================

"@ -ForegroundColor Cyan