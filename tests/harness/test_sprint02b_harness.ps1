<#
.SYNOPSIS
CPU-only regression tests for scripts/experiments/sprint02b-manual-tests.ps1.

.DESCRIPTION
Builds a throwaway fixture tree (fake strata.exe stub, empty artifact files,
prompt ids, PLE shard) under the system temp directory and drives the harness
through dry runs and -Execute runs against the stub. No GPU workload is ever
executed: the stub is a batch file that prints canned engine-like lines and
exits with a caller-controlled code.

Covers: native stderr handling on PowerShell 5.1 (success and failure),
-Spec propagation for 2..6, the default of 3, rejection of out-of-range
widths, metadata recording (spec, exit code, actual expert slots, provenance),
dry-run safety (no files written), and preservation of path preflight.

Requires Windows PowerShell 5.1 or later. Run from anywhere:

    powershell -NoProfile -ExecutionPolicy Bypass -File tests\harness\test_sprint02b_harness.ps1

Exit code 0 means every check passed.
#>

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$script:Pass = 0
$script:Fail = 0
$script:Failures = @()

function Assert-True {
    param([bool]$Condition, [string]$Name, [string]$Detail = '')
    if ($Condition) {
        $script:Pass++
        Write-Host "PASS  $Name" -ForegroundColor Green
    } else {
        $script:Fail++
        $script:Failures += $Name
        Write-Host "FAIL  $Name$(if ($Detail) { " -- $Detail" })" -ForegroundColor Red
    }
}

function Assert-Equal {
    param($Expected, $Actual, [string]$Name)
    Assert-True ($Expected -eq $Actual) $Name "expected [$Expected], got [$Actual]"
}

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$harness = Join-Path $repoRoot 'scripts\experiments\sprint02b-manual-tests.ps1'

# ---------------------------------------------------------------------------
# Fixture tree
# ---------------------------------------------------------------------------
$fixture = Join-Path ([System.IO.Path]::GetTempPath()) ("inferion-harness-test-" + [guid]::NewGuid().ToString('N'))
$artifactDir = Join-Path $fixture 'artifact'
$mtpDir = Join-Path $fixture 'mtp'
$resultsDir = Join-Path $fixture 'results'
New-Item -ItemType Directory -Path (Join-Path $artifactDir 'pack') -Force | Out-Null
New-Item -ItemType Directory -Path $mtpDir -Force | Out-Null
New-Item -ItemType Directory -Path $resultsDir -Force | Out-Null

# Empty stand-ins: preflight checks existence, not content.
New-Item -ItemType File -Path (Join-Path $artifactDir 'trunk40.gguf') -Force | Out-Null
New-Item -ItemType File -Path (Join-Path $artifactDir 'profile.bin') -Force | Out-Null
$pleShard = Join-Path $fixture 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf'
New-Item -ItemType File -Path $pleShard -Force | Out-Null
$promptIds = Join-Path $fixture 'prompt-ids.txt'
Set-Content -LiteralPath $promptIds -Value '248045,8678,198,24342' -Encoding ASCII

# Prepared manifests: the harness records only leaf names, sizes and hashes.
@'
{
  "schema": 1,
  "model": "Qwen4-35B-A3B",
  "strata_pin": "a653051aedbb93dd99473d8bbc6ad23461bb65f6",
  "id": "testartifact000000000001",
  "shards": [
    { "path": "C:\\fixture\\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf", "bytes": 22655508576, "header_sha256": "f92818d362ffc1a954089cbf852ef212b13d387d2f5cc2893962c7f992268317" },
    { "path": "C:\\fixture\\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf", "bytes": 11520258240, "header_sha256": "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad" }
  ]
}
'@ | Set-Content -LiteralPath (Join-Path $artifactDir 'prepared.json') -Encoding UTF8

@'
{
  "Timestamp": "2026-12-29T20:52:44.3807998+01:00",
  "SourceGGUF": "C:\\fixture\\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
  "OutputDir": "fixture\\mtp-iq4_nl",
  "ExpertsFormat": "iq4_nl",
  "TensorCount": 26,
  "GitRevision": "e6cd1f9976712a55f2e31679240ecefd074b9216",
  "Validated": true
}
'@ | Set-Content -LiteralPath (Join-Path $mtpDir 'prepared.json') -Encoding UTF8

# Stub engine: emits stdout, a stderr warning, and the auto-policy slot line
# the harness parses for actual_expert_slots. Exit code from FAKE_STRATA_EXIT.
$stub = Join-Path $fixture 'fake-engine.cmd'
@'
@echo off
echo strata generate: fake engine stdout line
echo strata generate: fake engine warning 1>&2
echo strata generate: expert cache auto: 19.02 GiB free, 1280 MiB reserved (+2 MiB for the draft head, +192 MiB for what is allocated after the cache) -^> 10001 slots
echo decode 1024 tokens in 5250.7 ms -^> 195.02 tok/s
exit /b %FAKE_STRATA_EXIT%
'@ | Set-Content -LiteralPath $stub -Encoding ASCII

# ---------------------------------------------------------------------------
# Environment redirection (restored in the finally block)
# ---------------------------------------------------------------------------
$envNames = @('INFERION_STRATA_EXE', 'INFERION_ARTIFACT_DIR', 'INFERION_MTP_DIR',
    'INFERION_PROMPT_IDS', 'INFERION_PLE_GGUF', 'INFERION_RESULTS_DIR', 'FAKE_STRATA_EXIT')
$savedEnv = @{}
foreach ($n in $envNames) { $savedEnv[$n] = [Environment]::GetEnvironmentVariable($n, 'Process') }

function Invoke-Harness {
    param([string[]]$HarnessArgs)
    # The child writes parameter-validation errors to stderr; with this
    # script's $ErrorActionPreference = 'Stop' those would terminate the
    # parent, so relax it for the child call only (same pattern as the
    # harness's own native-stderr fix).
    $prevEA = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & powershell -NoProfile -ExecutionPolicy Bypass -File $harness @HarnessArgs 2>&1 | Out-String
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEA
    }
    return @{ ExitCode = $code; Output = $output }
}

try {
    $env:INFERION_STRATA_EXE = $stub
    $env:INFERION_ARTIFACT_DIR = $artifactDir
    $env:INFERION_MTP_DIR = $mtpDir
    $env:INFERION_PROMPT_IDS = $promptIds
    $env:INFERION_PLE_GGUF = $pleShard
    $env:INFERION_RESULTS_DIR = $resultsDir
    $env:FAKE_STRATA_EXIT = '0'

    # --- Dry runs: Spec propagation and default ------------------------------
    $r = Invoke-Harness -HarnessArgs @('-Experiment', 'B2-Matching')
    Assert-Equal 0 $r.ExitCode 'dry run (default Spec) exits 0'
    Assert-True ($r.Output -match '--spec 3') 'dry run defaults to --spec 3' $r.Output
    Assert-True ($r.Output -match 'DRY RUN') 'dry run announces no GPU workload'

    foreach ($s in 2, 3, 4, 5, 6) {
        $r = Invoke-Harness -HarnessArgs @('-Experiment', 'B2-Matching', '-Spec', "$s")
        Assert-Equal 0 $r.ExitCode "dry run -Spec $s exits 0"
        Assert-True ($r.Output -match "--spec $s(?!\\d)") "dry run -Spec $s propagates --spec $s" $r.Output
    }

    # --- Out-of-range widths are rejected by parameter validation -----------
    foreach ($s in 1, 7) {
        $r = Invoke-Harness -HarnessArgs @('-Experiment', 'B2-Matching', '-Spec', "$s")
        Assert-True ($r.ExitCode -ne 0) "dry run -Spec $s is rejected"
        Assert-True ($r.Output -match 'Spec') "-Spec $s rejection names the parameter" $r.Output
    }

    # --- Dry runs write no log or metadata files -----------------------------
    Assert-Equal 0 @(Get-ChildItem -LiteralPath $resultsDir -File).Count 'dry runs write no result files'

    # --- Path preflight is preserved ----------------------------------------
    Remove-Item -LiteralPath (Join-Path $artifactDir 'profile.bin') -Force
    $r = Invoke-Harness -HarnessArgs @('-Experiment', 'B2-Matching')
    Assert-Equal 2 $r.ExitCode 'missing profile.bin fails preflight with exit 2'
    Assert-True ($r.Output -match 'PREFLIGHT ERROR') 'missing profile.bin reports PREFLIGHT ERROR'
    New-Item -ItemType File -Path (Join-Path $artifactDir 'profile.bin') -Force | Out-Null

    # --- Execute: native stderr with successful exit -------------------------
    $r = Invoke-Harness -HarnessArgs @('-Experiment', 'B2-Matching', '-Spec', '4', '-Execute', '-SkipGpuCheck', '-Label', 'stub-ok')
    Assert-Equal 0 $r.ExitCode 'execute with stub exit 0 succeeds despite stderr output'
    Assert-True ($r.Output -match 'Preflight: host memory') 'host memory preflight still runs with -SkipGpuCheck'
    Assert-True ($r.Output -match 'GPU check SKIPPED') '-SkipGpuCheck is announced, not silent'

    $log = Get-ChildItem -LiteralPath $resultsDir -Filter 'residency-stub-ok-*.log' | Select-Object -First 1
    Assert-True ($null -ne $log) 'execute writes a timestamped log'
    if ($log) {
        $logText = Get-Content -LiteralPath $log.FullName -Raw
        Assert-True ($logText -match 'fake engine warning') 'native stderr line captured in the log'
        Assert-True ($logText -match 'fake engine stdout line') 'native stdout line captured in the log'
    }

    $metaFile = Get-ChildItem -LiteralPath $resultsDir -Filter 'residency-stub-ok-*.metadata.json' | Select-Object -First 1
    Assert-True ($null -ne $metaFile) 'execute writes metadata'
    if ($metaFile) {
        $meta = Get-Content -LiteralPath $metaFile.FullName -Raw | ConvertFrom-Json
        Assert-Equal 4 $meta.spec 'metadata records the requested spec'
        Assert-Equal 0 $meta.exit_code 'metadata records exit code 0'
        Assert-Equal 10001 $meta.actual_expert_slots 'metadata records actual expert slots from the log'
        Assert-Equal 'auto' $meta.expert_cache 'metadata records requested expert cache'
        Assert-Equal 'testartifact000000000001' $meta.artifact_prepared_id 'metadata records prepared artifact id'
        Assert-Equal 'a653051aedbb93dd99473d8bbc6ad23461bb65f6' $meta.artifact_strata_pin 'metadata records artifact strata pin'
        Assert-Equal 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf' $meta.ple_source 'metadata records PLE source file name'
        Assert-Equal 'iq4_nl' $meta.mtp_experts_format 'metadata records MTP experts format'
        Assert-Equal 26 $meta.mtp_tensor_count 'metadata records MTP tensor count'
        Assert-True ($meta.prompt_ids_sha256 -match '^[0-9A-F]{64}$') 'metadata records prompt ids SHA256'
        Assert-Equal 4 $meta.prompt_id_count 'metadata records prompt id count'
        Assert-Equal 2 $meta.artifact_shards.Count 'metadata records both artifact shards'
        Assert-True (-not ($meta | ConvertTo-Json -Depth 6 | Select-String -Pattern 'C:\\\\fixture')) 'metadata does not leak fixture source paths'
    }

    # --- Execute: native failure propagates ----------------------------------
    $env:FAKE_STRATA_EXIT = '3'
    $r = Invoke-Harness -HarnessArgs @('-Experiment', 'B2-Matching', '-Execute', '-SkipGpuCheck', '-Label', 'stub-fail')
    Assert-Equal 3 $r.ExitCode 'execute propagates stub exit code 3'
    $metaFile = Get-ChildItem -LiteralPath $resultsDir -Filter 'residency-stub-fail-*.metadata.json' | Select-Object -First 1
    Assert-True ($null -ne $metaFile) 'failed execute still writes metadata'
    if ($metaFile) {
        $meta = Get-Content -LiteralPath $metaFile.FullName -Raw | ConvertFrom-Json
        Assert-Equal 3 $meta.exit_code 'metadata records exit code 3'
        Assert-Equal 3 $meta.spec 'failed execute still records the default spec'
    }
} finally {
    foreach ($n in $envNames) {
        if ($null -eq $savedEnv[$n]) { [Environment]::SetEnvironmentVariable($n, $null, 'Process') }
        else { [Environment]::SetEnvironmentVariable($n, $savedEnv[$n], 'Process') }
    }
    Remove-Item -LiteralPath $fixture -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ''
Write-Host "Harness regression tests: $($script:Pass) passed, $($script:Fail) failed"
if ($script:Fail -gt 0) {
    Write-Host 'Failed checks:' -ForegroundColor Red
    $script:Failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}
exit 0
