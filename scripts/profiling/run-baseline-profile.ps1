<#
.SYNOPSIS
Baseline runtime profiling capture for the production Strata engine (manual run).

.DESCRIPTION
Runs the verified production executable once with the reference long-coding
configuration and captures:
  - the full engine log (stdout+stderr),
  - a parsed metrics JSON via scripts/parse_engine_log.py,
  - an optional Nsight Systems trace (--Nsys) for timeline analysis.

This script EXECUTES A GPU WORKLOAD. The maintainer must stop the development
backend and any inference engine first. Preflight refuses to run when GPU memory
is already in use or artifacts are missing. It never overwrites the executable
or model artifacts; all outputs go to the results directory.

USAGE:
    .\scripts\profiling\run-baseline-profile.ps1 [-DeviceId 0] [-MaxNew 8192]
                                                 [-WithoutMtp] [-Nsys] [-DryRun]
#>
[CmdletBinding()]
param(
    [int]$DeviceId = 0,
    [int]$MaxNew = 8192,
    [int]$MaxContext = 16384,
    [switch]$WithoutMtp,
    [switch]$Nsys,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "profiling-common.ps1")
$paths = Resolve-InferionProfilingPaths
Write-InferionPreflightReport $paths

$requireModel = $true
if (-not (Test-InferionProfilingPreflight $paths -RequireModel:$requireModel -DeviceId $DeviceId)) { exit 1 }

$engineArgs = Get-InferionEngineArgs -Paths $paths -DeviceId $DeviceId -MaxNew $MaxNew -MaxContext $MaxContext `
    -WithoutMtp:$WithoutMtp

if ($DryRun) {
    Write-Host "`nDRY RUN - engine command that would execute:" -ForegroundColor Yellow
    Write-Host ('  & "' + $paths.StrataExe + '" ' + ($engineArgs -join ' '))
    exit 0
}

$label = if ($WithoutMtp) { "baseline-no-mtp" } else { "baseline-mtp" }
$runDir = New-InferionProfilingRunDir -Paths $paths -Label $label
$logFile = Join-Path $runDir "engine.log"

Write-Host "`nRunning engine (log: $logFile)" -ForegroundColor Yellow
$prevEA = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    if ($Nsys) {
        if (-not $paths.NsysExe) { throw "Nsight Systems executable not found; rerun without -Nsys or set NSYS_EXE" }
        $tracePrefix = Join-Path $runDir "nsys-trace"
        & $paths.NsysExe profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --show-output=true --cuda-graph-trace=node --output $tracePrefix `
            -- $paths.StrataExe @engineArgs *> $logFile
    } else {
        & $paths.StrataExe @engineArgs *> $logFile
    }
    $ec = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEA
}
Write-Host "Engine exit code: $ec"

# Parse metrics with the shared production parser (emits one JSON object on stdout).
$parser = Join-Path $paths.RepoRoot "scripts\parse_engine_log.py"
$metricsFile = Join-Path $runDir "engine-metrics.json"
& python $parser $logFile --expected-tokens $MaxNew --engine-exit-code $ec |
    Out-File -FilePath $metricsFile -Encoding utf8
if (Test-Path -LiteralPath $metricsFile) {
    Write-Host "Metrics: $metricsFile" -ForegroundColor Green
}

# Record the exact command and environment for reproducibility.
$meta = [ordered]@{
    timestamp = (Get-Date).ToString("o")
    executable = $paths.StrataExe
    artifact_dir = $paths.ArtifactDir
    mtp_dir = $(if ($WithoutMtp) { $null } else { $paths.MtpDir })
    device_id = $DeviceId
    max_new = $MaxNew
    max_context = $MaxContext
    engine_args = $engineArgs
    nsys = [bool]$Nsys
    exit_code = $ec
    git_commit = (git -C $paths.RepoRoot rev-parse HEAD 2>$null)
    upstream_commit = (git -C (Join-Path $paths.RepoRoot "Strata") rev-parse HEAD 2>$null)
}
$meta | ConvertTo-Json -Depth 4 | Out-File -FilePath (Join-Path $runDir "run-metadata.json") -Encoding utf8
Write-Host "Run directory: $runDir" -ForegroundColor Green