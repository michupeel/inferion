<#
.SYNOPSIS
Nsight Systems capture of the production engine decode phase (manual run).

.DESCRIPTION
Wraps `nsys profile` around the verified production executable with the reference
long-coding configuration. Captures CUDA, NVTX and OS runtime traces plus CPU
sampling so the wait-for-rings span can be decomposed into GPU execution, launch
gaps and host waits. Requires Nsight Systems (detected via profiling-common).

EXECUTES A GPU WORKLOAD UNDER THE PROFILER. Stop the development backend first.
Outputs (trace .nsys-rep, statistics txt, engine log) go to a timestamped run
directory under benchmarks/results/profiling; the executable is never modified.

USAGE:
    .\scripts\profiling\run-nsys-capture.ps1 [-DeviceId 0] [-MaxNew 2048]
                                             [-WithoutMtp] [-CpuSampling] [-DryRun]

Notes:
- Default MaxNew is 2048 to keep the trace manageable; raise for steady-state
  analysis but expect multi-hundred-MB reports.
- The engine's own per-round timing lines remain in the captured log and can be
  correlated with the trace timeline by wall-clock time.
#>
[CmdletBinding()]
param(
    [int]$DeviceId = 0,
    [int]$MaxNew = 2048,
    [int]$MaxContext = 16384,
    [switch]$WithoutMtp,
    [switch]$CpuSampling,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "profiling-common.ps1")
$paths = Resolve-InferionProfilingPaths
Write-InferionPreflightReport $paths

if (-not $paths.NsysExe) {
    Write-Host "PREFLIGHT ERROR: Nsight Systems not found. Set NSYS_EXE or install Nsight Systems." -ForegroundColor Red
    exit 1
}
if (-not (Test-InferionProfilingPreflight $paths -RequireModel -DeviceId $DeviceId)) { exit 1 }

$engineArgs = Get-InferionEngineArgs -Paths $paths -DeviceId $DeviceId -MaxNew $MaxNew -MaxContext $MaxContext `
    -WithoutMtp:$WithoutMtp

$traceOptions = @(
    "profile",
    "--trace=cuda,nvtx,osrt",
    "--cuda-memory-usage=false",
    "--force-overwrite=true"
)
if ($CpuSampling) { $traceOptions += @("--sample=cpu", "--cpucts-collection-window=10") }
else { $traceOptions += "--sample=none" }

if ($DryRun) {
    Write-Host "`nDRY RUN - nsys command that would execute:" -ForegroundColor Yellow
    Write-Host ('  & "' + $paths.NsysExe + '" ' + ($traceOptions -join ' ') + ' --output <rundir>\nsys-trace -- "' + $paths.StrataExe + '" <engine args>')
    exit 0
}

$label = if ($WithoutMtp) { "nsys-no-mtp" } else { "nsys-mtp" }
$runDir = New-InferionProfilingRunDir -Paths $paths -Label $label
$tracePrefix = Join-Path $runDir "nsys-trace"
$logFile = Join-Path $runDir "engine.log"

Write-Host "`nCapturing (trace: $tracePrefix.nsys-rep)" -ForegroundColor Yellow
$prevEA = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $paths.NsysExe @traceOptions --output $tracePrefix -- $paths.StrataExe @engineArgs *> $logFile
    $ec = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEA
}
Write-Host "nsys exit code: $ec"

# Export kernel statistics for aggregation without opening the GUI.
$statsFile = Join-Path $runDir "nsys-stats.txt"
if ($ec -eq 0 -and (Test-Path -LiteralPath "$tracePrefix.nsys-rep")) {
    & $paths.NsysExe stats --report cuda_gpu_kern_sum --report cuda_gpu_trace `
        --format csv --output $runDir\nsys-stats "$tracePrefix.nsys-rep" *> $statsFile
    Write-Host "Kernel statistics: $statsFile (and nsys-stats*.csv in the run dir)" -ForegroundColor Green
}

$meta = [ordered]@{
    timestamp = (Get-Date).ToString("o")
    executable = $paths.StrataExe
    nsys = $paths.NsysExe
    device_id = $DeviceId
    max_new = $MaxNew
    max_context = $MaxContext
    cpu_sampling = [bool]$CpuSampling
    engine_args = $engineArgs
    exit_code = $ec
    git_commit = (git -C $paths.RepoRoot rev-parse HEAD 2>$null)
    upstream_commit = (git -C (Join-Path $paths.RepoRoot "Strata") rev-parse HEAD 2>$null)
}
$meta | ConvertTo-Json -Depth 4 | Out-File -FilePath (Join-Path $runDir "run-metadata.json") -Encoding utf8
Write-Host "Run directory: $runDir" -ForegroundColor Green