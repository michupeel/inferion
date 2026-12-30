<#
.SYNOPSIS
Targeted Nsight Compute profiling of selected engine kernels (manual run).

.DESCRIPTION
Runs the production engine under `ncu` with a kernel-name filter and a bounded
set of metrics, producing per-kernel roofline/occupancy data for the decode
critical path. Because the engine launches thousands of small kernels per round,
this script bounds the capture with --launch-count and --kernel-name-base.

EXECUTES A GPU WORKLOAD UNDER THE PROFILER WITH REPLAY. Stop the development
backend first. Nsight Compute replay can be slow; keep MaxNew small.

USAGE:
    .\scripts\profiling\run-ncu-profile.ps1 [-DeviceId 0] [-MaxNew 64]
                                            [-KernelRegex <pattern>]
                                            [-Metrics <comma,list>]
                                            [-LaunchCount <n>] [-DryRun]

Defaults profile the first 40 kernel launches after skip, with a basic metric
set. Override -KernelRegex to target expert/GEMM kernels once an Nsight Systems
capture has identified their names (see docs/research/WAIT_FOR_RINGS_ANALYSIS.md).
#>
[CmdletBinding()]
param(
    [int]$DeviceId = 0,
    [int]$MaxNew = 64,
    [int]$MaxContext = 4096,
    [string]$KernelRegex = ".",
    [string]$Metrics = "sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__occupancy_limit_registers,launch__waves_per_multiprocessor",
    [int]$LaunchCount = 40,
    [int]$SkipCount = 2000,
    [switch]$WithoutMtp,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "profiling-common.ps1")
$paths = Resolve-InferionProfilingPaths
Write-InferionPreflightReport $paths

if (-not $paths.NcuExe) {
    Write-Host "PREFLIGHT ERROR: Nsight Compute not found. Set NCU_EXE or install Nsight Compute." -ForegroundColor Red
    exit 1
}
if (-not (Test-InferionProfilingPreflight $paths -RequireModel -DeviceId $DeviceId)) { exit 1 }

$engineArgs = Get-InferionEngineArgs -Paths $paths -DeviceId $DeviceId -MaxNew $MaxNew -MaxContext $MaxContext `
    -WithoutMtp:$WithoutMtp

$ncuOptions = @(
    "profile",
    "--target-processes=all",
    "--kernel-name-base=mangled",
    "--kernel-name-regex:$KernelRegex",
    "--metrics=$Metrics",
    "--launch-count=$LaunchCount",
    "--skip-count=$SkipCount",
    "--force-overwrite=true"
)

if ($DryRun) {
    Write-Host "`nDRY RUN - ncu command that would execute:" -ForegroundColor Yellow
    Write-Host ('  & "' + $paths.NcuExe + '" ' + ($ncuOptions -join ' ') + ' -- "' + $paths.StrataExe + '" <engine args>')
    exit 0
}

$label = "ncu-profile"
$runDir = New-InferionProfilingRunDir -Paths $paths -Label $label
$reportFile = Join-Path $runDir "ncu-report"
$logFile = Join-Path $runDir "engine.log"

Write-Host "`nProfiling with ncu (report: $reportFile.ncu-rep)" -ForegroundColor Yellow
Write-Host "WARNING: kernel replay may take several minutes even at MaxNew=64." -ForegroundColor Yellow
$prevEA = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $paths.NcuExe @ncuOptions --output $reportFile -- $paths.StrataExe @engineArgs *> $logFile
    $ec = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEA
}
Write-Host "ncu exit code: $ec"

# Export a CSV summary next to the binary report when possible.
if (Test-Path -LiteralPath "$reportFile.ncu-rep") {
    & $paths.NcuExe import -i "$reportFile.ncu-rep" --page details --csv *> (Join-Path $runDir "ncu-details.csv")
    Write-Host "Details CSV: $($runDir)\ncu-details.csv" -ForegroundColor Green
}

$meta = [ordered]@{
    timestamp = (Get-Date).ToString("o")
    executable = $paths.StrataExe
    ncu = $paths.NcuExe
    device_id = $DeviceId
    max_new = $MaxNew
    kernel_regex = $KernelRegex
    metrics = $Metrics
    launch_count = $LaunchCount
    skip_count = $SkipCount
    engine_args = $engineArgs
    exit_code = $ec
    git_commit = (git -C $paths.RepoRoot rev-parse HEAD 2>$null)
}
$meta | ConvertTo-Json -Depth 4 | Out-File -FilePath (Join-Path $runDir "run-metadata.json") -Encoding utf8
Write-Host "Run directory: $runDir" -ForegroundColor Green