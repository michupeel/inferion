<#
.SYNOPSIS
Execute the SM86 ablation matrix against the production engine (manual runs).

.DESCRIPTION
Reads benchmarks/ablation/sm86_ablation_matrix.json and runs one engine instance
per experiment with the experiment's environment overrides applied to the
process only (never persisted). Each run produces an engine log, parsed metrics
and a token-id file under a timestamped results directory. A/B interleaving is
supported with -Interleave so thermal drift cancels between reference and
ablation runs.

EXECUTES GPU WORKLOADS. Stop the development backend first; preflight refuses to
run when GPU memory is in use. The executable and model artifacts are never
modified.

USAGE:
    .\scripts\profiling\run-ablation.ps1 [-Matrix <path>] [-Tiers 1]
                                         [-Repetitions 2] [-Interleave]
                                         [-DeviceId 0] [-MaxNew 8192]
                                         [-ExperimentId <id>] [-DryRun]

Notes:
- -Tiers filters experiments by tier (1, 2, 3, group, control); repeat the flag
  or pass a comma-separated list, e.g. -Tiers "1,group".
- Token identity is recorded per run so determinism-sensitive ablations
  (ADAPT_LAG, QFUSE) can be compared against the reference output ids.
#>
[CmdletBinding()]
param(
    [string]$Matrix = "",
    [string]$Tiers = "",
    [int]$Repetitions = 2,
    [switch]$Interleave,
    [int]$DeviceId = 0,
    [int]$MaxNew = 8192,
    [int]$MaxContext = 16384,
    [string]$ExperimentId = "",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "profiling-common.ps1")
$paths = Resolve-InferionProfilingPaths
if (-not $Matrix) {
    $Matrix = Join-Path $paths.RepoRoot "benchmarks\ablation\sm86_ablation_matrix.json"
}
if (-not (Test-Path -LiteralPath $Matrix)) { throw "Ablation matrix not found: $Matrix" }
$matrix = Get-Content -LiteralPath $Matrix -Raw | ConvertFrom-Json

Write-InferionPreflightReport $paths
if (-not (Test-InferionProfilingPreflight $paths -RequireModel -DeviceId $DeviceId)) { exit 1 }

# Select experiments.
$experiments = @($matrix.experiments)
if ($ExperimentId) { $experiments = @($experiments | Where-Object { $_.id -eq $ExperimentId }) }
if ($Tiers) {
    $wanted = $Tiers -split ',' | ForEach-Object { $_.Trim() }
    $experiments = @($experiments | Where-Object { $wanted -contains [string]$_.tier })
}
if ($experiments.Count -eq 0) { Write-Host "No experiments selected." -ForegroundColor Yellow; exit 0 }

$runRoot = New-InferionProfilingRunDir -Paths $paths -Label "ablation"
$baseEngineArgs = Get-InferionEngineArgs -Paths $paths -DeviceId $DeviceId -MaxNew $MaxNew -MaxContext $MaxContext

# Reference run first (no overrides) for token-identity comparison.
$plan = @([pscustomobject]@{ id = "reference"; env = $null })
foreach ($exp in $experiments) {
    for ($r = 1; $r -le $Repetitions; $r++) { $plan += [pscustomobject]@{ id = "$($exp.id)_rep$r"; env = $exp.env; exp = $exp } }
}
if (-not $Interleave) {
    # Grouped order: reference, then each experiment's repetitions together.
} else {
    # Interleaved: reference and rep1 of every experiment alternating is approximated
    # by pairing reference/rep1, ref/rep2 ... to cancel slow thermal drift.
    $interleaved = @([pscustomobject]@{ id = "reference"; env = $null })
    for ($r = 1; $r -le $Repetitions; $r++) {
        foreach ($exp in $experiments) {
            $interleaved += [pscustomobject]@{ id = "$($exp.id)_rep$r"; env = $exp.env; exp = $exp }
        }
        $interleaved += [pscustomobject]@{ id = "reference_rep$r"; env = $null }
    }
    $plan = $interleaved
}

if ($DryRun) {
    Write-Host "`nDRY RUN - planned runs: $($plan.Count)" -ForegroundColor Yellow
    foreach ($p in $plan) {
        $envText = if ($p.env) { ($p.env.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' ' } else { "<defaults>" }
        Write-Host ("  " + $p.id + "  [" + $envText + "]")
    }
    exit 0
}

$summary = @()
foreach ($entry in $plan) {
    Write-Host "`n--- $($entry.id) ---" -ForegroundColor Cyan
    $outDir = Join-Path $runRoot $entry.id
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
    $logFile = Join-Path $outDir "engine.log"

    # Apply overrides to a child process environment only.
    $prevValues = @{}
    if ($entry.env) {
        foreach ($prop in $entry.env.PSObject.Properties) {
            $prevValues[$prop.Name] = [Environment]::GetEnvironmentVariable($prop.Name)
            [Environment]::SetEnvironmentVariable($prop.Name, $prop.Value)
        }
    }
    $prevEA = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $paths.StrataExe @baseEngineArgs *> $logFile
        $ec = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEA
        foreach ($name in $prevValues.Keys) {
            [Environment]::SetEnvironmentVariable($name, $prevValues[$name])
        }
    }

    # Parse metrics and record output token ids for identity comparison.
    $parser = Join-Path $paths.RepoRoot "scripts\parse_engine_log.py"
    & python $parser $logFile --expected-tokens $MaxNew --engine-exit-code $ec |
        Out-File -FilePath (Join-Path $outDir "engine-metrics.json") -Encoding utf8

    $summary += [pscustomobject]@{
        id = $entry.id
        exit_code = $ec
        log = $logFile
        env = $(if ($entry.env) { ($entry.env.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' ' } else { "" })
    }
    Write-Host ("  exit=$ec  log=$logFile")
}

$summary | ConvertTo-Json -Depth 4 | Out-File -FilePath (Join-Path $runRoot "ablation-summary.json") -Encoding utf8
Write-Host "`nAblation complete. Summary: $(Join-Path $runRoot 'ablation-summary.json')" -ForegroundColor Green