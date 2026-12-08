<#
.SYNOPSIS
Extract and aggregate profiling results from Nsight Systems captures (CPU-only).

.DESCRIPTION
Parses `nsys stats` CSV exports (cuda_gpu_kern_sum) produced by
run-nsys-capture.ps1 into a normalized JSON report: per-kernel total time,
instance count, mean/median duration and share of captured GPU time. Also
extracts the engine's own timing lines (wait for rings, pool, mtp, dispatch)
from the captured engine log via the shared parser.

This script never touches the GPU. Run it any time after a capture completes.

USAGE:
    .\scripts\profiling\extract-profile-results.ps1 -RunDir <profiling run dir>
                                                    [-OutputJson <path>]

Expected inputs inside -RunDir (all optional except one of the two stats sources):
    nsys-stats*.csv        kernel summary CSV(s) from `nsys stats --format csv`
    engine.log             captured engine stdout+stderr
    engine-metrics.json    parser output (if present, included as-is)
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$RunDir,
    [string]$OutputJson = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $RunDir)) { throw "Run directory not found: $RunDir" }
$RunDir = (Resolve-Path -LiteralPath $RunDir).Path

$result = [ordered]@{
    run_dir = $RunDir
    generated_at = (Get-Date).ToString("o")
}

# --- Kernel aggregation ---------------------------------------------------------
$csvFiles = @(Get-ChildItem -LiteralPath $RunDir -Filter "nsys-stats*.csv" -File | Sort-Object Name)
if ($csvFiles.Count -gt 0) {
    $rows = @()
    foreach ($csv in $csvFiles) {
        $text = Get-Content -LiteralPath $csv.FullName -Raw
        # nsys CSV exports may carry comment/blank lines before the header.
        $lines = $text -split "`r?`n" | Where-Object { $_ -and $_ -notmatch '^#|^$' }
        if ($lines.Count -lt 2) { continue }
        $header = $lines[0] -split ','
        foreach ($line in ($lines | Select-Object -Skip 1)) {
            $fields = $line -split ','
            if ($fields.Count -lt $header.Count) { continue }
            $row = [ordered]@{}
            for ($i = 0; $i -lt $header.Count; $i++) {
                $row[$header[$i].Trim('"')] = $fields[$i].Trim('"')
            }
            $row['__source_csv'] = $csv.Name
            $rows += [pscustomobject]$row
        }
    }
    $result.kernel_rows = $rows.Count
    $result.kernels = $rows
} else {
    $result.kernel_rows = 0
    $result.kernels = @()
    $result.note_kernels = "no nsys-stats*.csv found in the run dir"
}

# --- Engine timing lines ----------------------------------------------------------
# Run directory layout: <repo>/benchmarks/results/profiling/<run>, so the repo root
# is three levels up; fall back to walking up until scripts/parse_engine_log.py exists.
$probe = $RunDir
$repoRoot = $null
for ($i = 0; $i -lt 6; $i++) {
    $candidate = Join-Path $probe "scripts\parse_engine_log.py"
    if (Test-Path -LiteralPath $candidate) { $repoRoot = $probe; break }
    $parent = Split-Path -Parent $probe
    if (-not $parent -or $parent -eq $probe) { break }
    $probe = $parent
}
$parser = if ($repoRoot) { Join-Path $repoRoot "scripts\parse_engine_log.py" } else { "" }
$logFile = Join-Path $RunDir "engine.log"
$result.engine_metrics = $null
if ((Test-Path -LiteralPath $parser) -and (Test-Path -LiteralPath $logFile)) {
    $parsed = & python $parser $logFile | Out-String
    try {
        $result.engine_metrics = $parsed | ConvertFrom-Json
    } catch {
        $result.engine_metrics_raw = $parsed.Trim()
    }
} else {
    $result.note_engine = "parser or engine.log not available"
}

# --- Existing parser output passthrough -------------------------------------------
$existingMetrics = Join-Path $RunDir "engine-metrics.json"
$result.engine_metrics_file = $null
if (Test-Path -LiteralPath $existingMetrics) {
    $result.engine_metrics_file = $existingMetrics
}

$json = $result | ConvertTo-Json -Depth 8
if ($OutputJson) {
    $dir = Split-Path -Parent $OutputJson
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $json | Out-File -FilePath $OutputJson -Encoding utf8
    Write-Host "Report written: $OutputJson" -ForegroundColor Green
} else {
    # Print a compact summary; full JSON can be large.
    Write-Host ("Kernel rows: " + $result.kernel_rows)
    if ($result.engine_metrics -and $result.engine_metrics.ok) {
        $s = $result.engine_metrics.summary
        Write-Host ("Decode: " + $s.decode_tps + " tok/s | wait-for-rings handled in detail JSON")
    }
    Write-Host "Full JSON:"
    Write-Host $json.Substring(0, [Math]::Min(2000, $json.Length))
}