<#
.SYNOPSIS
Prepare the MTP (Multi-Token Prediction) runtime artifact for Qwen4-35B-A3B.

.DESCRIPTION
Extracts the MTP draft layer (blk.40) from the original Qwen4 GGUF and converts it
into the runtime pack format required by the Strata engine's --mtp flag.

Output: dense.bin, dense.txt, experts.bin, experts.txt compatible with MtpDrafter::load().

USAGE:
  .\scripts\prepare-mtp-artifact.ps1 -ModelPath "C:\path\to\Qwen4-35B-A3B-GGUF"
  .\scripts\prepare-mtp-artifact.ps1 -ModelPath "..." -ExpertsFormat native
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,

    [ValidateSet("native", "iq4_nl", "q4_0", "q8_0")]
    [string]$ExpertsFormat = "iq4_nl",

    [string]$OutputDir = "",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Section([string]$Text) {
    Write-Host ""; Write-Host "=== $Text ===" -ForegroundColor Cyan
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$mtpTool = Join-Path $repoRoot "Strata\terminal\tools\qwen4_mtp_rt.py"
if (-not (Test-Path -LiteralPath $mtpTool)) { throw "Missing MTP tool: $mtpTool" }

# Resolve source GGUF
Write-Section "Step 1: Resolve Source GGUF"
$modelDir = if (Test-Path -LiteralPath $ModelPath -PathType Container) { $ModelPath } else { Split-Path -Parent $ModelPath }
$shards = @(Get-ChildItem -LiteralPath $modelDir -Filter "*UD-Q4_K_S-*-of-*.gguf" -File | Sort-Object Name)
if ($shards.Count -ne 2) { throw "Expected two UD-Q4_K_S shards; found $($shards.Count)." }
$trunkShard = $shards[0].FullName
Write-Host "Source GGUF: $trunkShard"

# Verify MTP layer presence
Write-Section "Step 2: Verify MTP Layer"
$verifyCode = @"
import sys; sys.path.insert(0, r'$($repoRoot -replace '\\','\\')\Strata\terminal\tools')
from _paths import gguf_lib; gguf = gguf_lib()
r = gguf.GGUFReader(r'$($trunkShard -replace '\\','\\')')
meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith('GGUF.')}
n_mtp = int(meta.get('qwen4exp.nextn_predict_layers', 0) or 0)
print(f'nextn_predict_layers={n_mtp}')
if n_mtp < 1: print('ERROR: No MTP layer'); sys.exit(1)
mtp_t = [t for t in r.tensors if t.name.startswith('blk.40.')]
print(f'mtp_tensors={len(mtp_t)}')
mm = getattr(getattr(r,'data',None),'_mmap',None)
if mm: mm.close()
"@
$vr = & python -c $verifyCode 2>&1
if ($LASTEXITCODE -ne 0) { throw "MTP verification failed: $vr" }
Write-Host $vr

# Validate an existing artifact before reusing it. Presence of dense.bin alone is
# not evidence of a complete conversion; an interrupted run can leave that file
# behind while experts.bin is missing or truncated.
function Test-MtpArtifactComplete {
    param(
        [Parameter(Mandatory = $true)][string]$Dir,
        [Parameter(Mandatory = $true)][string]$Format
    )

    $problems = @()

    foreach ($name in @("dense.bin", "dense.txt", "experts.bin", "experts.txt")) {
        $p = Join-Path $Dir $name
        if (-not (Test-Path -LiteralPath $p)) {
            $problems += "missing file: $name"
            continue
        }
        if ((Get-Item -LiteralPath $p).Length -le 0) {
            $problems += "empty file: $name"
        }
    }

    # Length checks assume every required file is present.
    if ($problems.Count -gt 0) { return $problems }

    # dense.txt lists tensor name, type, dims, byte offset and byte length. The
    # largest end offset must equal dense.bin exactly, which catches truncation.
    $denseRows = @()
    foreach ($line in (Get-Content -LiteralPath (Join-Path $Dir "dense.txt"))) {
        if (-not [string]::IsNullOrWhiteSpace($line)) {
            # Split each line individually; piping the whole file into ForEach-Object
            # would otherwise yield per-element rows rather than per-line rows.
            $denseRows += , ($line.Trim() -split '\s+')
        }
    }
    if ($denseRows.Count -eq 0) {
        $problems += "dense.txt contains no tensor rows"
    } else {
        $maxEnd = 0
        foreach ($row in $denseRows) {
            if ($row.Count -lt 6) {
                $problems += "malformed dense.txt row: $($row -join ' ')"
                continue
            }
            $end = [int64]$row[4] + [int64]$row[5]
            if ($end -gt $maxEnd) { $maxEnd = $end }
        }
        $denseActual = (Get-Item -LiteralPath (Join-Path $Dir "dense.bin")).Length
        if ($problems.Count -eq 0 -and $maxEnd -ne $denseActual) {
            $problems += "dense.bin length $denseActual does not match dense.txt end offset $maxEnd"
        }
    }

    # experts.txt declares the expert count and per-expert blob size; their product
    # must equal experts.bin exactly.
    $expertMeta = @{}
    foreach ($line in (Get-Content -LiteralPath (Join-Path $Dir "experts.txt"))) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line.Trim() -split '\s+'
        if ($parts.Count -ge 2) { $expertMeta[$parts[0]] = $parts[1] }
    }
    foreach ($key in @("n_expert", "blob_bytes")) {
        if (-not $expertMeta.ContainsKey($key)) { $problems += "experts.txt missing $key" }
    }
    if ($problems.Count -eq 0) {
        $expected = [int64]$expertMeta["n_expert"] * [int64]$expertMeta["blob_bytes"]
        $actual = (Get-Item -LiteralPath (Join-Path $Dir "experts.bin")).Length
        if ($expected -ne $actual) {
            $problems += "experts.bin length $actual does not match n_expert * blob_bytes = $expected"
        }
    }

    return $problems
}

# Determine output directory
Write-Section "Step 3: Output Directory"
$cacheDir = Join-Path $repoRoot "build-recovery\model-cache"
if (-not (Test-Path -LiteralPath $cacheDir)) { New-Item -ItemType Directory -Path $cacheDir | Out-Null }
$mtpArtifactDir = if ($OutputDir) { $OutputDir } else { Join-Path $cacheDir "mtp-qwen4-35b-a3b-$ExpertsFormat" }
Write-Host "MTP artifact: $mtpArtifactDir"

if (Test-Path -LiteralPath $mtpArtifactDir) {
    Write-Section "Step 3a: Validate Existing Artifact"
    $existingProblems = @(Test-MtpArtifactComplete -Dir $mtpArtifactDir -Format $ExpertsFormat)
    if ($existingProblems.Count -eq 0) {
        Write-Host "Existing artifact is complete and consistent. Reusing it." -ForegroundColor Green
        Write-Host ""
        Write-Host "Use with: --mtp `"$mtpArtifactDir`""
        exit 0
    }

    Write-Host "Existing artifact is incomplete:" -ForegroundColor Yellow
    foreach ($p in $existingProblems) { Write-Host "  - $p" -ForegroundColor Yellow }

    if ($DryRun) {
        Write-Host "Dry run: would re-convert into a staging directory and republish."
        exit 0
    }

    # Recover from the interrupted conversion by moving the unusable directory aside
    # rather than deleting it, so the previous bytes remain inspectable.
    $quarantine = "$mtpArtifactDir.incomplete-" + (Get-Date).ToString("yyyyMMdd-HHmmss")
    Write-Host "Moving incomplete artifact to: $quarantine" -ForegroundColor Yellow
    Move-Item -LiteralPath $mtpArtifactDir -Destination $quarantine
}

if ($DryRun) {
    Write-Section "Dry Run"
    Write-Host "Would run: python $mtpTool --gguf $trunkShard --out <staging> --experts $ExpertsFormat"
    exit 0
}

# Convert into a staging directory and publish only after validation succeeds. Writing
# directly into the final location would leave a half-built artifact if interrupted.
Write-Section "Step 4: Convert MTP Layer (staged)"
$stagingDir = "$mtpArtifactDir.staging-" + (Get-Date).ToString("yyyyMMdd-HHmmss")
if (-not (Test-Path -LiteralPath $stagingDir)) {
    New-Item -ItemType Directory -Path $stagingDir | Out-Null
}

try {
    $convertArgs = @($mtpTool, "--gguf", $trunkShard, "--out", $stagingDir, "--experts", $ExpertsFormat)
    Write-Host "python $($convertArgs -join ' ')"
    & python @convertArgs
    if ($LASTEXITCODE -ne 0) { throw "Conversion failed (exit $LASTEXITCODE)" }

    # Verify output
    Write-Section "Step 5: Verify Staged Artifact"
    $stagingProblems = @(Test-MtpArtifactComplete -Dir $stagingDir -Format $ExpertsFormat)
    if ($stagingProblems.Count -gt 0) {
        throw ("Staged artifact failed validation:`n  " + (($stagingProblems | ForEach-Object { "- $_" }) -join "`n  "))
    }

    foreach ($f in @("dense.bin", "dense.txt", "experts.bin", "experts.txt")) {
        $p = Join-Path $stagingDir $f
        Write-Host ("  {0}: {1:N0} bytes" -f $f, (Get-Item -LiteralPath $p).Length)
    }
    $denseLines = @(Get-Content -LiteralPath (Join-Path $stagingDir "dense.txt") | Where-Object { $_.Trim() })
    Write-Host "  Dense tensors: $($denseLines.Count)"

    # Save record
    $gitRev = ""
    try { $gitRev = (git -C $repoRoot rev-parse HEAD 2>$null).Trim() } catch {}
    $record = [pscustomobject]@{
        Timestamp     = (Get-Date).ToString("o")
        SourceGGUF    = $trunkShard
        OutputDir     = $mtpArtifactDir
        ExpertsFormat = $ExpertsFormat
        TensorCount   = $denseLines.Count
        GitRevision   = $gitRev
        Validated     = $true
    }
    $record | ConvertTo-Json -Depth 3 | Out-File -FilePath (Join-Path $stagingDir "prepared.json") -Encoding utf8

    # Publish: the final name appears only once the artifact is complete.
    Write-Section "Step 6: Publish Artifact"
    Move-Item -LiteralPath $stagingDir -Destination $mtpArtifactDir
} catch {
    Write-Host "Conversion or validation failed. Staging directory preserved for inspection:" -ForegroundColor Red
    Write-Host "  $stagingDir" -ForegroundColor Red
    throw
}

Write-Host ""; Write-Host "=== MTP Artifact Ready ===" -ForegroundColor Green
Write-Host "Use with: --mtp `"$mtpArtifactDir`""