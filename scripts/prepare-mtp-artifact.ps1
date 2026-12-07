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

# Determine output directory
Write-Section "Step 3: Output Directory"
$cacheDir = Join-Path $repoRoot "build-recovery\model-cache"
if (-not (Test-Path -LiteralPath $cacheDir)) { New-Item -ItemType Directory -Path $cacheDir | Out-Null }
$mtpArtifactDir = if ($OutputDir) { $OutputDir } else { Join-Path $cacheDir "mtp-qwen4-35b-a3b-$ExpertsFormat" }
Write-Host "MTP artifact: $mtpArtifactDir"

$denseFile = Join-Path $mtpArtifactDir "dense.bin"
if (Test-Path -LiteralPath $denseFile) {
    Write-Host "Artifact already exists. Delete to force re-conversion."; exit 0
}

if ($DryRun) {
    Write-Section "Dry Run"
    Write-Host "Would run: python $mtpTool --gguf $trunkShard --out $mtpArtifactDir --experts $ExpertsFormat"
    exit 0
}

# Run conversion
Write-Section "Step 4: Convert MTP Layer"
$convertArgs = @($mtpTool, "--gguf", $trunkShard, "--out", $mtpArtifactDir, "--experts", $ExpertsFormat)
Write-Host "python $($convertArgs -join ' ')"
& python @convertArgs
if ($LASTEXITCODE -ne 0) { throw "Conversion failed (exit $LASTEXITCODE)" }

# Verify output
Write-Section "Step 5: Verify Output"
foreach ($f in @("dense.bin","dense.txt","experts.bin","experts.txt")) {
    $p = Join-Path $mtpArtifactDir $f
    if (-not (Test-Path -LiteralPath $p)) { throw "Missing: $p" }
    Write-Host ("  {0}: {1:N0} bytes" -f $f, (Get-Item -LiteralPath $p).Length)
}
$denseLines = Get-Content -LiteralPath (Join-Path $mtpArtifactDir "dense.txt") | Where-Object { $_.Trim() }
Write-Host "  Dense tensors: $($denseLines.Count)"

# Save record
$gitRev = ""; try { $gitRev = (git -C $repoRoot rev-parse HEAD 2>$null).Trim() } catch {}
$record = [pscustomobject]@{ Timestamp=(Get-Date).ToString("o"); SourceGGUF=$trunkShard; OutputDir=$mtpArtifactDir; ExpertsFormat=$ExpertsFormat; TensorCount=$denseLines.Count; GitRevision=$gitRev }
$record | ConvertTo-Json -Depth 3 | Out-File -FilePath (Join-Path $mtpArtifactDir "prepared.json") -Encoding utf8

Write-Host ""; Write-Host "=== MTP Artifact Ready ===" -ForegroundColor Green
Write-Host "Use with: --mtp `"$mtpArtifactDir`""