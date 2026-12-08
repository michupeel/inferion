# MTP Integration Script for Qwen4-35B-A3B on SM86
# This script adds --mtp flag support to the existing inference workflow

Write-Host "=== MTP Integration Setup ===" -ForegroundColor Cyan

$repoRoot = Split-Path -Parent $PSScriptRoot
$cacheDir = Join-Path $repoRoot "build-recovery\model-cache"
$mtpArtifactDir = Join-Path $cacheDir "mtp-qwen4-35b-a3b-iq4_nl"

# Check if MTP artifact exists
$denseFile = Join-Path $mtpArtifactDir "dense.bin"
if (-not (Test-Path -LiteralPath $denseFile)) {
    Write-Host "MTP artifact not found. Run prepare-mtp-artifact.ps1 first." -ForegroundColor Yellow
    exit 1
}

Write-Host "MTP artifact: $mtpArtifactDir" -ForegroundColor Green
Write-Host ""
Write-Host "To run inference with MTP, add these arguments to your strata command:" -ForegroundColor Cyan
Write-Host "  --mtp """
Write-Host "  --spec 4"
Write-Host ""
Write-Host "Example:"
Write-Host "  strata.exe --pack ... --native ... --mtp "" --spec 4 ..."
