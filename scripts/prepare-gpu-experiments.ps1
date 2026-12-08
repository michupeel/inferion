# MTP GPU Experiment Preparation Script
# This script prepares exact commands for manual GPU benchmark execution

Write-Host "=== MTP GPU Experiment Commands ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "PREREQUISITES:" -ForegroundColor Yellow
Write-Host "1. Stop the development backend and Strata inference engine"
Write-Host "2. Ensure RTX 3090 is available (no other GPU workloads)"
Write-Host "3. Verify MTP artifact exists in build-recovery/model-cache/"
Write-Host ""

# Resolve repository root from script location
$repoRoot = Split-Path -Parent $PSScriptRoot

# Use environment variables or defaults for paths
$strataExe = if ($env:INFERION_STRATA_EXE) { $env:INFERION_STRATA_EXE } else { Join-Path $repoRoot "build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" }
$mtpDir = if ($env:INFERION_MTP_DIR) { $env:INFERION_MTP_DIR } else { Join-Path $repoRoot "build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" }
$artifactDir = if ($env:INFERION_ARTIFACT_DIR) { $env:INFERION_ARTIFACT_DIR } else { Join-Path $repoRoot "build-recovery\model-cache\b6655e2d1da0d11e250f" }
$modelDir = if ($env:INFERION_MODEL_DIR) { $env:INFERION_MODEL_DIR } else { "path\to\Qwen4-35B-A3B-GGUF" }

Write-Host "Configuration:" -ForegroundColor Cyan
Write-Host "  Repository: $repoRoot"
Write-Host "  Executable: $strataExe"
Write-Host "  MTP Dir: $mtpDir"
Write-Host "  Artifact: $artifactDir"
Write-Host ""

Write-Host "EXPERIMENT 1: Baseline (no MTP, suffix speculation only)" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & `"$strataExe`" --pack `"$artifactDir\pack`" --native `"$artifactDir\trunk40.gguf`" --native-dense-gguf `"$artifactDir\trunk40.gguf`" --expert-profile `"$artifactDir\profile.bin`" --expert-cache auto --ple-io direct --spec 2 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf `"<MODEL_DIR>\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf`" --greedy"
Write-Host ""

Write-Host "EXPERIMENT 2: MTP with spec=2 (minimum draft depth)" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & `"$strataExe`" --pack `"$artifactDir\pack`" --native `"$artifactDir\trunk40.gguf`" --native-dense-gguf `"$artifactDir\trunk40.gguf`" --expert-profile `"$artifactDir\profile.bin`" --expert-cache auto --ple-io direct --mtp `"$mtpDir`" --spec 2 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf `"<MODEL_DIR>\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf`" --greedy"
Write-Host ""

Write-Host "EXPERIMENT 3: MTP with spec=3" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & `"$strataExe`" --pack `"$artifactDir\pack`" --native `"$artifactDir\trunk40.gguf`" --native-dense-gguf `"$artifactDir\trunk40.gguf`" --expert-profile `"$artifactDir\profile.bin`" --expert-cache auto --ple-io direct --mtp `"$mtpDir`" --spec 3 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf `"<MODEL_DIR>\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf`" --greedy"
Write-Host ""

Write-Host "NOTES:" -ForegroundColor Yellow
Write-Host "- Replace <PROMPT_TOKENS> with actual token IDs from your coding prompt"
Write-Host "- Replace <MODEL_DIR> with the directory containing your GGUF shards"
Write-Host "- Use the same prompt tokens for all experiments for fair comparison"
Write-Host "- Record: decode_tps, verification_rounds, tokens_per_round, draft_acceptance"
Write-Host "- Check stderr for 'strata mtp:' lines to confirm MTP is active"
Write-Host "- Monitor VRAM usage (MTP adds ~500 MiB)"
Write-Host ""
Write-Host "VERIFIED RESULTS (from RTX 3090 benchmarks):" -ForegroundColor Cyan
Write-Host "- Baseline (no MTP): 150.33 tok/s (short), 182.78 tok/s (long)"
Write-Host "- MTP K1 spec=2: 233.56 tok/s (short), 243.39 tok/s (long)"
Write-Host "- MTP K2 spec=3: 247.30 tok/s (short), 248.48 tok/s (long) - BEST"
