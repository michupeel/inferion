# MTP GPU Experiment Preparation Script
# This script prepares exact commands for manual GPU benchmark execution

Write-Host "=== MTP GPU Experiment Commands ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "PREREQUISITES:" -ForegroundColor Yellow
Write-Host "1. Stop the development backend and Strata inference engine"
Write-Host "2. Ensure RTX 3090 is available (no other GPU workloads)"
Write-Host "3. Verify MTP artifact exists: build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl"
Write-Host ""

$repoRoot = "D:\inferion"
$strataExe = Join-Path $repoRoot "build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe"
$mtpDir = Join-Path $repoRoot "build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl"
$artifactDir = Join-Path $repoRoot "build-recovery\model-cache\b6655e2d1da0d11e250f"
$modelDir = "C:\Users\Michu\.lmstudio\models\unsloth\Qwen4-35B-A3B-GGUF"

Write-Host "EXPERIMENT 1: Baseline (no MTP, suffix speculation only)" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & "" --pack "$artifactDir\pack" --native "$artifactDir\trunk40.gguf" --native-dense-gguf "$artifactDir\trunk40.gguf" --expert-profile "$artifactDir\profile.bin" --expert-cache auto --ple-io direct --spec 2 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf "\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf" --greedy --stop-eos"
Write-Host ""

Write-Host "EXPERIMENT 2: MTP with spec=2 (minimum draft depth)" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & "" --pack "$artifactDir\pack" --native "$artifactDir\trunk40.gguf" --native-dense-gguf "$artifactDir\trunk40.gguf" --expert-profile "$artifactDir\profile.bin" --expert-cache auto --ple-io direct --mtp "" --spec 2 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf "\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf" --greedy --stop-eos"
Write-Host ""

Write-Host "EXPERIMENT 3: MTP with spec=4 (recommended)" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & "" --pack "$artifactDir\pack" --native "$artifactDir\trunk40.gguf" --native-dense-gguf "$artifactDir\trunk40.gguf" --expert-profile "$artifactDir\profile.bin" --expert-cache auto --ple-io direct --mtp "" --spec 4 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf "\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf" --greedy --stop-eos"
Write-Host ""

Write-Host "EXPERIMENT 4: MTP with spec=6 (maximum tested)" -ForegroundColor Green
Write-Host "Command:"
Write-Host "  & "" --pack "$artifactDir\pack" --native "$artifactDir\trunk40.gguf" --native-dense-gguf "$artifactDir\trunk40.gguf" --expert-profile "$artifactDir\profile.bin" --expert-cache auto --ple-io direct --mtp "" --spec 6 --prefill 256 --tokens <PROMPT_TOKENS> --max-new 1024 --max-context 2048 --gpu 0 --ple-gguf "\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf" --greedy --stop-eos"
Write-Host ""

Write-Host "NOTES:" -ForegroundColor Yellow
Write-Host "- Replace <PROMPT_TOKENS> with actual token IDs from your coding prompt"
Write-Host "- Use the same prompt tokens for all experiments for fair comparison"
Write-Host "- Record: decode_tps, verification_rounds, tokens_per_round, draft_acceptance"
Write-Host "- Check stderr for 'strata mtp:' lines to confirm MTP is active"
Write-Host "- Monitor VRAM usage (MTP adds ~1-2 GiB)"
Write-Host ""
Write-Host "EXPECTED RESULTS:" -ForegroundColor Cyan
Write-Host "- Baseline: ~150 tok/s (verified)"
Write-Host "- MTP spec=2: Target 180-220 tok/s (if draft acceptance > 60%)"
Write-Host "- MTP spec=4: Target 220-280 tok/s (optimal for coding workloads)"
Write-Host "- MTP spec=6: Target 250-300+ tok/s (if acceptance remains high)"
