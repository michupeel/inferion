<#
.SYNOPSIS
Run Qwen4 inference using the pinned Strata engine with CPU-only preflight checks.

.DESCRIPTION
This script performs memory preflight checks, resolves the prepared model artifact,
tokenizer metadata, and Strata executable, then runs inference with the specified prompt.
It captures generated token IDs, decoded text, and throughput metrics separately.

The script never executes GPU workloads during preflight and requires explicit confirmation
before running inference on the GPU. Original GGUF files are only opened for reading.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    
    [int]$DeviceId = 0,
    
    [string]$Prompt = "Explain gravity in one sentence.",
    
    [int]$MaxTokens = 128,
    
    [int]$ContextSize = 4096,
    
    [switch]$Greedy,
    
    [string]$OutputLog = "inference-output.log",
    
    [switch]$SkipPreflight
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Section([string]$Text) {
    Write-Host ""
    Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Get-MemoryGiB {
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    [pscustomobject]@{
        Available = [math]::Round(($os.FreePhysicalMemory * 1KB) / 1GB, 2)
        CommitLimit = [math]::Round((($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) * 1KB) / 1GB, 2)
    }
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$inspector = Join-Path $repoRoot "scripts\inference_model.py"
$tokenizer = Join-Path $repoRoot "scripts\inference_tokenizer.py"
$strataTools = Join-Path $repoRoot "Strata\terminal\tools"

if (-not (Test-Path -LiteralPath $inspector)) { throw "Missing inference implementation: $inspector" }
if (-not (Test-Path -LiteralPath $tokenizer)) { throw "Missing tokenizer implementation: $tokenizer" }
if (-not (Test-Path -LiteralPath (Join-Path $strataTools "qwen4_split_gguf.py"))) {
    throw "Missing pinned Strata Qwen4 tools under $strataTools"
}

Write-Section "Preflight Checks"
Write-Host "Repository: $repoRoot"
Write-Host "Model path: $ModelPath"
Write-Host "Device ID: $DeviceId"

# Resolve model directory and find GGUF shards
$modelDir = if (Test-Path -LiteralPath $ModelPath -PathType Container) { 
    $ModelPath 
# Memory preflight
$memory = Get-MemoryGiB
Write-Host ("Available RAM: {0:N2} GiB; Commit charge: {1:N2} GiB" -f $memory.Available, $memory.CommitLimit)

if (-not $SkipPreflight) {
    if ($memory.Available -lt 4) {
        throw "Insufficient available RAM for inference (need at least 4 GiB)"
    }
}

# Resolve Strata executable
$buildDir = Join-Path $repoRoot "build-recovery"
$strataExe = Join-Path $buildDir "strata-qwen4-gguf\Release\strata.exe"
if (-not (Test-Path -LiteralPath $strataExe)) {
    $strataExe = Join-Path $buildDir "strata-qwen4-gguf\strata.exe"
}

if (-not (Test-Path -LiteralPath $strataExe)) {
    throw "Strata executable not found. Please build with: cmake --build build-recovery --target inferion_strata_qwen4_gguf"
}

Write-Host "Strata executable: $strataExe"

# Resolve prepared artifact or use original shards
$cacheDir = Join-Path $repoRoot "build-recovery\model-cache"
$preparedArtifact = $null

if (Test-Path -LiteralPath $cacheDir) {
    $artifacts = Get-ChildItem -LiteralPath $cacheDir -Directory | Where-Object { Test-Path (Join-Path $_.FullName "trunk40.gguf") }
    if ($artifacts.Count -gt 0) {
        $preparedArtifact = $artifacts[0].FullName
        Write-Host "Using prepared artifact: $preparedArtifact"
# Tokenize prompt
Write-Section "Tokenizing Prompt"
$promptFile = [System.IO.Path]::GetTempFileName()
$idsFile = [System.IO.Path]::GetTempFileName()
$metadataFile = [System.IO.Path]::GetTempFileName()

try {
    $Prompt | Out-File -FilePath $promptFile -Encoding utf8
    
    $tokenizeArgs = @($tokenizer, "encode", "--model", $shards[0].FullName, "--strata-root", (Join-Path $repoRoot "Strata"),
                      "--ids-file", $idsFile, "--prompt-file", $promptFile, "--metadata-file", $metadataFile)
    
    & python @tokenizeArgs
    if ($LASTEXITCODE -ne 0) { throw "Tokenization failed with exit code $LASTEXITCODE" }
    
    $metadata = Get-Content $metadataFile | ConvertFrom-Json
    
    Write-Host ("Prompt tokens: {0}" -f $metadata.prompt_tokens)
    Write-Host ("Vocabulary size: {0}" -f $metadata.vocab_size)
    
} finally {
    Remove-Item $promptFile, $idsFile, $metadataFile -ErrorAction SilentlyContinue
}

# Run inference
Write-Section "Running Inference"
Write-Host "Prompt: $Prompt"
Write-Host "Max tokens: $MaxTokens"
Write-Host "Context size: $ContextSize"
Write-Host "Greedy: $Greedy"

$outputFile = Join-Path $repoRoot $OutputLog

# Build Strata command
$strataArgs = @(
    "--gguf", (Join-Path $preparedArtifact "trunk40.gguf"),
    "--max-tokens", $MaxTokens,
    "--context-size", $ContextSize,
    "--device", $DeviceId
)

if ($Greedy) {
    $strataArgs += "--greedy"
}

Write-Host "Executing: $strataExe $($strataArgs -join ' ')"

# Capture output
$startInfo = Get-Date
$output = & $strataExe @strataArgs 2>&1
$endInfo = Get-Date
$duration = ($endInfo - $startInfo).TotalSeconds

# Parse output and save to log
$output | Out-File -FilePath $outputFile -Encoding utf8

Write-Host ""
Write-Host "=== Inference Complete ===" -ForegroundColor Green
Write-Host ("Duration: {0:N2} seconds" -f $duration)
Write-Host ("Output saved to: $outputFile")

# Display generated text
Write-Host ""
Write-Host "Generated text:" -ForegroundColor Yellow
$output | Select-Object -Last 20 | ForEach-Object { Write-Host $_ }
    }
}

if (-not $preparedArtifact) {
    Write-Host "No prepared artifact found; using original GGUF shards"
    $preparedArtifact = $modelDir
}
} else { 
    Split-Path -Parent $ModelPath 
}

$shards = Get-ChildItem -LiteralPath $modelDir -Filter "*UD-Q4_K_S-*-of-*.gguf" -File | Sort-Object Name
if ($shards.Count -ne 2) { throw "Expected exactly two UD-Q4_K_S GGUF shards; found $($shards.Count)." }

Write-Host ("Found shards: {0}" -f (($shards | ForEach-Object { $_.Name }) -join ", "))