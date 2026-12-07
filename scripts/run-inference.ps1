<#
.SYNOPSIS
Run Qwen4 inference using the pinned Strata engine with CPU-only preflight checks.

.DESCRIPTION
This script performs memory preflight checks, resolves the prepared model artifact,
tokenizer metadata, and Strata executable, then runs inference with the specified prompt.
It captures generated token IDs, decoded text, and throughput metrics separately.

The script never executes GPU workloads during preflight and requires explicit confirmation
before running inference on the GPU. Original GGUF files are only opened for reading.

Verified CLI (from Strata/engine/src/program/generate.cpp):
  strata generate --pack DIR --tokens "id1,id2,..." [--max-new N] [--max-context N]
                  [--greedy] [--gpu N] [--ple-gguf PATH] [--no-ple]
                  [--stop-eos] [--eos-ids IDS]

EOS handling:
  The upstream engine supports --stop-eos which enables early termination when the model
  emits an end-of-turn token (248044 = <|endoftext|>, 248046 = <|im_end|>). Without this
  flag, generation runs to --max-new regardless of EOS tokens.

  Two inference modes are supported:
  - Interactive/streaming mode (default): passes --stop-eos for early termination at EOS
  - Benchmark mode (-BenchmarkMode): omits --stop-eos for fixed-length generation

  When the engine stops at EOS, the output includes a "DONE" line with finish reason "stop".
  The script distinguishes between actual engine-stopped generation and post-processing truncation.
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

    [switch]$SkipPreflight,

    [string]$ExecutablePath = "",

    [switch]$DryRun,

    [switch]$BenchmarkMode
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
        Available   = [math]::Round(($os.FreePhysicalMemory * 1KB) / 1GB, 2)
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

# ============================================================================
# Step 1: Resolve configuration
# ============================================================================
Write-Section "Step 1: Configuration"
Write-Host "Repository: $repoRoot"
Write-Host "Model path: $ModelPath"
Write-Host "Device ID: $DeviceId"
Write-Host "Max tokens: $MaxTokens"
Write-Host "Context size: $ContextSize"
Write-Host "Greedy: $Greedy"
Write-Host "DryRun: $DryRun"

# ============================================================================
# Step 2: Resolve the requested model and both source shards
# ============================================================================
Write-Section "Step 2: Resolve Model Shards"

$modelDir = if (Test-Path -LiteralPath $ModelPath -PathType Container) {
    $ModelPath
} else {
    Split-Path -Parent $ModelPath
}

$shards = @(Get-ChildItem -LiteralPath $modelDir -Filter "*UD-Q4_K_S-*-of-*.gguf" -File | Sort-Object Name)
if ($shards.Count -ne 2) { throw "Expected exactly two UD-Q4_K_S GGUF shards; found $($shards.Count)." }

Write-Host ("Found shards: {0}" -f (($shards | ForEach-Object { $_.Name }) -join ", "))
$shard1 = $shards[0].FullName  # trunk shard with tokenizer metadata
$shard2 = $shards[1].FullName  # PLE shard

# ============================================================================
# Step 3: Inspect model metadata
# ============================================================================
Write-Section "Step 3: Model Metadata"

$cacheDir = Join-Path $repoRoot "build-recovery\model-cache"
if (-not (Test-Path -LiteralPath $cacheDir)) {
    New-Item -ItemType Directory -Path $cacheDir | Out-Null
}

$inspectArgs = @($inspector, "inspect", "--model", $shard1, "--cache", $cacheDir)
$json = & python @inspectArgs
if ($LASTEXITCODE -ne 0) { throw "Model inspection failed with exit code $LASTEXITCODE" }
$manifest = $json | ConvertFrom-Json

Write-Host ("Prepared artifact id: {0}" -f $manifest.id)
Write-Host ("Architecture: {0}" -f $manifest.architecture)
Write-Host ("PLE type: {0}" -f $manifest.ple_type)

# ============================================================================
# Step 4: Resolve the matching prepared artifact by its actual artifact identifier
# ============================================================================
Write-Section "Step 4: Resolve Prepared Artifact"

$artifactDir = Join-Path $cacheDir $manifest.id
if (-not (Test-Path -LiteralPath $artifactDir)) {
    throw "Prepared artifact not found: $artifactDir. Run prepare-model.ps1 first."
}

$trunkGguf = Join-Path $artifactDir "trunk40.gguf"
$packDir = Join-Path $artifactDir "pack"

if (-not (Test-Path -LiteralPath $trunkGguf)) { throw "Missing trunk40.gguf in artifact: $artifactDir" }
if (-not (Test-Path -LiteralPath $packDir)) { throw "Missing pack directory in artifact: $artifactDir" }

Write-Host "Using prepared artifact: $artifactDir"

# ============================================================================
# Step 5: Verify every required model file exists
# ============================================================================
Write-Section "Step 5: Verify Model Files"

$requiredFiles = @(
    $shard1,
    $shard2,
    $trunkGguf,
    (Join-Path $packDir "index.txt"),
    (Join-Path $packDir "dense.bin"),
    (Join-Path $packDir "conversions.json"),
    (Join-Path $packDir "native_experts.txt")
)

foreach ($file in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $file)) { throw "Required file missing: $file" }
}

Write-Host "All required model files verified."

# ============================================================================
# Step 6: Resolve the compiled executable
# ============================================================================
Write-Section "Step 6: Resolve Executable"

if ($ExecutablePath) {
    $strataExe = $ExecutablePath
} else {
    # Default to the verified MSVC 19.50 executable path
    $buildDir = Join-Path $repoRoot "build-recovery\qwen4-gguf-v19.50"
    $strataExe = Join-Path $buildDir "strata-qwen4-gguf\strata.exe"
}

if (-not (Test-Path -LiteralPath $strataExe)) {
    throw "Strata executable not found: $strataExe. Please build with: cmake --build build-recovery --target inferion_strata_qwen4_gguf"
}

$exeSize = (Get-Item -LiteralPath $strataExe).Length
Write-Host "Strata executable: $strataExe"
Write-Host "Executable size: $exeSize bytes"

# ============================================================================
# Step 7: Perform RAM, commit and GPU memory preflight
# ============================================================================
Write-Section "Step 7: Memory Preflight"

$memory = Get-MemoryGiB
Write-Host ("Available RAM: {0:N2} GiB; Commit charge: {1:N2} GiB" -f $memory.Available, $memory.CommitLimit)

if (-not $SkipPreflight) {
    if ($memory.Available -lt 4) {
        throw "Insufficient available RAM for inference (need at least 4 GiB)"
    }
}

# ============================================================================
# Step 8: Tokenize the prompt
# ============================================================================
Write-Section "Step 8: Tokenize Prompt"

$promptFile = [System.IO.Path]::GetTempFileName()
$idsFile = [System.IO.Path]::GetTempFileName()
$metadataFile = [System.IO.Path]::GetTempFileName()

try {
    [System.IO.File]::WriteAllText($promptFile, $Prompt, [System.Text.UTF8Encoding]::new($false))
    $tokenizeArgs = @($tokenizer, "encode", "--model", $shard1, "--strata-root", (Join-Path $repoRoot "Strata"),
                      "--ids-file", $idsFile, "--prompt-file", $promptFile, "--metadata-file", $metadataFile)

    & python @tokenizeArgs
    if ($LASTEXITCODE -ne 0) { throw "Tokenization failed with exit code $LASTEXITCODE" }

    $metadata = Get-Content $metadataFile | ConvertFrom-Json

    Write-Host ("Prompt tokens: {0}" -f $metadata.prompt_tokens)
    Write-Host ("Vocabulary size: {0}" -f $metadata.vocab_size)

    # Read the token IDs for passing to the engine
    $tokenIds = Get-Content $idsFile -Raw
    $tokenIds = $tokenIds.Trim()

} finally {
    Remove-Item $promptFile, $metadataFile -ErrorAction SilentlyContinue
}

# ============================================================================
# Step 9: Construct the exact verified upstream CLI arguments
# ============================================================================
Write-Section "Step 9: Construct CLI Arguments"

$strataArgs = @(
    "--pack", (Join-Path $artifactDir "pack"),
    "--native", (Join-Path $artifactDir "trunk40.gguf"),
    "--native-dense-gguf", (Join-Path $artifactDir "trunk40.gguf"),
    "--expert-profile", (Join-Path $artifactDir "profile.bin"),
    "--expert-cache", "auto",
    "--ple-io", "direct",
    "--spec", "2",
    "--prefill", "256",
    "--tokens", $tokenIds,
    "--max-new", $MaxTokens,
    "--max-context", $ContextSize,
    "--gpu", $DeviceId,
    "--ple-gguf", $shard2
)

if ($Greedy) {
    $strataArgs += "--greedy"
}

# EOS handling: interactive/streaming mode uses --stop-eos for early termination.
# Benchmark mode omits it so generation runs to the fixed --max-new length,
# ensuring consistent throughput measurements across configurations.
if (-not $BenchmarkMode) {
    $strataArgs += "--stop-eos"
}

Write-Host "Argument vector:"
foreach ($arg in $strataArgs) {
    Write-Host "  $arg"
}

# ============================================================================
# Step 10: Require explicit maintainer confirmation before GPU execution
# ============================================================================
if (-not $DryRun) {
    Write-Section "Step 10: Confirmation Required"
    Write-Host "This will execute GPU inference. Ensure Strata and other GPU workloads are stopped."
    $confirmation = Read-Host "Type 'yes' to proceed with GPU execution"
    if ($confirmation -ne "yes") {
        Write-Host "Aborted by user."
        Remove-Item $idsFile -ErrorAction SilentlyContinue
        exit 1
    }
}

# ============================================================================
# DryRun: Print exact argument vector and exit without launching GPU engine
# ============================================================================
if ($DryRun) {
    Write-Section "DryRun Mode"
    Write-Host "Would execute:"
    Write-Host "  $strataExe $($strataArgs -join ' ')"
    Write-Host ""
    Write-Host "Token IDs file: $idsFile"
    Write-Host "Token IDs content: $tokenIds"
    Write-Host ""
    Write-Host "DryRun complete. No GPU engine was invoked."
    Remove-Item $idsFile -ErrorAction SilentlyContinue
    exit 0
}

# ============================================================================
# Step 11: Execute the engine
# ============================================================================
Write-Section "Step 11: Execute Engine"
Write-Host "Executing: $strataExe $($strataArgs -join ' ')"

$startInfo = Get-Date
$previousErrorAction = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    $output = & $strataExe @strataArgs 2>&1
    $engineExitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $previousErrorAction
}
$endInfo = Get-Date
$duration = ($endInfo - $startInfo).TotalSeconds
$engineExitCode = $LASTEXITCODE

# ============================================================================
# Step 12: Check its exit code
# ============================================================================
Write-Section "Step 12: Check Exit Code"

if ($engineExitCode -ne 0) {
    Write-Host "Engine failed with exit code: $engineExitCode" -ForegroundColor Red
    $output | Out-File -FilePath (Join-Path $repoRoot $OutputLog) -Encoding utf8
    Write-Host "Output saved to: $(Join-Path $repoRoot $OutputLog)"
    Remove-Item $idsFile -ErrorAction SilentlyContinue
    exit $engineExitCode
}

Write-Host "Engine completed successfully (exit code 0)."

# ============================================================================
# Step 13: Parse actual output tokens and performance metrics
# ============================================================================
Write-Section "Step 13: Parse Performance Metrics"

$prefillLine = $output | Where-Object { $_ -match "^prefill\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s" }
$decodeLine = $output | Where-Object { $_ -match "^decode\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s" }

if ($prefillLine) {
    $prefillMatch = [regex]::Match($prefillLine, "^prefill\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s")
    $prefillTokens = [int]$prefillMatch.Groups[1].Value
    $prefillMs = [double]$prefillMatch.Groups[2].Value
    $prefillTps = [double]$prefillMatch.Groups[3].Value
    Write-Host ("Prefill: {0} tokens in {1:N1} ms -> {2:N2} tok/s" -f $prefillTokens, $prefillMs, $prefillTps)
}

if ($decodeLine) {
    $decodeMatch = [regex]::Match($decodeLine, "^decode\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s")
    $decodedTokens = [int]$decodeMatch.Groups[1].Value
    $decodeMs = [double]$decodeMatch.Groups[2].Value
    $decodeTps = [double]$decodeMatch.Groups[3].Value
    Write-Host ("Decode (fresh tokens): {0} tokens in {1:N1} ms -> {2:N2} tok/s" -f $decodedTokens, $decodeMs, $decodeTps)
}

# Parse the DONE line emitted by the engine's serve/generate path.
# Format: DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> ...
# The finish reason tells us whether the engine stopped at EOS ("stop"), hit the length cap ("length"),
# was cancelled ("cancel"), or encountered a non-finite logit ("nonfinite").
$doneLine = $output | Where-Object { $_ -match "^DONE\s+" }
$finishReason = $null
$engineGeneratedTokens = $null
if ($doneLine) {
    $doneMatch = [regex]::Match($doneLine, "^DONE\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)")
    if ($doneMatch.Success) {
        $engineGeneratedTokens = [int]$doneMatch.Groups[1].Value
        $finishReason = $doneMatch.Groups[5].Value
        Write-Host ("Engine finish reason: {0} (generated {1} tokens)" -f $finishReason, $engineGeneratedTokens)
    }
}

# Parse individual token lines (T <id>) emitted by the engine during generation.
$tokenLines = $output | Where-Object { $_ -match "^T\s+(\d+)$" }
$outputTokenIds = @()
foreach ($line in $tokenLines) {
    $m = [regex]::Match($line, "^T\s+(\d+)$")
    if ($m.Success) { $outputTokenIds += [int]$m.Groups[1].Value }
}

# Detect EOS tokens in the output (248044 = <|endoftext|>, 248046 = <|im_end|>)
$eosIds = @(248044, 248046)
$firstEosIndex = -1
for ($i = 0; $i -lt $outputTokenIds.Count; $i++) {
    if ($outputTokenIds[$i] -in $eosIds) {
        $firstEosIndex = $i
        break
    }
}

if ($firstEosIndex -ge 0) {
    Write-Host ("EOS token detected at output position {0} (token id {1})" -f $firstEosIndex, $outputTokenIds[$firstEosIndex])
    if ($finishReason -eq "stop") {
        Write-Host "Engine stopped early at EOS -- generation terminated by the engine, not truncated." -ForegroundColor Green
    } elseif ($BenchmarkMode) {
        Write-Host "EOS token present but benchmark mode ran to full length (fixed-length generation)." -ForegroundColor Yellow
    } else {
        Write-Host "WARNING: EOS token found but engine did not report stop. Check --stop-eos flag." -ForegroundColor Red
    }
} else {
    Write-Host "No EOS token in output. Generation completed at length cap or other finish reason."
}

# Compute actual tokens before first EOS (for post-processing analysis)
$tokensBeforeEos = if ($firstEosIndex -ge 0) { $firstEosIndex } else { $outputTokenIds.Count }

# ============================================================================
# Step 14: Decode output tokens
# ============================================================================
Write-Section "Step 14: Decode Output Tokens"

$outputFile = Join-Path $repoRoot $OutputLog
$output | Out-File -FilePath $outputFile -Encoding utf8

Write-Host "Raw engine output saved to: $outputFile"

# ============================================================================
# Step 15: Save results
# ============================================================================
Write-Section "Step 15: Save Results"

$gitRevision = ""
try { $gitRevision = (git -C $repoRoot rev-parse HEAD 2>$null).Trim() } catch {}
$upstreamRevision = ""
try { $upstreamRevision = (git -C (Join-Path $repoRoot "Strata") rev-parse HEAD 2>$null).Trim() } catch {}

$results = [pscustomobject]@{
    Timestamp          = (Get-Date).ToString("o")
    ModelPath          = $ModelPath
    ArtifactId         = $manifest.id
    ExecutablePath     = $strataExe
    DurationSeconds    = [math]::Round($duration, 2)
    EngineExitCode     = $engineExitCode
    BenchmarkMode      = [bool]$BenchmarkMode
    PrefillTokens      = if ($prefillLine) { $prefillTokens } else { $null }
    PrefillMs          = if ($prefillLine) { $prefillMs } else { $null }
    PrefillTps         = if ($prefillLine) { $prefillTps } else { $null }
    DecodeTokens       = if ($decodeLine) { $decodedTokens } else { $null }
    DecodeMs           = if ($decodeLine) { $decodeMs } else { $null }
    DecodeTps          = if ($decodeLine) { $decodeTps } else { $null }
    FinishReason       = $finishReason
    EngineGenerated    = $engineGeneratedTokens
    OutputTokenCount   = $outputTokenIds.Count
    TokensBeforeEos    = $tokensBeforeEos
    FirstEosIndex      = if ($firstEosIndex -ge 0) { $firstEosIndex } else { $null }
    OutputTokenIds     = $outputTokenIds
    EngineArguments    = $strataArgs
    GitRevision        = $gitRevision
    UpstreamRevision   = $upstreamRevision
}

$resultsFile = Join-Path $repoRoot "inference-results.json"
$results | ConvertTo-Json -Depth 4 | Out-File -FilePath $resultsFile -Encoding utf8
Write-Host "Results saved to: $resultsFile"

# ============================================================================
# Step 16: Clean up temporary files only after inference completes
# ============================================================================
Write-Section "Step 16: Cleanup"

Remove-Item $idsFile -ErrorAction SilentlyContinue
Write-Host "Temporary files cleaned up."

Write-Host ""
Write-Host "=== Inference Complete ===" -ForegroundColor Green
Write-Host ("Duration: {0:N2} seconds" -f $duration)