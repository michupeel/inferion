<#
.SYNOPSIS
Reproducible inference benchmark suite for Qwen4-35B-A3B on RTX 3090 (SM86).

.DESCRIPTION
Executes a matrix of generation lengths and prompt lengths with fixed-length
performance mode (no EOS stopping), greedy sampling, single GPU, PLE direct I/O,
expert cache auto, and three repetitions per configuration.

Compatible with Windows PowerShell 5.1.
This script is designed for manual execution by the maintainer after shutting
down the development backend. It never runs automatically during agent sessions.

USAGE:
  .\scripts\benchmark-inference.ps1 -ModelPath "D:\models\Qwen4-35B-A3B-UD-Q4_K_S"
  .\scripts\benchmark-inference.ps1 -ModelPath "..." -QuickTest
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [int]$DeviceId = 0,
    [string]$ExecutablePath = "",
    [switch]$QuickTest,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$resultsDir = Join-Path $repoRoot "benchmarks\results"
$stateFile = Join-Path $repoRoot "benchmarks\state.json"
if (-not (Test-Path -LiteralPath $resultsDir)) {
    New-Item -ItemType Directory -Path $resultsDir -Force | Out-Null
}

$genLengths = @(128, 256, 512, 1024)
$promptSpecs = @(
    @{ Label = "short";  Tokens = 32 },
    @{ Label = "medium"; Tokens = 512 },
    @{ Label = "long";   Tokens = 2048 }
)
$repetitions = if ($QuickTest) { 1 } else { 3 }
if ($QuickTest) { $genLengths = @(128); $promptSpecs = @($promptSpecs[0]) }

function Write-Section([string]$Text) {
    Write-Host ""; Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Get-GpuTelemetry {
    try {
        $raw = & nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem `
            --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $raw) { return $null }
        $p = $raw.Trim() -split ",\s*"
        return @{ MemUsed=[int]$p[0]; MemTotal=[int]$p[1]; TempC=[int]$p[2]; PowerW=[double]$p[3]; SmClk=[int]$p[4]; MemClk=[int]$p[5] }
    } catch { return $null }
}

function Get-HostMemGiB {
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem
        @{ Avail=[math]::Round(($os.FreePhysicalMemory*1KB)/1GB,2); Commit=[math]::Round((($os.TotalVirtualMemorySize-$os.FreeVirtualMemory)*1KB)/1GB,2) }
    } catch { $null }
}

function Parse-EngineMetrics([string[]]$Lines) {
    # Delegate to the shared Python parser so inference and benchmark runs use one
    # canonical implementation instead of divergent inline regexes. The previous inline
    # version anchored patterns with ^ and could not read indented engine output or
    # UTF-16 logs produced by PowerShell redirection.
    $tmp = [System.IO.Path]::GetTempFileName()
    try {
        [System.IO.File]::WriteAllLines($tmp, $Lines)
        $parser = Join-Path $repoRoot "scripts\parse_engine_log.py"
        $json = & python @($parser, $tmp) 2>&1
        if ($LASTEXITCODE -gt 1) {
            Write-Host "  WARNING: shared parser failed (exit $LASTEXITCODE): $json" -ForegroundColor Yellow
            return @{}
        }
        $parsed = $json | ConvertFrom-Json

        $m = @{}
        if ($parsed.detail) {
            $d = $parsed.detail
            if ($d.prefill_tokens) { $m.PrefillTokens = [int]$d.prefill_tokens }
            if ($d.prefill_ms)     { $m.PrefillMs = [double]$d.prefill_ms }
            if ($d.prefill_tps)    { $m.PrefillTps = [double]$d.prefill_tps }
            if ($d.generated_tokens) { $m.DecodeTokens = [int]$d.generated_tokens }
            if ($d.decode_ms)      { $m.DecodeMs = [double]$d.decode_ms }
            if ($d.decode_tps)     { $m.DecodeTps = [double]$d.decode_tps }
            if ($d.finish_reason)  { $m.FinishReason = $d.finish_reason }
            if ($null -ne $d.engine_generated_reported) { $m.EngineGenerated = [int]$d.engine_generated_reported }
            if ($d.draft_acceptance_rate) { $m.DraftAcceptance = [double]$d.draft_acceptance_rate }
            if ($d.mtp_active)     { $m.MtpActive = $true }
            if ($d.mtp_fallback_detected) { $m.MtpFallback = $true }
            $m.OutputTokenCount = [int]$d.output_token_count
            $m.FirstEosIndex = [int]$d.first_eos_index
        }

        # Surface every validation issue so a silent fallback or truncation is visible.
        if ($parsed.issues) {
            foreach ($issue in $parsed.issues) {
                Write-Host "  PARSE ISSUE [$($issue.code)]: $($issue.message)" -ForegroundColor Yellow
            }
        }
        return $m
    } finally {
        Remove-Item $tmp -ErrorAction SilentlyContinue
    }
}
# ============================================================================
# Step 1: Resolve configuration and paths
# ============================================================================
Write-Section "Benchmark Configuration"
$tokenizer = Join-Path $repoRoot "scripts\inference_tokenizer.py"
$strataTools = Join-Path $repoRoot "Strata\terminal\tools"
if (-not (Test-Path -LiteralPath $tokenizer)) { throw "Missing tokenizer: $tokenizer" }
if (-not (Test-Path -LiteralPath (Join-Path $strataTools "qwen4_split_gguf.py"))) { throw "Missing Strata tools" }
$modelDir = if (Test-Path -LiteralPath $ModelPath -PathType Container) { $ModelPath } else { Split-Path -Parent $ModelPath }
$shards = @(Get-ChildItem -LiteralPath $modelDir -Filter "*UD-Q4_K_S-*-of-*.gguf" -File | Sort-Object Name)
if ($shards.Count -ne 2) { throw "Expected two UD-Q4_K_S shards; found $($shards.Count)." }
$shard1 = $shards[0].FullName; $shard2 = $shards[1].FullName
$cacheDir = Join-Path $repoRoot "build-recovery\model-cache"
$json = & python @((Join-Path $repoRoot "scripts\inference_model.py"), "inspect", "--model", $shard1, "--cache", $cacheDir)
if ($LASTEXITCODE -ne 0) { throw "Model inspection failed (exit $LASTEXITCODE)" }
$manifest = $json | ConvertFrom-Json
$artifactDir = Join-Path $cacheDir $manifest.id
$trunkGguf = Join-Path $artifactDir "trunk40.gguf"; $packDir = Join-Path $artifactDir "pack"
if (-not (Test-Path -LiteralPath $trunkGguf)) { throw "Missing trunk40.gguf" }
if ($ExecutablePath) { $strataExe = $ExecutablePath } else { $strataExe = Join-Path $repoRoot "build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" }
if (-not (Test-Path -LiteralPath $strataExe)) { throw "Executable not found: $strataExe" }
$gitRevision = ""; try { $gitRevision = (git -C $repoRoot rev-parse HEAD 2>$null).Trim() } catch {}
$upstreamRevision = ""; try { $upstreamRevision = (git -C (Join-Path $repoRoot "Strata") rev-parse HEAD 2>$null).Trim() } catch {}
Write-Host "Artifact: $artifactDir | Exe: $strataExe"
# ============================================================================
# Step 2: Preflight and dry-run check
# ============================================================================
Write-Section "Preflight Checks"
$mem = Get-HostMemGiB
if ($mem) { Write-Host ("RAM avail: {0:N2} GiB, commit: {1:N2} GiB" -f $mem.Avail, $mem.Commit) }
$gpuTel = Get-GpuTelemetry
if ($gpuTel) { Write-Host ("GPU mem: {0}/{1} MiB, temp: {2} C" -f $gpuTel.MemUsed, $gpuTel.MemTotal, $gpuTel.TempC) }
if ($DryRun) {
    Write-Host "`nDRY RUN -- no GPU execution." -ForegroundColor Yellow
    Write-Host ("Matrix: {0} x {1} x {2} = {3} runs" -f $genLengths.Count, $promptSpecs.Count, $repetitions, ($genLengths.Count*$promptSpecs.Count*$repetitions))
    exit 0
}

# ============================================================================
# Step 3: Execute benchmark matrix
# ============================================================================
$timestamp = Get-Date -Format "yyyy-MM-ddTHH-mm-ss"
$allResults = @(); $runIndex = 0

Write-Section "Executing Benchmark Matrix"
foreach ($genLen in $genLengths) {
    foreach ($ps in $promptSpecs) {
        for ($rep = 1; $rep -le $repetitions; $rep++) {
            $runIndex++
            $label = "gen${genLen}_$($ps.Label)_rep${rep}"
            Write-Host "`n--- Run ${runIndex}: $label ---" -ForegroundColor Yellow
            $preGpu = Get-GpuTelemetry; $preMem = Get-HostMemGiB
            $promptFile = [System.IO.Path]::GetTempFileName()
            $idsFile = [System.IO.Path]::GetTempFileName()
            $metadataFile = [System.IO.Path]::GetTempFileName()
            try {
                $basePrompt = "Explain gravity in one sentence."
                $promptText = if ($ps.Tokens -gt 64) { (($basePrompt+" ")*[math]::Ceiling($ps.Tokens/10)).Substring(0,[math]::Min((($basePrompt+" ")*[math]::Ceiling($ps.Tokens/10)).Length,$ps.Tokens*5)) } else { $basePrompt }
                [System.IO.File]::WriteAllText($promptFile, $promptText, [System.Text.UTF8Encoding]::new($false))
                & python @($tokenizer,"encode","--model",$shard1,"--strata-root",(Join-Path $repoRoot "Strata"),"--ids-file",$idsFile,"--prompt-file",$promptFile,"--metadata-file",$metadataFile)
                if ($LASTEXITCODE -ne 0) { throw "Tokenization failed (exit $LASTEXITCODE)" }
                $meta = Get-Content $metadataFile | ConvertFrom-Json
                $tokenIds = (Get-Content $idsFile -Raw).Trim()
                $actualPt = $meta.prompt_tokens
                Write-Host "  Prompt tokens: $actualPt (target: $($ps.Tokens))"
                $ctxSize = [math]::Max(4096, $actualPt + $genLen + 256)
                $strataArgs = @("--pack",(Join-Path $artifactDir "pack"),"--native",$trunkGguf,"--native-dense-gguf",$trunkGguf,"--expert-profile",(Join-Path $artifactDir "profile.bin"),"--expert-cache","auto","--ple-io","direct","--spec","2","--prefill","256","--tokens",$tokenIds,"--max-new","$genLen","--max-context","$ctxSize","--gpu","$DeviceId","--ple-gguf",$shard2,"--greedy")
                $t0 = Get-Date; $prevEA = $ErrorActionPreference
                try { $ErrorActionPreference="Continue"; $engineOut = & $strataExe @strataArgs 2>&1; $ec = $LASTEXITCODE }
                finally { $ErrorActionPreference = $prevEA }
                $t1 = Get-Date; $wallSec = ($t1-$t0).TotalSeconds
                $postGpu = Get-GpuTelemetry; $postMem = Get-HostMemGiB
                $metrics = Parse-EngineMetrics $engineOut
                $logFile = Join-Path $resultsDir "bench_${label}_${timestamp}.log"
                $engineOut | Out-File -FilePath $logFile -Encoding utf8

                $result = [pscustomobject]@{
                    RunIndex=$runIndex; ConfigLabel=$label; Timestamp=(Get-Date).ToString("o")
                    GenerationLength=$genLen; PromptSpec=$ps.Label; TargetPromptTokens=$ps.Tokens; ActualPromptTokens=$actualPt
                    Repetition=$rep; WallSeconds=[math]::Round($wallSec,2); EngineExitCode=$ec
                    PrefillTokens=$(if($metrics.PrefillTokens){$metrics.PrefillTokens}else{$null})
                    PrefillMs=$(if($metrics.PrefillMs){$metrics.PrefillMs}else{$null})
                    PrefillTps=$(if($metrics.PrefillTps){$metrics.PrefillTps}else{$null})
                    DecodeTokens=$(if($metrics.DecodeTokens){$metrics.DecodeTokens}else{$null})
                    DecodeMs=$(if($metrics.DecodeMs){$metrics.DecodeMs}else{$null})
                    DecodeTps=$(if($metrics.DecodeTps){$metrics.DecodeTps}else{$null})
                    FinishReason=$(if($metrics.FinishReason){$metrics.FinishReason}else{$null})
                    EngineGenerated=$(if($metrics.EngineGenerated){$metrics.EngineGenerated}else{$null})
                    OutputTokenCount=$(if($metrics.OutputTokenCount){$metrics.OutputTokenCount}else{$null})
                    FirstEosIndex=$(if($metrics.FirstEosIndex -ge 0){$metrics.FirstEosIndex}else{$null})
                    ExpertCacheSlots=$(if($metrics.ExpertCacheSlots){$metrics.ExpertCacheSlots}else{$null})
                    DraftAcceptance=$(if($metrics.DraftAcceptance){$metrics.DraftAcceptance}else{$null})
                    PreGpuMemMiB=$(if($preGpu){$preGpu.MemUsed}else{$null}); PostGpuMemMiB=$(if($postGpu){$postGpu.MemUsed}else{$null})
                    PreGpuTempC=$(if($preGpu){$preGpu.TempC}else{$null}); PostGpuTempC=$(if($postGpu){$postGpu.TempC}else{$null})
                    GitRevision=$gitRevision; UpstreamRevision=$upstreamRevision
                    EngineArguments=($strataArgs -join " "); LogFile=$logFile
                }
                $allResults += $result
                $dtStr = if($metrics.DecodeTps){"{0:N2}" -f $metrics.DecodeTps}else{"N/A"}
                Write-Host "  Decode: $dtStr tok/s | Exit: $ec"
            } catch {
                Write-Host "  ERROR: $_" -ForegroundColor Red
                $allResults += [pscustomobject]@{ RunIndex=$runIndex; ConfigLabel=$label; Error="$_"; EngineExitCode=-1 }
            } finally { Remove-Item $promptFile,$idsFile,$metadataFile -ErrorAction SilentlyContinue }
        }
    }
}

# ============================================================================
# Step 4: Save results and update state
# ============================================================================
Write-Section "Saving Results"
$resultsJson = Join-Path $resultsDir "benchmark_${timestamp}.json"
$summaryObj = [pscustomobject]@{ Timestamp=(Get-Date).ToString("o"); GitRevision=$gitRevision; UpstreamRevision=$upstreamRevision
    ModelPath=$ModelPath; ArtifactId=$manifest.id; ExecutablePath=$strataExe
    GenLengths=$genLengths; PromptSpecs=($promptSpecs|ForEach-Object{$_.Label}); Repetitions=$repetitions; TotalRuns=$allResults.Count; Results=$allResults }
$summaryObj | ConvertTo-Json -Depth 5 | Out-File -FilePath $resultsJson -Encoding utf8
Write-Host "Results: $resultsJson"
$stateUpdate = @{ last_inference_benchmark=$timestamp; git_commit=$gitRevision; upstream_commit=$upstreamRevision; benchmark_results=$resultsJson; total_runs=$allResults.Count; status="completed" }
$existingState = @{}; if (Test-Path -LiteralPath $stateFile) { try { $existingState = Get-Content $stateFile | ConvertFrom-Json } catch {} }
$merged = @{}; foreach($p in $existingState.PSObject.Properties){$merged[$p.Name]=$p.Value}; foreach($k in $stateUpdate.Keys){$merged[$k]=$stateUpdate[$k]}
$merged | ConvertTo-Json -Depth 3 | Out-File -FilePath $stateFile -Encoding utf8

# ============================================================================
# Step 5: Summary
# ============================================================================
Write-Section "Benchmark Summary"
$ok = @($allResults | Where-Object { $_.EngineExitCode -eq 0 }); $fail = @($allResults | Where-Object { $_.EngineExitCode -ne 0 })
Write-Host ("Total: {0} | OK: {1} | Failed: {2}" -f $allResults.Count, $ok.Count, $fail.Count)
if ($ok.Count -gt 0) {
    $dv = @($ok | Where-Object { $_.DecodeTps } | ForEach-Object { $_.DecodeTps })
    if ($dv.Count -gt 0) { $s=$dv|Sort-Object; Write-Host ("Decode: median {0:N2} tok/s" -f $s[[math]::Floor($s.Count/2)]) }
}
Write-Host "`nBenchmark complete." -ForegroundColor Green