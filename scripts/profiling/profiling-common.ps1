<#
.SYNOPSIS
Resolve and validate every path/artifact the Phase 5 profiling scripts need.

.DESCRIPTION
Dot-source this file from other profiling scripts. It resolves the repository root,
the production executable, model artifact directories and profiler executables
without executing any GPU workload. All paths are overridable through environment
variables so no private absolute path is ever hardcoded:

    INFERION_STRATA_EXE     production strata.exe (default: build-recovery layout)
    INFERION_ARTIFACT_DIR   prepared model artifact directory
    INFERION_MTP_DIR        MTP draft artifact directory
    INFERION_MODEL_DIR      directory with the two UD-Q4_K_S GGUF shards
    INFERION_PROMPT_IDS     file with comma-separated prompt token ids
    INFERION_RESULTS_DIR    profiling output directory (default: benchmarks/results/profiling)
    NSYS_EXE / NCU_EXE      profiler overrides

Preflight helpers check GPU idleness, VRAM/RAM/commit headroom and refuse to run
when the development backend may still own the GPU. They never stop any process.
#>

Set-StrictMode -Version Latest

function Get-InferionRepoRoot {
    return (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
}

function Resolve-InferionProfilingPaths {
    param([string]$RepoRoot = (Get-InferionRepoRoot))

    $paths = [ordered]@{}
    $paths.RepoRoot = $RepoRoot
    $paths.StrataExe = if ($env:INFERION_STRATA_EXE) { $env:INFERION_STRATA_EXE }
        else { Join-Path $RepoRoot "build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe" }
    $paths.ArtifactDir = if ($env:INFERION_ARTIFACT_DIR) { $env:INFERION_ARTIFACT_DIR }
        else { Join-Path $RepoRoot "build-recovery\model-cache\b6655e2d1da0d11e250f" }
    $paths.MtpDir = if ($env:INFERION_MTP_DIR) { $env:INFERION_MTP_DIR }
        else { Join-Path $RepoRoot "build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl" }
    $paths.ModelDir = if ($env:INFERION_MODEL_DIR) { $env:INFERION_MODEL_DIR } else { "" }
    $paths.PromptIds = if ($env:INFERION_PROMPT_IDS) { $env:INFERION_PROMPT_IDS }
        else { Join-Path $RepoRoot "build-recovery\long-coding\prompt-ids.txt" }
    $paths.ResultsDir = if ($env:INFERION_RESULTS_DIR) { $env:INFERION_RESULTS_DIR }
        else { Join-Path $RepoRoot "benchmarks\results\profiling" }

    # PLE shard: second GGUF shard when the model dir is known.
    $paths.PleGguf = ""
    if ($paths.ModelDir -and (Test-Path -LiteralPath $paths.ModelDir)) {
        $shards = @(Get-ChildItem -LiteralPath $paths.ModelDir -Filter "*UD-Q4_K_S-*-of-*.gguf" -File | Sort-Object Name)
        if ($shards.Count -ge 2) { $paths.PleGguf = $shards[1].FullName }
    }

    # Profiler executables (detection only; nothing is executed here).
    $nsysCandidates = @(
        if ($env:NSYS_EXE) { $env:NSYS_EXE }
        "C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.3.2\target-windows-x64\nsys.exe"
        "C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.0\target-windows-x64\nsys.exe"
    )
    $ncuCandidates = @(
        if ($env:NCU_EXE) { $env:NCU_EXE }
        "C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.3.0\target\windows-desktop-win7-x64\ncu.exe"
        "C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.6.0\target\windows-desktop-win7-x64\ncu.exe"
    )
    $paths.NsysExe = $nsysCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    $paths.NcuExe = $ncuCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    return [pscustomobject]$paths
}

function Test-InferionProfilingPreflight {
    param(
        [Parameter(Mandatory)][object]$Paths,
        [switch]$RequireModel,
        [switch]$SkipGpuCheck,
        [int]$DeviceId = 0
    )

    $errors = @()
    if (-not (Test-Path -LiteralPath $Paths.StrataExe)) { $errors += "strata.exe not found: $($Paths.StrataExe)" }
    if (-not (Test-Path -LiteralPath $Paths.ArtifactDir)) { $errors += "artifact dir not found: $($Paths.ArtifactDir)" }
    if (-not (Test-Path -LiteralPath (Join-Path $Paths.ArtifactDir "trunk40.gguf"))) {
        $errors += "trunk40.gguf missing under artifact dir"
    }
    if ($RequireModel) {
        if (-not (Test-InferionModelDirOk $Paths)) { $errors += "model GGUF shards not resolvable (set INFERION_MODEL_DIR)" }
        if (-not (Test-Path -LiteralPath $Paths.PromptIds)) { $errors += "prompt ids file not found: $($Paths.PromptIds)" }
    }


    # Enforce host memory limits, not just display them.
    try {
        $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction Stop

        $ramGiB = [double]$mem.AvailableMBytes / 1024
        $commitHeadroomGiB = (
            [double]$mem.CommitLimit - [double]$mem.CommittedBytes
        ) / 1GB

        if ($ramGiB -lt 32) {
            $errors += "Insufficient physical RAM: $ramGiB GiB available; require 32 GiB."
        }

        if ($commitHeadroomGiB -lt 32) {
            $errors += "Insufficient commit headroom: $commitHeadroomGiB GiB; require 32 GiB."
        }

        Write-Host ("  RAM headroom:    {0:N2} GiB" -f $ramGiB)
        Write-Host ("  Commit headroom: {0:N2} GiB" -f $commitHeadroomGiB)

    } catch {
        $errors += "Cannot verify host memory headroom: $_"
    }

    if (-not $SkipGpuCheck) {
        $nvsmit = Get-Command nvidia-smi -ErrorAction SilentlyContinue

        if (-not $nvsmit) {
            $errors += "nvidia-smi not found; cannot verify GPU state"
        } else {
            $gpuLines = @(
                & nvidia-smi --query-gpu=index,memory.free,memory.total `
                    --format=csv,noheader,nounits 2>$null
            )
            $gpuExit = $LASTEXITCODE

            if ($gpuExit -ne 0 -or $gpuLines.Count -eq 0) {
                $errors += "GPU memory query failed"
            } else {
                $found = $false

                foreach ($line in $gpuLines) {
                    $fields = $line -split ","

                    if ($fields.Count -ne 3) {
                        $errors += "Malformed GPU memory record: $line"
                        continue
                    }

                    $index = 0
                    $free = 0
                    $total = 0

                    if (
                        -not [int]::TryParse($fields[0].Trim(), [ref]$index) -or
                        -not [int]::TryParse($fields[1].Trim(), [ref]$free) -or
                        -not [int]::TryParse($fields[2].Trim(), [ref]$total)
                    ) {
                        $errors += "Unparseable GPU memory record: $line"
                        continue
                    }

                    if ($index -eq $DeviceId) {
                        $found = $true

                        Write-Host "  Target GPU ${index}: ${free}/${total} MiB free"

                        if ($free -lt 20480) {
                            $errors += "GPU $index has only $free MiB free; require 20480 MiB."
                        }
                    }
                }

                if (-not $found) {
                    $errors += "Target GPU $DeviceId not found"
                }
            }

            # WDDM may report graphical applications as compute clients.
            # Reject known inference executables, not desktop applications.
            $computeLines = @(
                & nvidia-smi --query-compute-apps=pid,process_name `
                    --format=csv,noheader,nounits 2>$null
            )
            $computeExit = $LASTEXITCODE

            if ($computeExit -ne 0) {
                $errors += "GPU process query failed"
            } else {
                foreach ($line in $computeLines) {
                    if ($line -match '(?i)(?:^|[\\/,]\s*)(strata|llama-server|llama-cli|ollama|llama|python|pythonw|lms|lmstudio-backend|vllm|koboldcpp|text-generation-launcher|node)(?:\.exe)?\s*$') {
                        $errors += "Potential competing compute process: $line"
                    }
                }
            }

            Write-Host "  WDDM desktop GPU clients are permitted."
            Write-Host "  Maintainer must confirm all inference backends are stopped."
        }
    }

    if ($errors.Count -gt 0) {
        foreach ($e in $errors) { Write-Host "PREFLIGHT ERROR: $e" -ForegroundColor Red }
        return $false
    }
    return $true
}

function Test-InferionModelDirOk {
    param([Parameter(Mandatory)][object]$Paths)
    if (-not $Paths.ModelDir) { return $false }
    if (-not (Test-Path -LiteralPath $Paths.ModelDir)) { return $false }
    $shards = @(Get-ChildItem -LiteralPath $Paths.ModelDir -Filter "*UD-Q4_K_S-*-of-*.gguf" -File)
    return $shards.Count -ge 2
}

function Get-InferionHostHeadroom {
    $os = Get-CimInstance Win32_OperatingSystem
    $availGiB = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    $commitGiB = [math]::Round(($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / 1MB, 2)
    return [pscustomobject]@{ AvailGiB = $availGiB; CommitGiB = $commitGiB }
}

function Write-InferionPreflightReport {
    param([Parameter(Mandatory)][object]$Paths)

    Write-Host "Profiling configuration:" -ForegroundColor Cyan
    Write-Host "  Repository:   $($Paths.RepoRoot)"
    Write-Host "  Executable:   $($Paths.StrataExe)"
    Write-Host "  Artifact:     $($Paths.ArtifactDir)"
    Write-Host "  MTP dir:      $($Paths.MtpDir)"
    Write-Host "  Prompt ids:   $($Paths.PromptIds)"
    Write-Host "  PLE shard:    $(if ($Paths.PleGguf) { $Paths.PleGguf } else { '<unset: INFERION_MODEL_DIR>' })"
    Write-Host "  Results dir:  $($Paths.ResultsDir)"
    Write-Host "  nsys:         $(if ($Paths.NsysExe) { $Paths.NsysExe } else { '<not found>' })"
    Write-Host "  ncu:          $(if ($Paths.NcuExe) { $Paths.NcuExe } else { '<not found>' })"
    $mem = Get-InferionHostHeadroom
    Write-Host ("  RAM avail:    {0:N2} GiB | commit: {1:N2} GiB" -f $mem.AvailGiB, $mem.CommitGiB)
}

function New-InferionProfilingRunDir {
    param(
        [Parameter(Mandatory)][object]$Paths,
        [Parameter(Mandatory)][string]$Label
    )
    if (-not (Test-Path -LiteralPath $Paths.ResultsDir)) {
        New-Item -ItemType Directory -Path $Paths.ResultsDir -Force | Out-Null
    }
    $stamp = Get-Date -Format "yyyy-MM-ddTHH-mm-ss"
    $runDir = Join-Path $Paths.ResultsDir "${Label}_${stamp}"
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    return $runDir
}

function Get-InferionEngineArgs {
    <#
    Builds the reference long-coding engine argument vector (MTP K2/spec 3, no suffix,
    greedy, stop at EOS). Mirrors scripts/prepare-gpu-experiments.ps1
    and the archived run mtp-spec3-no-suffix-2026-12-08T12-55-10.
    #>
    param(
        [Parameter(Mandatory)][object]$Paths,
        [int]$DeviceId = 0,
        [int]$MaxNew = 8192,
        [int]$MaxContext = 16384,
        [switch]$WithoutMtp
    )

    $tokenIds = (Get-Content -LiteralPath $Paths.PromptIds -Raw).Trim()
    $args = @(
        "--pack", (Join-Path $Paths.ArtifactDir "pack"),
        "--native", (Join-Path $Paths.ArtifactDir "trunk40.gguf"),
        "--native-dense-gguf", (Join-Path $Paths.ArtifactDir "trunk40.gguf"),
        "--expert-profile", (Join-Path $Paths.ArtifactDir "profile.bin"),
        "--expert-cache", "auto",
        "--ple-io", "direct",
        "--spec", "3",
        "--suffix-draft", "0",
        "--prefill", "256",
        "--tokens", $tokenIds,
        "--max-new", "$MaxNew",
        "--max-context", "$MaxContext",
        "--gpu", "$DeviceId",
        "--greedy",
        "--stop-eos"
    )
    if (-not $WithoutMtp) { $args += @("--mtp", $Paths.MtpDir, "--draft", "mtp") }
    if ($Paths.PleGguf) { $args += @("--ple-gguf", $Paths.PleGguf) }
    return $args
}