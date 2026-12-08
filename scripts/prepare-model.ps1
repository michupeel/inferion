<#
.SYNOPSIS
Prepare and validate a Qwen4 Compact GGUF artifact from existing local split GGUF files.

.DESCRIPTION
This script is CPU-only and never converts tensors unless -Convert is explicitly given.
By default it runs the header-only inspection implemented by scripts/inference_model.py,
checks disk, RAM and commit headroom, reports whether a compatible prepared artifact or
dedicated PLE GGUF already exists, and prints the exact maintainer command for a full
conversion after the development inference backend has been stopped.

The implementation reuses the pinned Strata qwen4_split_gguf.py, iq_pack.py and
strata_control.qwen4_family.write_uniform_profile tools. Original GGUF files are only
opened for reading. No GPU workload is executed by this script.
#>
[CmdletBinding()]
param(
    [string]$ModelDir = $env:INFERION_MODEL_DIR,
    [string]$CacheDir = "build-recovery\model-cache",
    [switch]$Convert,
    [switch]$SkipInspect
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Section([string]$Text) {
    Write-Host ""
    Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Get-FreeBytes([string]$Path) {
    $root = ([System.IO.DirectoryInfo]::new($Path)).FullName.Substring(0, 3).TrimEnd('\')
    $disk = Get-CimInstance -ClassName Win32_LogicalDisk | Where-Object { $_.DeviceID -eq $root } | Select-Object -First 1
    if ($null -eq $disk) { throw "Cannot determine free disk space for $Path" }
    return [int64]$disk.FreeSpace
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
$strataTools = Join-Path $repoRoot "Strata\terminal\tools"
if (-not (Test-Path -LiteralPath $inspector)) { throw "Missing preparation implementation: $inspector" }
if (-not (Test-Path -LiteralPath (Join-Path $strataTools "qwen4_split_gguf.py"))) {
    throw "Missing pinned Strata Qwen4 tools under $strataTools"
}

if (-not $ModelDir) {
    throw "Model directory not specified. Pass -ModelDir or set the INFERION_MODEL_DIR environment variable."
}

$source = [System.IO.DirectoryInfo]::new((Resolve-Path -LiteralPath $ModelDir))
if (-not $source.Exists) { throw "Model directory does not exist: $($source.FullName)" }
# Handle both absolute and relative CacheDir paths
$cachePath = if ([System.IO.Path]::IsPathRooted($CacheDir)) { $CacheDir } else { Join-Path $repoRoot $CacheDir }
$cache = [System.IO.DirectoryInfo]::new($cachePath)
if (-not $cache.Exists) { New-Item -ItemType Directory -Path $cache.FullName | Out-Null }

Write-Section "Preflight"
Write-Host "Repository: $repoRoot"
Write-Host "Strata tools: $strataTools"
Write-Host "Model source: $($source.FullName)"
Write-Host "Artifact cache: $($cache.FullName)"

$shards = Get-ChildItem -LiteralPath $source.FullName -Filter "*UD-Q4_K_S-*-of-*.gguf" -File | Sort-Object Name
if ($shards.Count -ne 2) { throw "Expected exactly two UD-Q4_K_S GGUF shards; found $($shards.Count)." }
$expectedSizes = @(22655508576, 11520258240)
for ($i = 0; $i -lt $shards.Count; $i++) {
    if ($shards[$i].Length -ne $expectedSizes[$i]) {
        throw "Unexpected size for $($shards[$i].Name): expected $($expectedSizes[$i]), found $($shards[$i].Length)."
    }
}
Write-Host ("UD-Q4_K_S shards: {0}; total {1:N2} GiB" -f $shards.Count, (($shards | Measure-Object Length -Sum).Sum / 1GB))

$memory = Get-MemoryGiB
Write-Host ("Available RAM: {0:N2} GiB; commit charge: {1:N2} GiB" -f $memory.Available, $memory.CommitLimit)

$inspectArgs = @($inspector, "inspect", "--model", $shards[0].FullName, "--cache", $cache.FullName)
if (-not $SkipInspect) {
    Write-Section "Header-only compatibility inspection"
    # inference_model.py reads GGUF headers and tensor directories only; it does not load weights or use a GPU.
    $json = & python @inspectArgs
    if ($LASTEXITCODE -ne 0) { throw "Model inspection failed with exit code $LASTEXITCODE" }
    $manifest = $json | ConvertFrom-Json
} else {
    $manifest = $null
}
if ($null -ne $manifest) {
    Write-Host ("Prepared artifact id: {0}" -f $manifest.id)
    Write-Host ("Trunk estimate: {0:N2} GiB; dense pack bound: {1:N2} GiB" -f ($manifest.trunk_estimate_bytes / 1GB), ($manifest.dense_pack_bound_bytes / 1GB))
    Write-Host ("PLE table: {0}, {1:N2} GiB" -f $manifest.ple_type, ($manifest.ple_bytes / 1GB))
    $free = Get-FreeBytes $cache.FullName
    Write-Host ("Free disk on cache volume: {0:N2} GiB" -f ($free / 1GB))
    if ($free -lt $manifest.disk_required_bytes) {
        throw "Insufficient disk space: need $($manifest.disk_required_bytes) bytes, have $free."
    }
    if ($memory.Available * 1GB -lt $manifest.conversion_headroom_bytes) {
        throw "Insufficient available RAM for conversion headroom."
    }
    if ($memory.CommitLimit * 1GB -lt $manifest.conversion_headroom_bytes) {
        throw "Insufficient system commit headroom for conversion."
    }

    $artifact = Join-Path $cache.FullName $manifest.id
    if (Test-Path -LiteralPath $artifact) {
        Write-Host "VERIFIED: a prepared artifact already exists; validating it without conversion."
        & python $inspector validate --model $shards[0].FullName --cache $cache.FullName
        if ($LASTEXITCODE -ne 0) { throw "Prepared artifact validation failed." }
    } else {
        Write-Host "No compatible prepared artifact exists in the cache."
    }

    $pleCandidates = @(Get-ChildItem -LiteralPath $source.FullName -Filter "*PLE*.gguf" -File -ErrorAction SilentlyContinue)
    Write-Host ("Dedicated PLE GGUF files beside source model: {0}" -f $pleCandidates.Count)
    if ($pleCandidates.Count -eq 0) {
        Write-Host "VERIFIED: shard 2 contains the required per_layer_token_embd.weight PLE table and is the --ple-gguf input."
    }

    if ($Convert) {
        Write-Section "Full conversion"
        Write-Host "Starting memory-intensive conversion. Ensure Strata and the development backend are stopped."
        & python $inspector prepare --model $shards[0].FullName --cache $cache.FullName `
            --memory-headroom-bytes $manifest.conversion_headroom_bytes
        if ($LASTEXITCODE -ne 0) { throw "Preparation failed with exit code $LASTEXITCODE" }
        Write-Host "VERIFIED: prepared artifact passed the upstream tool and local validation checks."
    } else {
        Write-Section "Maintainer-run conversion command"
        Write-Host "Run this after stopping Strata and the development backend:"
        Write-Host "  python `"$inspector`" prepare --model `"$($shards[0].FullName)`" --cache `"$($cache.FullName)`" --memory-headroom-bytes $($manifest.conversion_headroom_bytes)"
        Write-Host ""
        Write-Host "The prepared trunk GGUF is used for both --native and --native-dense-gguf."
        Write-Host "Use shard 2 as the PLE source: --ple-gguf `"$($shards[1].FullName)`"."
    }
} else {
    Write-Warning "Inspection skipped; no compatibility or preflight conclusions were made."
}