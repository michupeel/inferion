<#
.SYNOPSIS
Detect installed profiling tools without executing any GPU workload.

.DESCRIPTION
Checks for Nsight Systems, Nsight Compute, CUDA toolkit tools, CUPTI libraries,
NVIDIA driver utilities and (optionally) Windows Performance Recorder. Reports
versions where a CLI answers --version without touching the GPU. Writes a JSON
manifest of the detection result for reproducibility records.

This script is CPU-only by construction: it never launches nsys profile, ncu,
or any CUDA binary. Run it any time, including while the inference backend runs.

USAGE:
    .\scripts\profiling\detect-profiling-tools.ps1 [-OutputJson <path>]
#>
[CmdletBinding()]
param(
    [string]$OutputJson = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "profiling-common.ps1")
$paths = Resolve-InferionProfilingPaths

$result = [ordered]@{}
$result.detected_at = (Get-Date).ToString("o")
$result.host = [ordered]@{
    os = (Get-CimInstance Win32_OperatingSystem).Caption
}

function Try-RunVersion([string]$Exe, [string[]]$VersionArgs) {
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { return $null }
    try {
        $out = & $Exe @VersionArgs 2>&1 | Select-Object -First 3
        return ($out | Out-String).Trim()
    } catch {
        return "present (version query failed: $_)"
    }
}

# --- Nsight Systems -----------------------------------------------------------
$nsysFound = $paths.NsysExe
$result."nsight_systems" = [ordered]@{
    exe = $nsysFound
    version = if ($nsysFound) { Try-RunVersion $nsysFound @("--version") } else { $null }
}

# --- Nsight Compute -----------------------------------------------------------
$ncuFound = $paths.NcuExe
$result."nsight_compute" = [ordered]@{
    exe = $ncuFound
    version = if ($ncuFound) { Try-RunVersion $ncuFound @("--version") } else { $null }
}

# --- CUDA toolkit ---------------------------------------------------------------
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin"
if ($env:CUDA_PATH) { $cudaBin = Join-Path $env:CUDA_PATH "bin" }
$result."cuda_toolkit" = [ordered]@{
    path = $cudaBin
    nvcc = if (Test-Path -LiteralPath (Join-Path $cudaBin "nvcc.exe")) {
        Try-RunVersion (Join-Path $cudaBin "nvcc.exe") @("--version") } else { $null }
}

# --- CUPTI ----------------------------------------------------------------------
$cuptiDirs = @(
    if (Test-Path -LiteralPath $cudaBin) { Join-Path (Split-Path $cudaBin) "extras\CUPTI" }
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\extras\CUPTI"
)
$cupti = $null
foreach ($d in $cuptiDirs) {
    if ($d -and (Test-Path -LiteralPath $d)) {
        $dlls = @(Get-ChildItem -LiteralPath $d -Recurse -Filter "cupti64*.dll" -ErrorAction SilentlyContinue)
        if ($dlls.Count -gt 0) { $cupti = [ordered]@{ dir = $d; libraries = @($dlls | ForEach-Object { $_.Name }) }; break }
    }
}
$result.cupti = $cupti

# --- NVIDIA driver utilities ----------------------------------------------------
$nvsmit = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$result."nvidia_driver" = [ordered]@{
    nvidia_smi = [bool]$nvsmit
    query = if ($nvsmit) {
        try { (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | Out-String).Trim() }
        catch { "query failed" }
    } else { $null }
}

# --- Windows Performance Recorder (optional) ------------------------------------
$wpr = Get-Command wpr -ErrorAction SilentlyContinue
$result."windows_performance_recorder" = [bool]$wpr

# --- Production executable metadata ----------------------------------------------
if (Test-Path -LiteralPath $paths.StrataExe) {
    $exe = Get-Item -LiteralPath $paths.StrataExe
    $result."production_executable" = [ordered]@{
        path = $exe.FullName
        size_bytes = $exe.Length
        last_write_time = $exe.LastWriteTime.ToString("o")
        sha256 = (Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash
    }
}

$result | ConvertTo-Json -Depth 6 | Write-Host
if ($OutputJson) {
    $dir = Split-Path -Parent $OutputJson
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $result | ConvertTo-Json -Depth 6 | Out-File -FilePath $OutputJson -Encoding utf8
    Write-Host "Manifest written: $OutputJson" -ForegroundColor Green
}