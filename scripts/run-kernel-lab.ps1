# Inferion Kernel Lab — Manual Benchmark Execution Script
param(
    [ValidateSet("quick", "standard", "thorough")]
    [string]$Profile = "standard",
    [int]$DeviceId = 0,
    [switch]$DryRun,
    [switch]$Diagnostic
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot $(if ($Diagnostic) { "build-recovery" } else { "build" })
$target = if ($Diagnostic) { "kernel_lab_diagnostic" } else { "kernel_lab_fp16" }
$ResultsDir = Join-Path $RepoRoot "benchmarks\results"
$StateFile = Join-Path $RepoRoot "benchmarks\state.json"

Write-Host "Inferion Kernel Lab - Benchmark Runner" -ForegroundColor Cyan
$runLabel = if ($Diagnostic) { "Quantized diagnostic" } else { "Profile: $Profile" }
Write-Host "$runLabel | Device: $DeviceId" -ForegroundColor Cyan

# Step 1: Check GPU
Write-Host "`n[1/5] Checking GPU..." -ForegroundColor Yellow
$nvsmit = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvsmit) { Write-Host "ERROR: nvidia-smi not found" -ForegroundColor Red; exit 1 }
& nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }

$memLines = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
foreach ($line in $memLines) {
    $used = [int]$line.Trim()
    if ($used -gt 2048) {
        Write-Host "WARNING: ${used} MiB GPU memory in use. Another workload may be active." -ForegroundColor Yellow
        $r = Read-Host "Continue? (y/N)"
        if ($r -ne "y") { Write-Host "Aborted." -ForegroundColor Red; exit 0 }
    }
}
if ($DryRun) { Write-Host "DRY RUN - exiting." -ForegroundColor Yellow; exit 0 }

# Step 2: Build
Write-Host "`n[2/5] Building..." -ForegroundColor Yellow
if ($Diagnostic) {
    & (Join-Path $PSScriptRoot "build.bat")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Push-Location $RepoRoot
    $vsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vsPath = & $vsWhere -latest -products * -version "[16.0,17.0)" -property installationPath 2>$null
    if (-not $vsPath) { $vsPath = & $vsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null }
    if (-not $vsPath) { Write-Host "ERROR: No compatible VS found" -ForegroundColor Red; Pop-Location; exit 1 }

    $sdkVer = "10.0.26100.0"; $sdkRoot = "C:\Program Files (x86)\Windows Kits\10"
    $msvcDirs = Get-ChildItem "$vsPath\VC\Tools\MSVC" -Directory | Sort-Object Name -Descending
    $msvcVer = ($msvcDirs | Where-Object { Test-Path "$($_.FullName)\bin\Hostx64\x64\cl.exe" } | Select-Object -First 1).Name
    if (-not $msvcVer) { Write-Host "ERROR: No MSVC toolset" -ForegroundColor Red; Pop-Location; exit 1 }

    $mp = Join-Path $vsPath "VC\Tools\MSVC\$msvcVer"
    $env:INCLUDE = "$mp\include;$sdkRoot\Include\$sdkVer\ucrt;$sdkRoot\Include\$sdkVer\um;$sdkRoot\Include\$sdkVer\shared"
    $env:LIB = "$mp\lib\x64;$sdkRoot\Lib\$sdkVer\um\x64;$sdkRoot\Lib\$sdkVer\ucrt\x64"
    $env:PATH = "$mp\bin\Hostx64\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;$env:PATH"

    if (-not (Test-Path $BuildDir)) { New-Item -ItemType Directory $BuildDir | Out-Null }
    Push-Location $BuildDir
    cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release 2>&1 | Select-Object -Last 2
    if ($LASTEXITCODE -ne 0) { Write-Host "CMake failed" -ForegroundColor Red; Pop-Location; Pop-Location; exit 1 }
    cmake --build . --target $target 2>&1 | Select-Object -Last 3
    if ($LASTEXITCODE -ne 0) { Write-Host "Build failed" -ForegroundColor Red; Pop-Location; Pop-Location; exit 1 }
    Pop-Location
}
Write-Host "Build OK" -ForegroundColor Green

# Step 3: Run
Write-Host "`n[3/5] Running $target..." -ForegroundColor Yellow
if (-not (Test-Path $ResultsDir)) { New-Item -ItemType Directory $ResultsDir | Out-Null }
$ts = Get-Date -Format "yyyy-MM-ddTHH-mm-ss"
$logFile = Join-Path $ResultsDir "run_${ts}.log"
$exe = Join-Path $BuildDir "$target.exe"
$runArgs = @("--device", $DeviceId)
if ($Diagnostic) { $logFile = Join-Path $ResultsDir "diagnostic_${ts}.log" }
else { $runArgs += @("--profile", $Profile) }
& $exe @runArgs 2>&1 | Tee-Object -FilePath $logFile
$ec = $LASTEXITCODE

# Step 4: State
Write-Host "`n[4/5] Saving state..." -ForegroundColor Yellow
$gc = & git rev-parse HEAD 2>$null
@{last_run=$ts;git_commit=$gc;profile=$Profile;device_id=$DeviceId;exit_code=$ec;log_file=$logFile;status=if($ec -eq 0){"completed"}else{"failed"}} | ConvertTo-Json | Out-File $StateFile -Encoding utf8

# Step 5: Summary
Write-Host "`n[5/5] Done. Exit code: $ec" -ForegroundColor $(if($ec -eq 0){"Green"}else{"Yellow"})
Write-Host "Results: $ResultsDir" -ForegroundColor Cyan
Write-Host "Log: $logFile" -ForegroundColor Cyan
Pop-Location