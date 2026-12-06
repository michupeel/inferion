# Inferion Build Script for Windows with CUDA Support
# Requires: VS2019 BuildTools, CUDA Toolkit 13.0, CMake, Ninja
# Usage: .\scripts\build.ps1 [-Clean] [-Config Release|Debug]

param(
    [switch]$Clean,
    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release'
)

$ErrorActionPreference = 'Stop'

Write-Host "=== Inferion Build Script ===" -ForegroundColor Cyan
Write-Host "Configuration: $Config" -ForegroundColor Cyan

# Locate VS2019 BuildTools
$vsPath = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
if (-not (Test-Path $vsPath)) {
    Write-Error "VS2019 BuildTools not found at $vsPath"
    exit 1
}

$vcvars = "$vsPath\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    Write-Error "vcvars64.bat not found at $vcvars"
    exit 1
}

Write-Host "Found VS2019 BuildTools: $vsPath" -ForegroundColor Green

# Locate CUDA Toolkit
$cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
if (-not (Test-Path $cudaPath)) {
    Write-Error "CUDA Toolkit 13.0 not found at $cudaPath"
    exit 1
}

Write-Host "Found CUDA Toolkit: $cudaPath" -ForegroundColor Green

# Locate Windows SDK
$sdkVersion = "10.0.26100.0"
$sdkPath = "C:\Program Files (x86)\Windows Kits\10"
if (-not (Test-Path "$sdkPath\Include\$sdkVersion")) {
    Write-Warning "Windows SDK $sdkVersion not found, will use default"
}

# Clean build directory if requested
$buildDir = Join-Path $PSScriptRoot "..\build"
if ($Clean -and (Test-Path $buildDir)) {
    Write-Host "Cleaning build directory..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $buildDir
}

# Create build directory
if (-not (Test-Path $buildDir)) {
    New-Item -ItemType Directory -Path $buildDir | Out-Null
}

Write-Host "Build directory: $buildDir" -ForegroundColor Green

# Create batch file to run CMake in proper environment
$batchFile = Join-Path $buildDir "run_build.bat"
$sourceDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$batchContent = @"
@echo off
call "$vcvars"
if errorlevel 1 (
    echo Failed to initialize VS2019 environment
    exit /b 1
)

cd /d "$buildDir"

echo Running CMake configuration...
cmake -G Ninja -S "$sourceDir" -B "$buildDir" -DCMAKE_BUILD_TYPE=$Config -DCMAKE_CUDA_COMPILER="$cudaPath\bin\nvcc.exe" -DCMAKE_C_COMPILER=cl.exe -DCMAKE_CXX_COMPILER=cl.exe -DCMAKE_SYSTEM_VERSION=$sdkVersion
if errorlevel 1 (
    echo CMake configuration failed
    exit /b 1
)

echo Building targets...
cmake --build "$buildDir" --config $Config
if errorlevel 1 (
    echo Build failed
    exit /b 1
)

echo Build completed successfully
exit /b 0
"@

$batchContent | Out-File -FilePath $batchFile -Encoding ASCII

Write-Host "Executing build in initialized environment..." -ForegroundColor Cyan

# Run the batch file
$process = Start-Process -FilePath $batchFile -NoNewWindow -Wait -PassThru

if ($process.ExitCode -ne 0) {
    Write-Error "Build failed with exit code $($process.ExitCode)"
    exit $process.ExitCode
}

Write-Host "`n=== Build Summary ===" -ForegroundColor Green
Write-Host "Configuration: $Config" -ForegroundColor Green
Write-Host "Build directory: $buildDir" -ForegroundColor Green

# List built executables
$executables = @()
if (Test-Path "$buildDir\sm86_smoke.exe") { $executables += "sm86_smoke.exe" }
if (Test-Path "$buildDir\kernel_lab_fp16.exe") { $executables += "kernel_lab_fp16.exe" }

if ($executables.Count -gt 0) {
    Write-Host "`nBuilt executables:" -ForegroundColor Green
    foreach ($exe in $executables) {
        Write-Host "  - $exe" -ForegroundColor White
    }
} else {
    Write-Warning "No executables found in build directory"
}

Write-Host "`nBuild completed successfully!" -ForegroundColor Green
exit 0