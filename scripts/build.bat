@echo off
setlocal

set "VSPATH=C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
set "CUDAPATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
set "SDKVERSION=10.0.26100.0"
set "SDKPATH=C:\Program Files (x86)\Windows Kits\10"
set "MSVCPath=%VSPATH%\VC\Tools\MSVC\14.29.30133"
if defined INFERION_MSVC_PATH set "MSVCPath=%INFERION_MSVC_PATH%"
set "BUILDDIR=%~dp0..\build-recovery"
if defined INFERION_BUILD_DIR set "BUILDDIR=%INFERION_BUILD_DIR%"
set "SRCDIR=%~dp0.."

echo === Inferion Build ===
echo Source: %SRCDIR%
echo Build: %BUILDDIR%

if not exist "%BUILDDIR%" mkdir "%BUILDDIR%"

cd /d "%BUILDDIR%"

set "INCLUDE=%MSVCPath%\include;%SDKPATH%\Include\%SDKVERSION%\ucrt;%SDKPATH%\Include\%SDKVERSION%\shared;%SDKPATH%\Include\%SDKVERSION%\um;%SDKPATH%\Include\%SDKVERSION%\winrt;%CUDAPATH%\include"
set "LIB=%MSVCPath%\lib\x64;%SDKPATH%\Lib\%SDKVERSION%\ucrt\x64;%SDKPATH%\Lib\%SDKVERSION%\um\x64;%CUDAPATH%\lib\x64"
set "PATH=%MSVCPath%\bin\Hostx64\x64;%CUDAPATH%\bin;%SDKPATH%\bin\%SDKVERSION%\x64;%PATH%"

echo.
echo Configuring CMake...
cmake -G Ninja -S "%SRCDIR%" -B "%BUILDDIR%" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="%CUDAPATH%\bin\nvcc.exe" %*

if not "%ERRORLEVEL%"=="0" (
    echo CMake configuration failed
    exit /b 1
)

echo.
echo Building...
cmake --build "%BUILDDIR%" --config Release --parallel

if not "%ERRORLEVEL%"=="0" (
    echo Build failed
    exit /b 1
)

echo.
echo === Build Complete ===
dir /b "%BUILDDIR%\*.exe" 2>nul

endlocal
exit /b 0
