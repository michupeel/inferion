@echo off
setlocal

:: Compile CPU-only unit test for numerical correctness framework
:: This test validates the correctness gate logic without requiring GPU

set "VSPATH=C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"
set "MSVCPath=%VSPATH%\VC\Tools\MSVC\14.29.30133"
set "SDKVERSION=10.0.26100.0"
set "SDKPATH=C:\Program Files (x86)\Windows Kits\10"

set "INCLUDE=%MSVCPath%\include;%SDKPATH%\Include\%SDKVERSION%\ucrt;%SDKPATH%\Include\%SDKVERSION%\shared;%SDKPATH%\Include\%SDKVERSION%\um;%SDKPATH%\Include\%SDKVERSION%\winrt"
set "LIB=%MSVCPath%\lib\x64;%SDKPATH%\Lib\%SDKVERSION%\ucrt\x64;%SDKPATH%\Lib\%SDKVERSION%\um\x64"
set "PATH=%MSVCPath%\bin\Hostx64\x64;%PATH%"

echo === Compiling Numerical Correctness Unit Test ===
echo.

cl /EHsc /std:c++17 /Iinclude /Fe:tests\unit\test_numerical_correctness.exe tests\unit\test_numerical_correctness.cpp

if errorlevel 1 (
    echo.
    echo Compilation FAILED
    exit /b 1
)

echo.
echo === Running Unit Test ===
echo.

tests\unit\test_numerical_correctness.exe

if errorlevel 1 (
    echo.
    echo Test execution FAILED
    exit /b 1
)

echo.
echo === Unit Test PASSED ===
exit /b 0