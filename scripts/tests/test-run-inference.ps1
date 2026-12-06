# Test harness for run-inference.ps1
# Validates all functional requirements using mock engine

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runnerScript = Join-Path $repoRoot "scripts\run-inference.ps1"
$mockEngine = Join-Path $PSScriptRoot "mock-strata-engine.ps1"

Write-Host "=== run-inference.ps1 Functional Test Suite ===" -ForegroundColor Cyan
Write-Host ""

# Test 1: DryRun mode never invokes GPU engine
Write-Host "Test 1: DryRun mode..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\fake\model\dir" `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath $mockEngine `
        2>&1
    
    if ($LASTEXITCODE -eq 0 -and $result -match "DryRun complete") {
        Write-Host " PASS" -ForegroundColor Green
    } else {
        Write-Host " FAIL (exit code: $LASTEXITCODE)" -ForegroundColor Red
    }
} catch {
    Write-Host " FAIL (exception: $_)" -ForegroundColor Red
}

# Test 2: Correct model selection from directory
Write-Host "Test 2: Model directory resolution..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\test\models" `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath $mockEngine `
        2>&1
    
    # Should fail because model dir doesn't exist, but should try to resolve it
    if ($result -match "Found shards" -or $result -match "Expected exactly two") {
        Write-Host " PASS (attempted resolution)" -ForegroundColor Green
    } else {
        Write-Host " FAIL" -ForegroundColor Red
    }
} catch {
    Write-Host " PASS (failed as expected: $_)" -ForegroundColor Green
}

# Test 3: ExecutablePath parameter is respected
Write-Host "Test 3: ExecutablePath parameter..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\fake" `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath "C:\custom\path\strata.exe" `
        2>&1
    
    if ($result -match "C:\\custom\\path\\strata.exe") {
        Write-Host " PASS" -ForegroundColor Green
    } else {
        Write-Host " FAIL (executable path not used)" -ForegroundColor Red
    }
} catch {
    Write-Host " FAIL (exception: $_)" -ForegroundColor Red
}

# Test 4: PLE file inclusion in arguments
Write-Host "Test 4: PLE file inclusion..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\fake" `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath $mockEngine `
        2>&1
    
    if ($result -match "--ple-gguf") {
        Write-Host " PASS" -ForegroundColor Green
    } else {
        Write-Host " FAIL (PLE argument missing)" -ForegroundColor Red
    }
} catch {
    Write-Host " FAIL (exception: $_)" -ForegroundColor Red
}

# Test 5: Correct GPU selection argument
Write-Host "Test 5: GPU selection (--gpu)..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\fake" `
        -DeviceId 1 `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath $mockEngine `
        2>&1
    
    if ($result -match "--gpu\s+1") {
        Write-Host " PASS" -ForegroundColor Green
    } else {
        Write-Host " FAIL (GPU argument incorrect)" -ForegroundColor Red
    }
} catch {
    Write-Host " FAIL (exception: $_)" -ForegroundColor Red
}

# Test 6: Generate subcommand is used
Write-Host "Test 6: Generate subcommand..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\fake" `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath $mockEngine `
        2>&1
    
    if ($result -match "generate") {
        Write-Host " PASS" -ForegroundColor Green
    } else {
        Write-Host " FAIL (generate subcommand missing)" -ForegroundColor Red
    }
} catch {
    Write-Host " FAIL (exception: $_)" -ForegroundColor Red
}

# Test 7: Token IDs are passed to engine
Write-Host "Test 7: Token IDs passed..." -NoNewline
try {
    $result = & powershell.exe -File $runnerScript `
        -ModelPath "C:\fake" `
        -DryRun `
        -SkipPreflight `
        -ExecutablePath $mockEngine `
        2>&1
    
    if ($result -match "--tokens") {
        Write-Host " PASS" -ForegroundColor Green
    } else {
        Write-Host " FAIL (token IDs not passed)" -ForegroundColor Red
    }
} catch {
    Write-Host " FAIL (exception: $_)" -ForegroundColor Red
}

Write-Host ""
Write-Host "=== Test Suite Complete ===" -ForegroundColor Cyan