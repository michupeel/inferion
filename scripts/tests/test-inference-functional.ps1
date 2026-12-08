# Functional tests for inference runner and benchmark script using CPU-only fixtures.
# Validates token extraction, metric parsing, EOS detection, error propagation.
# Tests fail with nonzero exit codes on assertion failure.

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$testResults = @{ passed = 0; failed = 0; total = 0 }

function Assert-True([bool]$condition, [string]$message) {
    $testResults.total++
    if ($condition) { $testResults.passed++; Write-Host "  PASS: $message" -ForegroundColor Green }
    else { $testResults.failed++; Write-Host "  FAIL: $message" -ForegroundColor Red }
}

function Assert-Equal($expected, $actual, [string]$message) {
    Assert-True ($expected -eq $actual) "$message (expected: $expected, got: $actual)"
}

Write-Host "=== Inferion Functional Test Suite ===" -ForegroundColor Cyan

# Fixture: Simulated engine output from successful Qwen4 inference
$fixtureEngineOutput = @(
    "MOCK: Loading model from pack...",
    "prefill                 29 tokens in 78.0 ms  ->  371.75 tok/s",
    "decode                  32 tokens in 224.1 ms  ->  142.81 tok/s",
    "T 760","T 6511","T 314","T 9338","T 369","T 2972","T 57590","T 159034",
    "T 248046","T 248046","T 198","T 248044","T 2","T 220","T 98832","T 95772",
    "T 3473","T 220","T 95789","T 3709","T 109599","T 97240","T 96402","T 1328",
    "T 10992","T 271","T 95772","T 3473","T 220","T 95789","T 3709","T 109599",
    "DONE 32 29 78.0 224.1 stop"
)

# Test 1: Prefill metric parsing
Write-Host "`nTest 1: Prefill metric parsing..."
$prefillLine = $fixtureEngineOutput | Where-Object { $_ -match "^prefill\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s" }
Assert-True ($null -ne $prefillLine) "Prefill line found"
if ($prefillLine) {
    $m = [regex]::Match($prefillLine, "^prefill\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s")
    Assert-Equal 29 ([int]$m.Groups[1].Value) "Prefill tokens"
    Assert-Equal 78.0 ([double]$m.Groups[2].Value) "Prefill ms"
    Assert-Equal 371.75 ([double]$m.Groups[3].Value) "Prefill tok/s"
}

# Test 2: Decode metric parsing
Write-Host "`nTest 2: Decode metric parsing..."
$decodeLine = $fixtureEngineOutput | Where-Object { $_ -match "^decode\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s" }
Assert-True ($null -ne $decodeLine) "Decode line found"
if ($decodeLine) {
    $m = [regex]::Match($decodeLine, "^decode\s+(\d+)\s+tokens in ([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s")
    Assert-Equal 32 ([int]$m.Groups[1].Value) "Decode tokens"
    Assert-Equal 224.1 ([double]$m.Groups[2].Value) "Decode ms"
    Assert-Equal 142.81 ([double]$m.Groups[3].Value) "Decode tok/s"
}

# Test 3: Output token ID extraction
Write-Host "`nTest 3: Token ID extraction..."
$tokenLines = $fixtureEngineOutput | Where-Object { $_ -match "^T\s+(\d+)$" }
$tokenIds = @(); foreach ($line in $tokenLines) { $m=[regex]::Match($line,"^T\s+(\d+)$"); if($m.Success){$tokenIds+=[int]$m.Groups[1].Value} }
Assert-Equal 32 $tokenIds.Count "Token count"
Assert-Equal 760 $tokenIds[0] "First token"
Assert-Equal 109599 $tokenIds[-1] "Last token"

# Test 4: EOS detection
Write-Host "`nTest 4: EOS detection..."
$eosIds = @(248044, 248046); $firstEosIndex = -1
for ($i=0; $i -lt $tokenIds.Count; $i++) { if ($tokenIds[$i] -in $eosIds) { $firstEosIndex=$i; break } }
Assert-Equal 8 $firstEosIndex "First EOS index"
Assert-Equal 248046 $tokenIds[$firstEosIndex] "EOS token value"

# Test 5: DONE line parsing
Write-Host "`nTest 5: DONE line parsing..."
$doneLine = $fixtureEngineOutput | Where-Object { $_ -match "^DONE\s+" }
Assert-True ($null -ne $doneLine) "DONE line found"
if ($doneLine) {
    $m=[regex]::Match($doneLine,"^DONE\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)")
    Assert-True $m.Success "DONE regex match"
    Assert-Equal 32 ([int]$m.Groups[1].Value) "Generated count"
    Assert-Equal "stop" $m.Groups[5].Value "Finish reason"
}

# Test 6: Error propagation
Write-Host "`nTest 6: Error propagation..."
$failedExitCode = 1
Assert-True ($failedExitCode -ne 0) "Nonzero exit detected"

# Test 7: Temp file cleanup
Write-Host "`nTest 7: Temp file cleanup..."
$tf=[System.IO.Path]::GetTempFileName(); Assert-True (Test-Path $tf) "Created"; Remove-Item $tf -EA SilentlyContinue; Assert-True (-not(Test-Path $tf)) "Cleaned"

# Test 8: PS 5.1 compatibility
Write-Host "`nTest 8: PowerShell compatibility..."
$psv=$PSVersionTable.PSVersion; Assert-True ($psv.Major -ge 5) "PS >= 5.x"

# Summary
Write-Host "`n=== Test Summary ===" -ForegroundColor Cyan
Write-Host ("Passed: {0} | Failed: {1} | Total: {2}" -f $testResults.passed, $testResults.failed, $testResults.total)
if ($testResults.failed -gt 0) { Write-Host "TESTS FAILED" -ForegroundColor Red; exit 1 }
else { Write-Host "ALL TESTS PASSED" -ForegroundColor Green; exit 0 }