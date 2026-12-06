# Syntax and structure validation for run-inference.ps1
# Validates that the script has correct structure without requiring actual model files

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runnerScript = Join-Path $repoRoot "scripts\run-inference.ps1"

Write-Host "=== run-inference.ps1 Structure Validation ===" -ForegroundColor Cyan
Write-Host ""

# Test 1: Script exists and is readable
Write-Host "Test 1: Script file exists..." -NoNewline
if (Test-Path -LiteralPath $runnerScript) {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
    exit 1
}

# Test 2: Script has valid PowerShell syntax
Write-Host "Test 2: PowerShell syntax..." -NoNewline
$errors = $null
$tokens = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($runnerScript, [ref]$tokens, [ref]$errors)
if ($errors.Count -eq 0) {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL ($($errors.Count) errors)" -ForegroundColor Red
    $errors | ForEach-Object { Write-Host "  $_" }
}

# Test 3: Script has required parameters
Write-Host "Test 3: Required parameters..." -NoNewline
$content = Get-Content $runnerScript -Raw
$requiredParams = @("ModelPath", "DeviceId", "Prompt", "MaxTokens", "ContextSize", "Greedy", "OutputLog", "SkipPreflight", "ExecutablePath", "DryRun")
$missingParams = @()
foreach ($param in $requiredParams) {
    if ($content -notmatch "\`$$param") {
        $missingParams += $param
    }
}
if ($missingParams.Count -eq 0) {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL (missing: $($missingParams -join ', '))" -ForegroundColor Red
}

# Test 4: Script contains all 16 steps
Write-Host "Test 4: All 16 steps present..." -NoNewline
$stepCount = ([regex]::Matches($content, "# Step \d+:")).Count
if ($stepCount -eq 16) {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL (found $stepCount steps)" -ForegroundColor Red
}

# Test 5: Script uses correct CLI arguments
Write-Host "Test 5: Correct CLI arguments..." -NoNewline
$hasGenerate = $content -match '"generate"'
$hasPack = $content -match '"--pack"'
$hasTokens = $content -match '"--tokens"'
$hasMaxNew = $content -match '"--max-new"'
$hasMaxContext = $content -match '"--max-context"'
$hasGpu = $content -match '"--gpu"'
$hasPleGguf = $content -match '"--ple-gguf"'

if ($hasGenerate -and $hasPack -and $hasTokens -and $hasMaxNew -and $hasMaxContext -and $hasGpu -and $hasPleGguf) {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
    if (-not $hasGenerate) { Write-Host "  Missing: generate subcommand" }
    if (-not $hasPack) { Write-Host "  Missing: --pack" }
    if (-not $hasTokens) { Write-Host "  Missing: --tokens" }
    if (-not $hasMaxNew) { Write-Host "  Missing: --max-new" }
    if (-not $hasMaxContext) { Write-Host "  Missing: --max-context" }
    if (-not $hasGpu) { Write-Host "  Missing: --gpu" }
    if (-not $hasPleGguf) { Write-Host "  Missing: --ple-gguf" }
}

# Test 6: Script checks exit code
Write-Host "Test 6: Exit code checking..." -NoNewline
if ($content -match '\$engineExitCode' -and $content -match 'exit \$engineExitCode') {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
}

# Test 7: Script has DryRun support
Write-Host "Test 7: DryRun support..." -NoNewline
if ($content -match 'if \(\$DryRun\)' -and $content -match 'DryRun complete') {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
}

# Test 8: Script cleans up temporary files
Write-Host "Test 8: Temporary file cleanup..." -NoNewline
if ($content -match 'Remove-Item \$idsFile') {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
}

# Test 9: Script parses performance metrics
Write-Host "Test 9: Performance metric parsing..." -NoNewline
if ($content -match 'prefill.*tok/s' -and $content -match 'decode.*tok/s') {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
}

# Test 10: Script resolves artifact by ID (not first cached)
Write-Host "Test 10: Artifact resolution by ID..." -NoNewline
if ($content -match '\$manifest\.id' -and $content -notmatch 'artifacts\[0\]') {
    Write-Host " PASS" -ForegroundColor Green
} else {
    Write-Host " FAIL" -ForegroundColor Red
}

Write-Host ""
Write-Host "=== Structure Validation Complete ===" -ForegroundColor Cyan