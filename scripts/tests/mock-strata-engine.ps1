# Mock Strata engine for CPU-only functional testing
# Captures arguments and simulates successful inference without GPU

param([Parameter(ValueFromRemainingArguments = $true)]$Args)

Write-Host "MOCK ENGINE: Received arguments:"
foreach ($arg in $Args) {
    Write-Host "  ARG: $arg"
}

# Validate required arguments
if ($Args.Count -lt 2 -or $Args[0] -ne "generate") {
    Write-Error "Missing 'generate' subcommand"
    exit 1
}

$packIndex = [array]::IndexOf($Args, "--pack")
if ($packIndex -lt 0) {
    Write-Error "Missing --pack argument"
    exit 1
}

$tokensIndex = [array]::IndexOf($Args, "--tokens")
if ($tokensIndex -lt 0) {
    Write-Error "Missing --tokens argument"
    exit 1
}

# Simulate successful inference output matching real engine format
Write-Host ""
Write-Host "MOCK: Loading model from pack..."
Write-Host "MOCK: Processing prompt tokens..."
Write-Host ""
Write-Host "prefill                 15 tokens in 125.5 ms  ->  119.52 tok/s"
Write-Host "decode                  64 tokens in 512.3 ms  ->  124.93 tok/s"
Write-Host ""
Write-Host "MOCK: Inference complete."

exit 0