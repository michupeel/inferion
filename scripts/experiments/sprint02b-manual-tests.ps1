<#
.SYNOPSIS
Manual expert-residency benchmark harness for the Qwen4-35B-A3B production engine (SM86/Ampere).

.DESCRIPTION
Replaces the former malformed sprint02b-manual-tests.ps1. This script builds and validates a
single strata.exe generate command for one explicitly selected experiment. It never chains
experiments, never terminates any process, and never reduces the WDDM safety reserve on its
own initiative.

Nothing runs on the GPU unless the maintainer passes -Execute. Without it the script performs
preflight validation and prints the resolved command (dry run).

Correctness notes carried over from the 2026-12-09 verified runs:
  * --ple-gguf is REQUIRED. The engine help states that without it layer 1's PLE is silently
    skipped, which changes every number downstream.
  * STRATA_WDDM_VRAM_FLOOR sets a FLOOR on the engine's own reserve policy. Verified on
    2026-12-09: STRATA_WDDM_VRAM_FLOOR=1024 did NOT lower the actual reserve; the engine kept
    1280 MiB. Only --vram-reserve-mib N overrides the default policy, so that is the sole
    supported way to change the reserve and it is opt-in via -VramReserveMib.
  * Expert cache occupancy (slots resident) is NOT a cache hit rate and NOT a count of CPU
    expert executions per round. The engine reports those separately.
  * Expert residency and zero-doorbell graph activation are separate questions. -ExpertCache
    controls slots; nothing in this script asserts or forces graph selection.

.PARAMETER Experiment
One of: A-Control, B2-Matching, B1-Matching, Smoke, ZeroDoorbell, GraphControl, GraphResident,
LongCoding8192, Custom. Selects a single named configuration; no automatic sequencing.

.PARAMETER Spec
Speculative verification window passed as --spec. Restricted to 2..6, the widths with
measured evidence on the SM86 production build (2026-12-29 sweep). Default 3.

.PARAMETER SkipGpuCheck
Skips only the nvidia-smi GPU idleness/free-memory query before an -Execute run. Path
preflight and host memory headroom still run. Never skips safety checks silently: the
skip is printed and the maintainer must have verified the GPU state by hand.

.EXAMPLE
.\scripts\experiments\sprint02b-manual-tests.ps1 -Experiment B2-Matching
Dry run: prints the resolved command, validates paths, executes no GPU workload.

.EXAMPLE
.\scripts\experiments\sprint02b-manual-tests.ps1 -Experiment B2-Matching -Execute
Runs the single selected experiment after preflight, with timestamped logging.

.NOTES
PowerShell 5.1 compatible. No personal usernames or absolute private paths are hardcoded; all
locations resolve from $PSScriptRoot and can be overridden by environment variables.
#>

[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('A-Control', 'B1-Matching', 'B2-Matching', 'Smoke', 'ZeroDoorbell',
        'GraphControl', 'GraphResident', 'LongCoding8192', 'Custom')]
    [string]$Experiment,

    [int]$MaxContext = 0,
    [int]$MaxNew = 0,
    [string]$ExpertCache = '',
    [int]$VramReserveMib = 0,
    [switch]$Execute,
    [switch]$SkipGpuCheck,
    [string]$ResultsDir = '',
    [ValidateRange(2,6)]
    [int]$Spec = 3,
    [string]$Label = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# ---------------------------------------------------------------------------
# Path resolution (no hardcoded personal usernames or private absolute paths)
# ---------------------------------------------------------------------------

function Get-RepoRoot {
    return (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
}

function Resolve-ExperimentPaths {
    param([Parameter(Mandatory)][string]$RepoRoot)

    $p = [ordered]@{}
    $p.RepoRoot = $RepoRoot
    $p.StrataExe = if ($env:INFERION_STRATA_EXE) { $env:INFERION_STRATA_EXE }
        else { Join-Path $RepoRoot 'build-recovery\qwen4-gguf-v19.50\strata-qwen4-gguf\strata.exe' }
    $p.ArtifactDir = if ($env:INFERION_ARTIFACT_DIR) { $env:INFERION_ARTIFACT_DIR }
        else { Join-Path $RepoRoot 'build-recovery\model-cache\b6655e2d1da0d11e250f' }
    $p.MtpDir = if ($env:INFERION_MTP_DIR) { $env:INFERION_MTP_DIR }
        else { Join-Path $RepoRoot 'build-recovery\model-cache\mtp-qwen4-35b-a3b-iq4_nl' }
    $p.PromptIds = if ($env:INFERION_PROMPT_IDS) { $env:INFERION_PROMPT_IDS }
        else { Join-Path $RepoRoot 'build-recovery\long-coding\prompt-ids.txt' }
    $p.ResultsDir = if ($ResultsDir) { $ResultsDir }
        elseif ($env:INFERION_RESULTS_DIR) { $env:INFERION_RESULTS_DIR }
        else { Join-Path $RepoRoot 'benchmarks\results' }

    # --ple-gguf must be the ORIGINAL second GGUF shard. Resolve it explicitly;
    # never guess, because a missing PLE shard silently changes every number.
    $p.PleGguf = $env:INFERION_PLE_GGUF
    if (-not $p.PleGguf) {
        $modelDir = $env:INFERION_MODEL_DIR
        if ($modelDir -and (Test-Path -LiteralPath $modelDir)) {
            $shards = @(Get-ChildItem -LiteralPath $modelDir -Filter '*UD-Q4_K_S-*-of-*.gguf' -File | Sort-Object Name)
            if ($shards.Count -ge 2) { $p.PleGguf = $shards[1].FullName }
        }
    }
    return [pscustomobject]$p
}

function Test-ExperimentPaths {
    param([Parameter(Mandatory)][object]$Paths)

    $errors = @()
    if (-not (Test-Path -LiteralPath $Paths.StrataExe)) { $errors += "strata.exe not found: $($Paths.StrataExe)" }
    if (-not (Test-Path -LiteralPath $Paths.ArtifactDir)) { $errors += "artifact dir not found: $($Paths.ArtifactDir)" }
    if (-not (Test-Path -LiteralPath (Join-Path $Paths.ArtifactDir 'pack'))) {
        $errors += "pack directory missing under the artifact dir"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Paths.ArtifactDir 'trunk40.gguf'))) {
        $errors += "trunk40.gguf missing under the artifact dir"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Paths.ArtifactDir 'profile.bin'))) {
        $errors += "profile.bin missing under the artifact dir (required by --expert-profile)"
    }
    if (-not (Test-Path -LiteralPath $Paths.MtpDir)) { $errors += "MTP artifact dir not found: $($Paths.MtpDir)" }
    if (-not (Test-Path -LiteralPath $Paths.PromptIds)) { $errors += "prompt ids file not found: $($Paths.PromptIds)" }
    if (-not $Paths.PleGguf) {
        $errors += '--ple-gguf could not be resolved. Set INFERION_PLE_GGUF to the original second GGUF shard, ' +
            'or INFERION_MODEL_DIR to the directory holding both UD-Q4_K_S shards. ' +
            'Without it the engine silently skips layer 1 PLE and every metric becomes incomparable.'
    } elseif (-not (Test-Path -LiteralPath $Paths.PleGguf)) {
        $errors += "PLE shard not found: $($Paths.PleGguf)"
    }

    foreach ($e in $errors) { Write-Host "PREFLIGHT ERROR: $e" -ForegroundColor Red }
    return ($errors.Count -eq 0)
}

# ---------------------------------------------------------------------------
# Provenance helpers (AGENTS.md 5): record what was actually used, never paths
# that leak private filesystem layout beyond the resolved locations above.
# ---------------------------------------------------------------------------

function Read-PreparedManifest {
    param([Parameter(Mandatory)][string]$Path)
    # Returns $null when the manifest is absent or unreadable; provenance gaps
    # are recorded as missing, never invented.
    try {
        if (Test-Path -LiteralPath $Path) { return (Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json) }
    } catch { }
    return $null
}

function Get-ActualExpertSlots {
    param([Parameter(Mandatory)][string]$LogPath)
    # The engine prints the slot count it actually accepted, which differs from
    # the requested --expert-cache value when the auto policy sizes the cache
    # (or when a fixed request is reduced). Both phrasings are accepted.
    try {
        foreach ($line in (Get-Content -LiteralPath $LogPath -ErrorAction Stop)) {
            if ($line -match '->\s*(\d+)\s+slots\b') { return [int]$Matches[1] }
            if ($line -match 'expert cache\s+(\d+)\s+slots') { return [int]$Matches[1] }
        }
    } catch { }
    return $null
}

# ---------------------------------------------------------------------------
# Safety preflight: host RAM, commit headroom, GPU idleness, competing processes
# ---------------------------------------------------------------------------

function Test-HostHeadroom {
    param([int]$MinimumGiB = 24)

    $errors = @()
    try {
        $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction Stop
        $ramGiB = [double]$mem.AvailableMBytes / 1024
        $commitHeadroomGiB = ([double]$mem.CommitLimit - [double]$mem.CommittedBytes) / 1GB

        Write-Host ("  RAM headroom:     {0:N2} GiB" -f $ramGiB)
        Write-Host ("  Commit headroom:  {0:N2} GiB" -f $commitHeadroomGiB)

        if ($ramGiB -lt $MinimumGiB) {
            $errors += ("Insufficient available RAM: {0:N2} GiB; require {1} GiB." -f $ramGiB, $MinimumGiB)
        }
        if ($commitHeadroomGiB -lt $MinimumGiB) {
            $errors += ("Insufficient commit headroom: {0:N2} GiB; require {1} GiB." -f $commitHeadroomGiB, $MinimumGiB)
        }
    } catch {
        $errors += "Cannot verify host memory headroom: $_"
    }

    foreach ($e in $errors) { Write-Host "SAFETY ERROR: $e" -ForegroundColor Red }
    return ($errors.Count -eq 0)
}

function Test-GpuAvailable {
    param(
        [int]$DeviceId = 0,
        [int]$MinimumFreeMib = 20480
    )

    $nvsmit = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $nvsmit) {
        Write-Host 'SAFETY ERROR: nvidia-smi not found; GPU state cannot be verified.' -ForegroundColor Red
        return $false
    }

    $gpuLines = @(& nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits 2>$null)
    if ($LASTEXITCODE -ne 0 -or $gpuLines.Count -eq 0) {
        Write-Host 'SAFETY ERROR: GPU memory query failed.' -ForegroundColor Red
        return $false
    }

    $errors = @()
    $found = $false
    foreach ($line in $gpuLines) {
        $f = $line -split ','
        if ($f.Count -ne 3) { continue }
        $idx = 0; $free = 0; $total = 0
        if (-not [int]::TryParse($f[0].Trim(), [ref]$idx)) { continue }
        if (-not [int]::TryParse($f[1].Trim(), [ref]$free)) { continue }
        if (-not [int]::TryParse($f[2].Trim(), [ref]$total)) { continue }
        if ($idx -eq $DeviceId) {
            $found = $true
            Write-Host ("  GPU {0}: {1}/{2} MiB free" -f $idx, $free, $total)
            if ($free -lt $MinimumFreeMib) {
                $errors += ("GPU {0} has only {1} MiB free; require {2} MiB." -f $idx, $free, $MinimumFreeMib)
            }
        }
    }
    if (-not $found) {
        Write-Host "SAFETY ERROR: target GPU $DeviceId is not enumerated by nvidia-smi." -ForegroundColor Red
        return $false
    }

    # WDDM reports desktop applications as GPU clients. Reject known inference
    # executables only; never terminate anything automatically.
    $computeLines = @(& nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader,nounits 2>$null)
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'SAFETY ERROR: GPU process query failed.' -ForegroundColor Red
        return $false
    }
    foreach ($line in $computeLines) {
        if ($line -match '(?i)(?:^|[\\/,]\s*)(strata|llama-server|llama-cli|ollama|llama|python|pythonw|lms|lmstudio-backend|vllm|koboldcpp|text-generation-launcher)(?:\.exe)?\s*$') {
            $errors += ("competing inference process detected: {0}" -f $line)
        }
    }

    foreach ($e in $errors) { Write-Host "SAFETY ERROR: $e" -ForegroundColor Red }
    if ($errors.Count -gt 0) {
        Write-Host ''
        Write-Host 'Stop the inference backends yourself, then re-run. This script never stops a process.' -ForegroundColor Yellow
        return $false
    }

    Write-Host '  WDDM desktop GPU clients are permitted.'
    Write-Host '  Maintainer confirms all inference backends are stopped.'
    return $true
}

function Show-WddmSharedMemory {
    # WDDM shared GPU memory is the paging indicator that matters for expert
    # residency work. It is not covered by the free/total fields checked above,
    # so it is surfaced separately and watched during the run.
    try {
        $lines = @(& nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits 2>$null)
        foreach ($line in $lines) { Write-Host ("  nvidia-smi: {0}" -f $line) }
    } catch {
        Write-Host '  nvidia-smi monitoring unavailable.'
    }
    Write-Host '  Watch for paging during the run:  nvidia-smi dmon -s mu -c 60'
    Write-Host '  Sustained shared-memory growth means the driver is paging to host RAM.'
}

# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------
# Each entry is a SINGLE configuration. The script runs exactly one of them per
# invocation; there is no automatic sequencing and no risky cascade.

function Get-ExperimentDefinition {
    param([Parameter(Mandatory)][string]$Name)

    $defs = @{
        'A-Control' = @{
            MaxContext = 16384; MaxNew = 1024; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = 'Control at the 2026-12-09 A configuration (16384 context, automatic cache).'
        }
        'B1-Matching' = @{
            MaxContext = 12288; MaxNew = 1024; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = 'Matching B1 configuration (12288 context, automatic cache).'
        }
        'B2-Matching' = @{
            MaxContext = 4096; MaxNew = 1024; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = 'Matching B2 configuration - the best 2026-12-09 short run (244.07 tok/s).'
        }
        'Smoke' = @{
            MaxContext = 4096; MaxNew = 128; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = 'Short smoke test: confirms the configuration starts and completes.'
        }
        'ZeroDoorbell' = @{
            MaxContext = 4096; MaxNew = 256; ExpertCache = '10240'; VramReserveMib = 0
            Purpose = ('Forces the full 10240-slot expert cache to test whether the zero-doorbell ' +
                'all-resident graph activates. Default memory safeguards are retained; read the ' +
                'log for the actual slot count the engine accepted.')
        }
        'GraphControl' = @{
            MaxContext = 4096; MaxNew = 1024; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = 'Doorbell-graph arm of a matched A/B pair. Must use the same context as GraphResident.'
        }
        'GraphResident' = @{
            MaxContext = 4096; MaxNew = 1024; ExpertCache = '10240'; VramReserveMib = 0
            Purpose = 'All-resident arm of a matched A/B pair. Must use the same context as GraphControl.'
        }
        'LongCoding8192' = @{
            MaxContext = 16384; MaxNew = 8192; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = ('Representative 8192-token long-coding validation. Only after the short ' +
                'tests pass. This is the workload the 246.52 tok/s baseline belongs to.')
        }
        'Custom' = @{
            MaxContext = 0; MaxNew = 0; ExpertCache = 'auto'; VramReserveMib = 0
            Purpose = 'Supplied entirely through -MaxContext/-MaxNew/-ExpertCache/-VramReserveMib.'
        }
    }

    if (-not $defs.ContainsKey($Name)) { throw "Unknown experiment: $Name" }
    return $defs[$Name]
}

function Resolve-ExperimentSettings {
    param(
        [Parameter(Mandatory)][hashtable]$Definition,
        [int]$MaxContext = 0,
        [int]$MaxNew = 0,
        [string]$ExpertCache = '',
        [int]$VramReserveMib = 0,
        [ValidateRange(2, 6)]
        [int]$Spec = 3
    )

    # An explicit parameter wins; otherwise the experiment's own definition
    # applies. The defaults here are empty on purpose so that a definition
    # (for example ZeroDoorbell -> 10240) is never silently overridden by
    # a generic 'auto'.
    $ctx = if ($MaxContext -gt 0) { $MaxContext } else { $Definition.MaxContext }
    $gen = if ($MaxNew -gt 0) { $MaxNew } else { $Definition.MaxNew }
    $cache = if ($ExpertCache) { $ExpertCache } else { $Definition.ExpertCache }
    $reserve = if ($VramReserveMib -gt 0) { $VramReserveMib } else { $Definition.VramReserveMib }

    return [pscustomobject][ordered]@{
        MaxContext    = $ctx
        MaxNew        = $gen
        ExpertCache   = $cache
        Spec          = $Spec
        VramReserveMib = $reserve
    }
}

function Build-StrataArguments {
    param(
        [Parameter(Mandatory)][object]$Paths,
        [Parameter(Mandatory)][object]$Settings,
        [Parameter(Mandatory)][string]$DeviceId
    )

    if (-not $Settings.MaxContext) { throw 'MaxContext must be greater than zero.' }
    if (-not $Settings.MaxNew) { throw 'MaxNew must be greater than zero.' }

    $args = New-Object System.Collections.Generic.List[string]
    $args.Add('--pack');               $args.Add((Join-Path $Paths.ArtifactDir 'pack'))
    $args.Add('--native');             $args.Add((Join-Path $Paths.ArtifactDir 'trunk40.gguf'))
    $args.Add('--native-dense-gguf');  $args.Add((Join-Path $Paths.ArtifactDir 'trunk40.gguf'))
    $args.Add('--expert-profile');     $args.Add((Join-Path $Paths.ArtifactDir 'profile.bin'))
    $args.Add('--ple-gguf');           $args.Add($Paths.PleGguf)
    $args.Add('--ple-io');             $args.Add('direct')
    $args.Add('--expert-cache');       $args.Add([string]$Settings.ExpertCache)
    $args.Add('--spec');               $args.Add([string]$Settings.Spec)
    $args.Add('--suffix-draft');       $args.Add('0')
    $args.Add('--prefill');            $args.Add('256')
    $args.Add('--tokens-file');        $args.Add($Paths.PromptIds)
    $args.Add('--max-new');            $args.Add([string]$Settings.MaxNew)
    $args.Add('--max-context');        $args.Add([string]$Settings.MaxContext)
    $args.Add('--gpu');                $args.Add($DeviceId)
    $args.Add('--greedy')
    $args.Add('--stop-eos')
    $args.Add('--mtp');                $args.Add($Paths.MtpDir)
    $args.Add('--draft');              $args.Add('mtp')

    # The reserve is only ever changed on explicit request. The engine's own
    # help confirms --vram-reserve-mib N overrides the default policy; the
    # STRATA_WDDM_VRAM_FLOOR environment variable does not lower it.
    if ($Settings.VramReserveMib -gt 0) {
        $args.Add('--vram-reserve-mib'); $args.Add([string]$Settings.VramReserveMib)
    }

    return $args
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

$repoRoot = Get-RepoRoot
$Paths = Resolve-ExperimentPaths -RepoRoot $repoRoot
$Definition = Get-ExperimentDefinition -Name $Experiment
$Settings = Resolve-ExperimentSettings -Definition $Definition `
    -MaxContext $MaxContext -MaxNew $MaxNew -ExpertCache $ExpertCache -VramReserveMib $VramReserveMib -Spec $Spec

Write-Host ''
Write-Host '================================================================'
Write-Host "INFERION EXPERT RESIDENCY HARNESS - $Experiment"
Write-Host '================================================================'
Write-Host "  Purpose:        $($Definition.Purpose)"
Write-Host "  Context:        $($Settings.MaxContext)"
Write-Host "  Generated:      $($Settings.MaxNew) tokens"
Write-Host "  Expert cache:   $($Settings.ExpertCache)"
if ($Settings.VramReserveMib -gt 0) {
    Write-Host "  VRAM reserve:   $($Settings.VramReserveMib) MiB (explicit override)" -ForegroundColor Yellow
} else {
    Write-Host '  VRAM reserve:   engine default policy (not overridden)'
}
Write-Host ''

# --- Path preflight (always, even for a dry run) ---
Write-Host 'Preflight: paths'
if (-not (Test-ExperimentPaths -Paths $Paths)) {
    Write-Host ''
    Write-Host 'Resolve the preflight errors above before running anything.' -ForegroundColor Yellow
    exit 2
}
Write-Host "  Executable:     $($Paths.StrataExe)"
Write-Host "  Artifact:       $($Paths.ArtifactDir)"
Write-Host "  MTP artifact:   $($Paths.MtpDir)"
Write-Host "  Prompt ids:     $($Paths.PromptIds)"
Write-Host "  PLE shard:      $($Paths.PleGguf)"
Write-Host "  Results dir:    $($Paths.ResultsDir)"

# --- Command construction ---
$Arguments = Build-StrataArguments -Paths $Paths -Settings $Settings -DeviceId '0'
$quoted = ($Arguments | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }) -join ' '
$commandLine = '& "{0}" {1}' -f $Paths.StrataExe, $quoted

Write-Host ''
Write-Host 'Resolved command:'
Write-Host $commandLine

if (-not $Execute) {
    Write-Host ''
    Write-Host 'DRY RUN - no GPU workload executed.' -ForegroundColor Cyan
    Write-Host 'Re-run with -Execute to actually run this single experiment.'
    exit 0
}

# --- Safety preflight (only before a real run) ---
Write-Host ''
Write-Host 'Preflight: host memory'
if (-not (Test-HostHeadroom -MinimumGiB 24)) { exit 3 }

if ($SkipGpuCheck) {
    # Explicit maintainer opt-out of the GPU idleness query only. Path preflight and
    # host memory headroom still ran above; this switch never skips them and never
    # terminates a process. Use it only when the GPU state was verified by hand.
    Write-Host 'Preflight: GPU check SKIPPED by explicit maintainer request (-SkipGpuCheck).' -ForegroundColor Yellow
} else {
    Write-Host 'Preflight: GPU'
    if (-not (Test-GpuAvailable -DeviceId 0 -MinimumFreeMib 20480)) { exit 3 }
    Show-WddmSharedMemory
}

if (-not (Test-Path -LiteralPath $Paths.ResultsDir)) {
    New-Item -ItemType Directory -Path $Paths.ResultsDir -Force | Out-Null
}

$stamp = Get-Date -Format 'yyyy-MM-ddTHH-mm-ss'
$expLabel = if ($Label) { $Label } else { $Experiment -replace '[^A-Za-z0-9]+', '-' }
$logPath = Join-Path $Paths.ResultsDir ("residency-{0}-{1}.log" -f $expLabel.ToLowerInvariant(), $stamp)
$metaPath = Join-Path $Paths.ResultsDir ("residency-{0}-{1}.metadata.json" -f $expLabel.ToLowerInvariant(), $stamp)

Write-Host ''
Write-Host "Log: $logPath"

# --- Run with environment restoration and exit-code handling ---
# No STRATA_* environment variable is set: the verified 2026-12-09 runs used the
# production defaults, and overriding them changes the baseline conditions.
$previousEnv = @{}
foreach ($name in @('STRATA_WDDM_VRAM_FLOOR', 'STRATA_SM86_PERF', 'STRATA_VERIFY_DEVICE_HITS')) {
    $previousEnv[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

$exitCode = 1
try {
    $previousEA = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Paths.StrataExe @Arguments 2>&1 | Tee-Object -FilePath $logPath -ErrorAction Stop
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousEA
    }
} catch {
    Write-Host "ENGINE ERROR: $_" -ForegroundColor Red
    $exitCode = 1
} finally {
    foreach ($name in $previousEnv.Keys) {
        if ($previousEnv[$name]) {
            [Environment]::SetEnvironmentVariable($name, $previousEnv[$name], 'Process')
        } else {
            [Environment]::SetEnvironmentVariable($name, $null, 'Process')
        }
    }
    Write-Host 'Environment variables restored.'
}

# --- Provenance record (AGENTS.md 5) ---
$gitCommit = ''
try { $gitCommit = (& git -C $repoRoot rev-parse --short HEAD 2>$null) } catch { $gitCommit = '' }
$exeHash = ''
try { $exeHash = (Get-FileHash -LiteralPath $Paths.StrataExe -Algorithm SHA256).Hash } catch { $exeHash = '' }
$promptHash = ''
try { $promptHash = (Get-FileHash -LiteralPath $Paths.PromptIds -Algorithm SHA256).Hash } catch { $promptHash = '' }
$promptIdCount = $null
try {
    $rawIds = (Get-Content -LiteralPath $Paths.PromptIds -Raw).Trim()
    if ($rawIds) { $promptIdCount = @($rawIds -split ',').Count }
} catch { $promptIdCount = $null }

# Artifact provenance from the prepared manifests. Only file names, sizes and
# hashes are recorded: the manifests embed private absolute source paths.
$artifactManifest = Read-PreparedManifest -Path (Join-Path $Paths.ArtifactDir 'prepared.json')
$artifactShards = $null
if ($artifactManifest -and $artifactManifest.shards) {
    $artifactShards = @($artifactManifest.shards | ForEach-Object {
        [ordered]@{
            name          = (Split-Path -Leaf $_.path)
            bytes         = $_.bytes
            header_sha256 = $_.header_sha256
        }
    })
}
$mtpManifest = Read-PreparedManifest -Path (Join-Path $Paths.MtpDir 'prepared.json')
$actualSlots = Get-ActualExpertSlots -LogPath $logPath

$meta = [ordered]@{
    experiment              = $Experiment
    configuration_label     = $expLabel
    run_timestamp_local     = $stamp
    max_context             = $Settings.MaxContext
    max_new                 = $Settings.MaxNew
    spec                    = $Settings.Spec
    expert_cache            = $Settings.ExpertCache
    actual_expert_slots     = $actualSlots
    vram_reserve_mib        = $Settings.VramReserveMib
    vram_reserve_overridden = ($Settings.VramReserveMib -gt 0)
    device_id               = 0
    executable              = $Paths.StrataExe
    executable_sha256       = $exeHash
    repository_head         = $gitCommit
    artifact_id             = (Split-Path -Leaf $Paths.ArtifactDir)
    artifact_strata_pin     = $(if ($artifactManifest) { $artifactManifest.strata_pin } else { $null })
    artifact_prepared_id    = $(if ($artifactManifest) { $artifactManifest.id } else { $null })
    artifact_shards         = $artifactShards
    ple_source              = (Split-Path -Leaf $Paths.PleGguf)
    mtp_artifact            = $Paths.MtpDir
    mtp_experts_format      = $(if ($mtpManifest) { $mtpManifest.ExpertsFormat } else { $null })
    mtp_tensor_count        = $(if ($mtpManifest) { $mtpManifest.TensorCount } else { $null })
    mtp_validated           = $(if ($mtpManifest) { $mtpManifest.Validated } else { $null })
    mtp_source_gguf         = $(if ($mtpManifest -and $mtpManifest.SourceGGUF) { Split-Path -Leaf $mtpManifest.SourceGGUF } else { $null })
    prompt_ids              = $Paths.PromptIds
    prompt_ids_sha256       = $promptHash
    prompt_id_count         = $promptIdCount
    log_file                = $logPath
    command_line            = $commandLine
    exit_code               = $exitCode
}
try {
    $meta | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $metaPath -Encoding UTF8
    Write-Host "Metadata: $metaPath"
} catch {
    Write-Host "Could not write metadata: $_" -ForegroundColor Yellow
}

Write-Host ''
if ($exitCode -eq 0) {
    Write-Host "Completed with exit code 0. Log: $logPath" -ForegroundColor Green
    Write-Host 'Extract metrics with: python scripts\parse_engine_log.py "<log>"'
} else {
    Write-Host "FAILED with exit code $exitCode. Log: $logPath" -ForegroundColor Red
}
exit $exitCode
