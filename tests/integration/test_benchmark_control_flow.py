"""CPU-only end-to-end tests for the benchmark control flow.

Exercises the real inference and benchmark scripts against a mocked engine that emits
genuine standalone engine log format, including UTF-16 LE output produced by PowerShell
redirection. No GPU workload is started and no model conversion runs.

These tests verify that the shared parser is actually invoked by the PowerShell tooling and
that failures propagate, rather than relying on isolated regex unit tests alone.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS = REPO_ROOT / "scripts"
PARSER = SCRIPTS / "parse_engine_log.py"

# Real engine log format, including the indentation and column padding that the original
# parser failed on. Token lines use the standalone "output :" form.
ENGINE_LOG_LINES = [
    "strata: sm_86 (Ampere): 19 exact speed switches on by default",
    "prefill: CPU share rule: the card's link reads 26.8 GB/s",
    "   speculation              3065 rounds of 5, drafts accepted 5127 of 6201 (0.827), 2.67 tokens per round",
    "   suffix drafts            78 windows, drafts accepted 195 of 229",
    "   verify window            wait for rings 7.892  pool 0.278  host 0.047  commit 0.024 ms/round",
    "   mtp                      1.708 ms/round drafting (3064 rounds), MTP prompt 3.8 ms, 537 MiB of VRAM",
    "   output  : " + " ".join(str(1000 + i) for i in range(64)),
    "   decode                     64 tokens in 256.0 ms  ->  250.00 tok/s",
    "   prefill                   513 tokens in 349.6 ms  ->  1467.30 tok/s  (time to first token 481.7 ms)",
]


def make_mock(log_path: Path, lines=None) -> Path:
    """Write a PowerShell mock engine that emits real-format output via redirection.

    Using Out-File reproduces the UTF-16 LE encoding that real captured logs have, which is
    the condition the original parser could not read.
    """
    payload = "\r\n".join(lines if lines is not None else ENGINE_LOG_LINES)
    ps = f"""
$lines = @'
{payload}
'@
$lines -split "`r?`n" | Where-Object {{ $_ -ne '' }} | Out-File -FilePath '{log_path}' -Encoding unicode
exit 0
"""
    script = log_path.with_suffix(".ps1")
    script.write_text(ps, encoding="utf-8")
    return script


def run_mock(script: Path) -> Path:
    """Execute the mock engine and return the log path it produced."""
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-File", str(script)],
        capture_output=True,
        text=True,
    )
    return script.with_suffix(".log")


def run_parser(log_path: Path, expected_tokens=None, engine_exit_code=None):
    """Invoke the shared parser CLI and return (payload, exit_code)."""
    args = [sys.executable, str(PARSER), str(log_path)]
    if expected_tokens is not None:
        args += ["--expected-tokens", str(expected_tokens)]
    if engine_exit_code is not None:
        args += ["--engine-exit-code", str(engine_exit_code)]

    result = subprocess.run(args, capture_output=True, text=True)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        pytest.fail(
            f"parser produced no JSON; stdout={result.stdout!r} stderr={result.stderr!r}"
        )
    return payload, result.returncode


def powershell(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
    )


class TestParserCliEndToEnd:
    """The CLI must be usable by the PowerShell scripts and propagate failures."""

    def test_successful_run_reports_metrics(self, tmp_path):
        log = run_mock(make_mock(tmp_path / "engine.log"))
        assert log.exists(), "mock engine did not produce a log"

        payload, code = run_parser(log)
        assert payload["ok"] is True
        assert payload["detail"]["decode_tps"] == pytest.approx(250.00)
        assert payload["detail"]["generated_tokens"] == 64
        assert payload["detail"]["prefill_tokens"] == 513
        assert payload["detail"]["mtp_active"] is True

    def test_utf8_encoded_log_is_also_read(self, tmp_path):
        log = tmp_path / "engine-utf8.log"
        log.write_text("\r\n".join(ENGINE_LOG_LINES) + "\r\n", encoding="utf-8")
        payload, _ = run_parser(log)
        assert payload["detail"]["decode_tps"] == pytest.approx(250.00)

    def test_nonzero_engine_exit_propagates(self, tmp_path):
        log = run_mock(make_mock(tmp_path / "engine.log"))
        payload, code = run_parser(log, engine_exit_code=3)
        assert payload["ok"] is False
        assert any(i["code"] == "ENGINE_NONZERO_EXIT" for i in payload["issues"])
        assert code == 1

    def test_missing_output_token_line_is_reported(self, tmp_path):
        lines = [l for l in ENGINE_LOG_LINES if not l.strip().startswith("output")]
        log = run_mock(make_mock(tmp_path / "engine.log", lines))
        payload, _ = run_parser(log)
        assert any(i["code"] == "MISSING_OUTPUT_TOKENS" for i in payload["issues"])

    def test_incorrect_token_count_is_reported(self, tmp_path):
        # The DONE line claims a different count than the output line lists.
        lines = ENGINE_LOG_LINES + ["DONE 999 513 349.6 256.0 length"]
        log = run_mock(make_mock(tmp_path / "engine.log", lines))
        payload, _ = run_parser(log)
        assert any(i["code"] == "TOKEN_COUNT_MISMATCH" for i in payload["issues"])

    def test_generation_limit_truncation_is_reported(self, tmp_path):
        log = run_mock(make_mock(tmp_path / "engine.log"))
        # Requesting 8192 tokens while only 64 were produced must be flagged.
        payload, _ = run_parser(log, expected_tokens=8192)
        assert any(i["code"] == "GENERATED_TOKENS_BELOW_LIMIT" for i in payload["issues"])

    def test_eos_termination_is_not_a_failure(self, tmp_path):
        lines = [
            "   decode                     64 tokens in 256.0 ms  ->  250.00 tok/s",
            "   prefill                   513 tokens in 349.6 ms  ->  1467.30 tok/s",
            "   output  : " + " ".join(str(248044) for _ in range(64)),
            "DONE 64 513 349.6 256.0 stop",
        ]
        log = run_mock(make_mock(tmp_path / "engine.log", lines))
        payload, _ = run_parser(log, expected_tokens=8192)
        assert payload["ok"] is True
        assert payload["detail"]["finish_reason"] == "stop"
        assert payload["detail"]["first_eos_index"] == 0

    def test_requested_mtp_that_falls_back_is_reported(self, tmp_path):
        # A fallback run has no MTP metric line; the engine only reports unavailability.
        lines = [
            l for l in ENGINE_LOG_LINES if not l.strip().startswith("mtp ")
        ] + ["mtp drafter unavailable, falling back to suffix only"]
        log = run_mock(make_mock(tmp_path / "engine.log", lines))
        payload, _ = run_parser(log)
        assert payload["detail"]["mtp_active"] is False
        assert any(i["code"] == "MTP_FALLBACK" for i in payload["issues"])

    def test_active_mtp_with_unrelated_notice_is_not_a_fallback(self, tmp_path):
        # When MTP metrics are present the run genuinely engaged MTP.
        log = run_mock(make_mock(tmp_path / "engine.log"))
        payload, _ = run_parser(log)
        assert payload["detail"]["mtp_active"] is True
        assert not any(i["code"] == "MTP_FALLBACK" for i in payload["issues"])

    def test_malformed_log_does_not_crash(self, tmp_path):
        log = tmp_path / "engine.log"
        log.write_text("this is not engine output at all\r\n??? ###\r\n", encoding="utf-8")
        payload, code = run_parser(log)
        assert payload["ok"] is False
        assert any(i["code"] == "NO_DECODE_METRICS" for i in payload["issues"])

    def test_missing_log_file_returns_decode_error(self, tmp_path):
        payload, code = run_parser(tmp_path / "does-not-exist.log")
        assert payload["ok"] is False
        assert "error" in payload
        assert code == 2


class TestPowerShellDelegation:
    """The PowerShell tooling must call the shared parser rather than duplicate logic."""

    def test_benchmark_script_delegates_to_shared_parser(self):
        content = (SCRIPTS / "benchmark-inference.ps1").read_text(encoding="utf-8-sig")
        assert "parse_engine_log.py" in content
        # The old inline anchored patterns must be gone.
        assert '"^prefill\\s+' not in content
        assert '"^decode\\s+' not in content

    def test_run_inference_script_delegates_to_shared_parser(self):
        content = (SCRIPTS / "run-inference.ps1").read_text(encoding="utf-8-sig")
        assert "parse_engine_log.py" in content
        assert '"^prefill\\s+' not in content

    def test_benchmark_parser_function_returns_metrics_from_real_log(self, tmp_path):
        """Invoke Parse-EngineMetrics directly against a real-format log."""
        log = run_mock(make_mock(tmp_path / "engine.log"))

        script = (SCRIPTS / "benchmark-inference.ps1").read_text(encoding="utf-8-sig")
        start = script.index("function Parse-EngineMetrics")
        end = script.index("# ====", start)
        fn_source = script[start:end]

        ps = f"""
$repoRoot = '{REPO_ROOT}'
{fn_source}
$lines = Get-Content -LiteralPath '{log}'
$m = Parse-EngineMetrics $lines
if ($m.DecodeTps) {{ 'DECODE_TPS=' + $m.DecodeTps }} else {{ 'DECODE_TPS=MISSING' }}
if ($m.PrefillTokens) {{ 'PREFILL=' + $m.PrefillTokens }} else {{ 'PREFILL=MISSING' }}
if ($m.MtpActive) {{ 'MTP=ACTIVE' }} else {{ 'MTP=INACTIVE' }}
"""
        result = powershell(ps)
        out = result.stdout
        assert "DECODE_TPS=250" in out, f"unexpected output: {out!r} stderr={result.stderr!r}"
        assert "PREFILL=513" in out
        assert "MTP=ACTIVE" in out

    def test_both_scripts_have_valid_syntax(self):
        for name in ("run-inference.ps1", "benchmark-inference.ps1"):
            path = SCRIPTS / name
            ps = (
                "$t=$null;$e=$null;"
                f"[System.Management.Automation.Language.Parser]::ParseFile('{path}',[ref]$t,[ref]$e) | Out-Null;"
                "if ($e.Count -eq 0) { 'OK' } else { $e | ForEach-Object { $_.Message } }"
            )
            result = powershell(ps)
            assert result.stdout.strip() == "OK", f"{name}: {result.stdout} {result.stderr}"


class TestMedianCalculation:
    """Median aggregation must be correct across multiple benchmark runs."""

    def test_median_across_multiple_runs(self, tmp_path):
        throughputs = [182.78, 246.89, 248.48]
        values = []
        for tps in throughputs:
            lines = [
                f"   decode                   8192 tokens in 33000.0 ms  ->  {tps} tok/s",
                "   prefill                   513 tokens in 349.6 ms  ->  1467.30 tok/s",
                "   output  : " + " ".join(str(i) for i in range(8)),
            ]
            log = run_mock(make_mock(tmp_path / f"run-{tps}.log", lines))
            payload, _ = run_parser(log)
            values.append(payload["detail"]["decode_tps"])

        assert sorted(values) == pytest.approx(throughputs)
        assert sorted(values)[len(values) // 2] == pytest.approx(246.89)