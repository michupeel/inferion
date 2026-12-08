"""CPU-only tests for the shared engine log parser.

Validates parsing against real engine output format captured from
verified benchmark runs on RTX 3090 (SM86).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

from parse_engine_log import (
    BenchmarkResult,
    EngineLogDecodeError,
    aggregate_runs,
    detect_eos,
    compute_summary,
    median,
    parse_engine_output,
    read_engine_log,
    validate_result,
)


class TestIndentedRealLogFormat:
    """Regression tests for defects found by parsing the archived real logs.

    The original patterns were anchored with ``^`` and the reader assumed UTF-8,
    so every field parsed as zero against genuine engine output.
    """

    REAL_FORMAT_LINES = [
        "strata: sm_86 (Ampere): 19 exact speed switches on by default",
        "prefill: CPU share rule: the card's link reads 26.8 GB/s",
        "   speculation              3065 rounds of 5, drafts accepted 5127 of 6201 (0.827), 2.67 tokens per round",
        "   suffix drafts            78 windows, drafts accepted 195 of 229",
        "   verify window            wait for rings 7.892  pool 0.278  host 0.047  commit 0.024 ms/round; CPU experts 0.06 distinct",
        "   mtp                      1.708 ms/round drafting (3064 rounds), MTP prompt 3.8 ms, 537 MiB of VRAM",
        "   output  : 2 20776 5261 29913 7943 271 550 3983",
        "   decode                   8192 tokens in 32968.5 ms  ->  248.48 tok/s",
        "   prefill                  513 tokens in 349.6 ms  ->  1467.30 tok/s  (time to first token 481.7 ms)",
    ]

    def test_indented_lines_are_parsed(self):
        result = parse_engine_output(self.REAL_FORMAT_LINES)
        assert result.generated_tokens == 8192
        assert result.decode_tps == 248.48
        assert result.prefill_tokens == 513
        assert result.speculation_rounds == 3065
        assert result.mtp_active is True
        assert len(result.output_token_ids) == 8

    def test_prose_prefill_lines_do_not_shadow_metrics(self):
        # The engine prints narrative "prefill:" lines before the metric line.
        result = parse_engine_output(self.REAL_FORMAT_LINES)
        assert result.prefill_ms == 349.6
        assert result.ttft_ms == 481.7

    def test_utf16_le_log_file_is_decoded(self, tmp_path):
        # PowerShell '>' redirection produces UTF-16 LE with a BOM.
        log = tmp_path / "engine.log"
        log.write_bytes(("\r\n".join(self.REAL_FORMAT_LINES) + "\r\n").encode("utf-16"))
        result = parse_engine_output(log)
        assert result.generated_tokens == 8192
        assert result.decode_tps == 248.48

    def test_utf8_log_file_is_decoded(self, tmp_path):
        log = tmp_path / "engine.log"
        log.write_text("\n".join(self.REAL_FORMAT_LINES) + "\n", encoding="utf-8")
        result = parse_engine_output(log)
        assert result.decode_tps == 248.48

    def test_read_engine_log_rejects_undecodable_content(self, tmp_path):
        # Lone surrogates cannot be decoded by any candidate encoding.
        bad = tmp_path / "bad.log"
        bad.write_bytes(b"\xff\xfe" + b"\x00\xd8" * 64)
        with pytest.raises(EngineLogDecodeError):
            read_engine_log(bad)

    def test_read_engine_log_handles_empty_file(self, tmp_path):
        empty = tmp_path / "empty.log"
        empty.write_bytes(b"")
        assert read_engine_log(empty) == []


class TestResultValidation:
    """Validation must surface every inconsistency rather than reporting success."""

    BASE_LINES = [
        "   decode                   1024 tokens in 4470.7 ms  ->  229.05 tok/s",
        "   prefill                  84 tokens in 117.7 ms  ->  713.43 tok/s",
        "   output  : " + " ".join(str(1000 + i) for i in range(1024)),
        "DONE 1024 84 117.7 4470.7 length",
    ]

    def test_clean_result_passes(self):
        result = parse_engine_output(self.BASE_LINES)
        report = validate_result(result, expected_tokens=1024)
        assert report.ok is True
        assert report.issues == []

    def test_nonzero_exit_is_reported(self):
        result = parse_engine_output(self.BASE_LINES)
        report = validate_result(result, engine_exit_code=1)
        assert report.ok is False
        assert any(i.code == "ENGINE_NONZERO_EXIT" for i in report.issues)

    def test_missing_output_tokens_is_reported(self):
        lines = [l for l in self.BASE_LINES if not l.strip().startswith("output")]
        result = parse_engine_output(lines)
        report = validate_result(result)
        assert any(i.code == "MISSING_OUTPUT_TOKENS" for i in report.issues)

    def test_empty_log_reports_no_decode_metrics(self):
        result = parse_engine_output([])
        report = validate_result(result)
        assert any(i.code == "NO_DECODE_METRICS" for i in report.issues)

    def test_token_count_mismatch_is_reported(self):
        lines = self.BASE_LINES[:2] + ["   output  : 1 2 3", "DONE 1024 84 117.7 4470.7 length"]
        result = parse_engine_output(lines)
        report = validate_result(result)
        assert any(i.code == "TOKEN_COUNT_MISMATCH" for i in report.issues)

    def test_short_generation_is_reported(self):
        # No stop reason and fewer tokens than requested: the run ended early for
        # an unexplained reason and must be flagged.
        lines = [
            "   decode                    512 tokens in 2000.0 ms  ->  256.00 tok/s",
            "   output  : " + " ".join(str(i) for i in range(512)),
            "DONE 512 84 100.0 2000.0 error",
        ]
        result = parse_engine_output(lines)
        report = validate_result(result, expected_tokens=1024)
        assert any(i.code == "GENERATED_TOKENS_BELOW_LIMIT" for i in report.issues)

    def test_truncated_run_without_done_line_is_reported(self):
        lines = self.BASE_LINES[:3]  # drop the DONE line
        result = parse_engine_output(lines)
        report = validate_result(result, expected_tokens=1024)
        assert any(i.code == "NO_TERMINATION_LINE" for i in report.issues)

    def test_eos_termination_is_reported_as_clean(self):
        # EOS ends generation before the limit: a legitimate outcome. The decode
        # line and output list must agree with the DONE count for this to pass.
        lines = [
            "   decode                    700 tokens in 3000.0 ms  ->  233.33 tok/s",
            "   prefill                  84 tokens in 117.7 ms  ->  713.43 tok/s",
            "   output  : " + " ".join(str(2000 + i) for i in range(700)),
            "DONE 700 84 117.7 3000.0 stop",
        ]
        result = parse_engine_output(lines)
        assert result.finish_reason == "stop"
        report = validate_result(result, expected_tokens=1024)
        assert report.ok is True

    def test_requested_mtp_that_falls_back_is_reported(self):
        lines = self.BASE_LINES + ["mtp drafter unavailable, falling back to suffix only"]
        result = parse_engine_output(lines)
        assert result.mtp_active is False
        assert result.mtp_fallback_detected is True
        report = validate_result(result)
        assert any(i.code == "MTP_FALLBACK" for i in report.issues)

    def test_active_mtp_is_not_reported_as_fallback(self):
        lines = self.BASE_LINES + [
            "   mtp                      1.708 ms/round drafting (3064 rounds), MTP prompt 3.8 ms, 537 MiB of VRAM"
        ]
        result = parse_engine_output(lines)
        assert result.mtp_active is True
        assert result.mtp_fallback_detected is False


class TestAggregation:
    """Median and spread statistics must preserve individual measurements."""

    def test_median_odd_count(self):
        assert median([1.0, 5.0, 3.0]) == 3.0

    def test_median_even_count(self):
        assert median([246.89, 248.23]) == pytest.approx(247.56)

    def test_median_empty(self):
        assert median([]) == 0.0

    def test_aggregate_keeps_min_max_and_count(self):
        results = [
            BenchmarkResult(decode_tps=182.78, generated_tokens=8192),
            BenchmarkResult(decode_tps=246.89, generated_tokens=8192),
            BenchmarkResult(decode_tps=248.48, generated_tokens=8192),
        ]
        summary = aggregate_runs(results)
        assert summary["runs"] == 3
        assert summary["min_decode_tps"] == 182.78
        assert summary["max_decode_tps"] == 248.48
        assert summary["median_decode_tps"] == 246.89

    def test_aggregate_skips_unmeasured_runs(self):
        results = [BenchmarkResult(decode_tps=0.0), BenchmarkResult(decode_tps=150.33)]
        summary = aggregate_runs(results)
        assert summary["runs"] == 2
        assert summary["measured_runs"] == 1


class TestPrefillParsing:
    def test_prefill_with_ttft(self):
        lines = ["prefill  513 tokens in 334.7 ms  ->  1532.49 tok/s  (time to first token 426.3 ms)"]
        result = parse_engine_output(lines)
        assert result.prefill_tokens == 513
        assert result.prefill_ms == 334.7
        assert result.prefill_tps == 1532.49
        assert result.ttft_ms == 426.3

    def test_prefill_without_ttft(self):
        lines = ["prefill  84 tokens in 117.7 ms  ->  713.43 tok/s"]
        result = parse_engine_output(lines)
        assert result.prefill_tokens == 84
        assert result.ttft_ms == 0.0


class TestDecodeParsing:
    def test_decode_short(self):
        lines = ["decode                   1024 tokens in 4470.7 ms  ->  229.05 tok/s"]
        result = parse_engine_output(lines)
        assert result.generated_tokens == 1024
        assert result.decode_ms == 4470.7
        assert result.decode_tps == 229.05

    def test_decode_long(self):
        lines = ["decode                   8192 tokens in 33658.2 ms  ->  243.39 tok/s"]
        result = parse_engine_output(lines)
        assert result.generated_tokens == 8192
        assert result.decode_tps == 243.39


class TestSpeculationParsing:
    def test_speculation_line(self):
        lines = ["speculation              3661 rounds of 4, drafts accepted 4531 of 5131 (0.883), 2.24 tokens per round"]
        result = parse_engine_output(lines)
        assert result.speculation_rounds == 3661
        assert result.drafts_accepted == 4531
        assert result.drafts_proposed == 5131
        assert result.draft_acceptance_rate == 0.883

    def test_suffix_drafts(self):
        lines = ["suffix drafts            736 windows, drafts accepted 1741 of 2207"]
        result = parse_engine_output(lines)
        assert result.suffix_windows == 736
        assert result.suffix_accepted == 1741


class TestMTPParsing:
    def test_mtp_active(self):
        lines = ["mtp                      0.964 ms/round drafting (3660 rounds), MTP prompt 3.3 ms, 537 MiB of VRAM"]
        result = parse_engine_output(lines)
        assert result.mtp_active is True
        assert result.mtp_drafting_ms_per_round == 0.964
        assert result.mtp_vram_mib == 537

    def test_mtp_inactive(self):
        lines = ["prefill  84 tokens in 127.6 ms  ->  658.49 tok/s"]
        result = parse_engine_output(lines)
        assert result.mtp_active is False


class TestOutputAndDone:
    def test_output_tokens(self):
        lines = ["output  : 2 23288 27325 10417 20776"]
        result = parse_engine_output(lines)
        assert result.output_token_ids == [2, 23288, 27325, 10417, 20776]

    def test_done_stop(self):
        lines = ["DONE 1024 84 127.6 4470.7 stop"]
        result = parse_engine_output(lines)
        assert result.engine_generated_reported == 1024
        assert result.finish_reason == "stop"

    def test_done_length(self):
        lines = ["DONE 8192 513 334.7 33658.2 length"]
        result = parse_engine_output(lines)
        assert result.finish_reason == "length"


class TestEOSDetection:
    def test_eos_found(self):
        assert detect_eos([100, 200, 248046, 300]) == 2

    def test_eos_not_found(self):
        assert detect_eos([100, 200, 300]) == -1


class TestFullLogParsing:
    def test_complete_short_benchmark(self):
        lines = [
            "speculation              527 rounds of 4, drafts accepted 497 of 537 (0.926), 1.94 tokens per round",
            "suffix drafts            6 windows, drafts accepted 11 of 17",
            "mtp                      0.939 ms/round drafting (526 rounds), MTP prompt 0.6 ms, 503 MiB of VRAM",
            "output  : 2 23288 27325 10417",
            "decode                   1024 tokens in 4470.7 ms  ->  229.05 tok/s",
            "prefill                  84 tokens in 117.7 ms  ->  713.43 tok/s  (time to first token 211.6 ms)",
        ]
        result = parse_engine_output(lines)
        assert result.generated_tokens == 1024
        assert result.decode_tps == 229.05
        assert result.mtp_active is True
        assert result.drafts_accepted == 497

    def test_compute_summary(self):
        lines = [
            "decode                   1024 tokens in 4470.7 ms  ->  229.05 tok/s",
            "prefill                  84 tokens in 117.7 ms  ->  713.43 tok/s",
        ]
        result = parse_engine_output(lines)
        summary = compute_summary(result)
        assert summary["generated_tokens"] == 1024
        assert "finish_reason" not in summary


class TestEdgeCases:
    def test_empty_input(self):
        result = parse_engine_output([])
        assert result.generated_tokens == 0

    def test_malformed_lines_ignored(self):
        lines = ["bad line", "decode                   1024 tokens in 4470.7 ms  ->  229.05 tok/s"]
        result = parse_engine_output(lines)
        assert result.generated_tokens == 1024


if __name__ == "__main__":
    pytest.main([__file__, "-v"])