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
    parse_engine_output,
    detect_eos,
    compute_summary,
)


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