"""CPU-only tests for benchmark run consolidation.

Validates that archived engine logs are converted into complete, sanitized
machine-readable records without inventing unavailable historical metadata.
No GPU workload is executed.
"""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import consolidate_benchmark_runs as cbr  # noqa: E402


class _Result:
    """Minimal stand-in for BenchmarkResult in classification tests."""

    def __init__(self, mtp_active=False):
        self.mtp_active = mtp_active


class TestRunClassification:
    def test_no_mtp_run(self):
        assert cbr.classify_run("no-mtp-2026-12-08T13-08-08.log", _Result()) == (
            "mtp-disabled-suffix-enabled"
        )

    def test_repetitive_baseline(self):
        assert cbr.classify_run("baseline-512-2026-12-07T23-03-04.log", _Result()) == (
            "repetitive-baseline-no-mtp"
        )

    def test_mtp_without_suffix(self):
        assert cbr.classify_run(
            "mtp-spec3-no-suffix-2026-12-08T12-55-10.log", _Result(True)
        ) == "mtp-enabled-suffix-disabled"

    def test_mtp_with_suffix(self):
        assert cbr.classify_run(
            "mtp-spec3-2026-12-47-34.log", _Result(True)
        ) == "mtp-enabled-suffix-enabled"

    def test_suffix_only_baseline_without_mtp_metrics(self):
        # A run with no MTP metrics and no explicit filename label is a suffix-only
        # baseline rather than an unclassified record.
        assert cbr.classify_run("coding-1024.log", _Result(False)) == (
            "suffix-only-baseline"
        )

    def test_spec_depth_recovered_from_name(self):
        assert cbr.draft_depth_from_name("mtp-iq4nl-spec6-2026-12-08T11-29-12.log") == 6
        assert cbr.draft_depth_from_name("no-mtp-2026-12-08T13-08-08.log") is None

    def test_timestamp_extracted(self):
        assert cbr.parse_timestamp("mtp-spec2-2026-12-08T12-52-38.log") == (
            "2026-12-08T12:52:38"
        )

    def test_timestamp_absent(self):
        assert cbr.parse_timestamp("no-timestamp.log") is None


class TestRecordStructure:
    REQUIRED_KEYS = {
        "suite_id",
        "log_file",
        "log_sha256",
        "run_timestamp_local",
        "configuration_label",
        "requested_spec_depth",
        "architecture",
        "measurements",
        "speculation",
        "suffix_speculation",
        "mtp",
        "verify_window_ms",
        "termination",
        "validation",
        "unknown_fields",
        "provenance",
    }

    def test_record_contains_every_required_section(self, tmp_path):
        log = tmp_path / "mtp-spec3-2026-12-47-34.log"
        log.write_bytes(
            (
                "   speculation              3065 rounds of 5, drafts accepted 5127 of 6201 (0.827), 2.67 tokens per round\r\n"
                "   mtp                      1.708 ms/round drafting (3064 rounds), MTP prompt 3.8 ms, 537 MiB of VRAM\r\n"
                "   output  : 1 2 3\r\n"
                "   decode                   8192 tokens in 32968.5 ms  ->  248.48 tok/s\r\n"
                "   prefill                  513 tokens in 349.6 ms  ->  1467.30 tok/s  (time to first token 481.7 ms)\r\n"
            ).encode("utf-16")
        )

        record = cbr.build_record(log, {"suite_id": "long-coding"}, "abc123")
        assert self.REQUIRED_KEYS <= set(record.keys())
        assert record["measurements"]["decode_tps"] == 248.48
        assert record["measurements"]["generated_tokens"] == 8192
        assert record["mtp"]["active"] is True
        assert record["provenance"]["repository_head_at_consolidation"] == "abc123"

    def test_log_digest_is_recorded(self, tmp_path):
        log = tmp_path / "run.log"
        log.write_bytes("   decode 10 tokens in 100.0 ms  ->  100.0 tok/s\r\n".encode("utf-16"))
        record = cbr.build_record(log, {"suite_id": "x"}, None)
        assert len(record["log_sha256"]) == 64

    def test_unavailable_metadata_is_declared_unknown(self, tmp_path):
        log = tmp_path / "run.log"
        log.write_bytes("   decode 10 tokens in 100.0 ms  ->  100.0 tok/s\r\n".encode("utf-16"))
        record = cbr.build_record(log, {"suite_id": "x"}, None)
        # Historical GPU and driver metadata cannot be recovered after the fact;
        # these must be declared unknown rather than estimated.
        assert "driver_version" in record["unknown_fields"]
        assert "cuda_version" in record["unknown_fields"]
        assert "gpu_clock_mhz" in record["unknown_fields"]


class TestSummarization:
    def test_summary_counts_and_spread(self):
        records = [
            {"measurements": {"decode_tps": 182.78}},
            {"measurements": {"decode_tps": 246.89}},
            {"measurements": {"decode_tps": 248.48}},
        ]
        summary = cbr.summarize(records)
        assert summary["run_count"] == 3
        assert summary["measured_run_count"] == 3
        assert summary["decode_tps_min"] == 182.78
        assert summary["decode_tps_max"] == 248.48

    def test_summary_handles_empty_suite(self):
        summary = cbr.summarize([])
        assert summary["run_count"] == 0
        assert summary["decode_tps_median"] is None


class TestConsolidatedOutput:
    """The committed record file must reflect the real archived logs."""

    @pytest.fixture(scope="class")
    def consolidated(self):
        path = REPO_ROOT / "benchmarks" / "results" / "consolidated_runs.json"
        if not path.exists():
            pytest.skip("consolidated_runs.json not generated yet")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_long_coding_suite_has_seven_runs(self, consolidated):
        long_runs = [r for r in consolidated["runs"] if r["suite_id"] == "long-coding"]
        assert len(long_runs) == 7

    def test_every_long_run_generated_8192_tokens(self, consolidated):
        long_runs = [r for r in consolidated["runs"] if r["suite_id"] == "long-coding"]
        assert all(r["measurements"]["generated_tokens"] == 8192 for r in long_runs)

    def test_every_long_run_used_513_prompt_tokens(self, consolidated):
        long_runs = [r for r in consolidated["runs"] if r["suite_id"] == "long-coding"]
        assert all(r["measurements"]["prefill_tokens"] == 513 for r in long_runs)

    def test_best_long_coding_throughput_is_248_48(self, consolidated):
        long_runs = [r for r in consolidated["runs"] if r["suite_id"] == "long-coding"]
        best = max(r["measurements"]["decode_tps"] for r in long_runs)
        assert best == pytest.approx(248.48)

    def test_k2_without_suffix_reproduced(self, consolidated):
        k2_nosuffix = [
            r
            for r in consolidated["runs"]
            if "no-suffix" in r["log_file"] and "spec3" in r["log_file"]
        ]
        values = sorted(r["measurements"]["decode_tps"] for r in k2_nosuffix)
        assert values == pytest.approx([246.89, 248.23])

    def test_no_mtp_baseline_is_182_78(self, consolidated):
        baseline = [r for r in consolidated["runs"] if "no-mtp" in r["log_file"]]
        assert len(baseline) == 1
        assert baseline[0]["measurements"]["decode_tps"] == pytest.approx(182.78)

    def test_historical_307_tok_s_run_preserved(self, consolidated):
        # The non-representative repetitive-suffix experiment must remain on record.
        run = [r for r in consolidated["runs"] if "baseline-512" in r["log_file"]]
        assert len(run) == 1
        assert run[0]["measurements"]["decode_tps"] == pytest.approx(307.0)

    def test_no_run_is_left_unclassified(self, consolidated):
        unclassified = [r for r in consolidated["runs"] if not r["configuration_label"]]
        assert unclassified == []

    def test_note_disclaims_functional_correctness(self, consolidated):
        # Documentation must not imply generated code was validated for quality.
        assert "not established" in consolidated["note"]
        assert "upstream Strata engine" in consolidated["note"]

    def test_output_contains_no_private_paths(self, consolidated):
        # Assert on path shapes rather than any specific account name, so this test does
        # not itself embed a user profile fragment.
        text = json.dumps(consolidated)
        assert "C:\\Users\\" not in text
        assert "/home/" not in text