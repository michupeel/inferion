"""Consolidate archived engine logs into sanitized machine-readable benchmark records.

Reads the real Strata engine logs under build-recovery/ and emits one JSON record per
individual measured run, preserving every measurement rather than only averages.

Provenance handling:
- The repository HEAD at consolidation time is recorded for each run.
- Values that cannot be recovered for a historical run are listed under
  "unknown_fields" instead of being invented.

No GPU workload is executed; this script only reads existing logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from parse_engine_log import (  # noqa: E402
    aggregate_runs,
    detect_eos,
    parse_engine_output,
    validate_result,
)

SUITES: Dict[str, dict] = {
    "manual-baseline": {
        "suite_id": "short-coding",
        "description": (
            "Short coding workload (1024 generated tokens) plus a 512-token "
            "repetitive suffix baseline"
        ),
        "expected_generated_tokens": None,
    },
    "long-coding": {
        "suite_id": "long-coding",
        "description": "Long coding workload, 8192 generated tokens",
        "expected_generated_tokens": 8192,
    },
}

_RE_ARCH = re.compile(r"strata:\s*(sm_\d+)\s*\(([^)]*)\)")


def git_head() -> Optional[str]:
    """Return the current repository HEAD, or None when unavailable."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a log file so records stay traceable."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def parse_timestamp(name: str) -> Optional[str]:
    """Extract the run timestamp embedded in a log filename, if present."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})", name)
    if not m:
        return None
    return f"{m.group(1)}T{m.group(2)}:{m.group(3)}:{m.group(4)}"


def classify_run(name: str, result) -> str:
    """Derive a stable configuration label from the log filename and parsed state."""
    stem = name.lower()
    if "no-mtp" in stem:
        return "mtp-disabled-suffix-enabled"
    if "baseline-512" in stem:
        return "repetitive-baseline-no-mtp"
    if "no-suffix" in stem:
        return "mtp-enabled-suffix-disabled"
    if result.mtp_active:
        return "mtp-enabled-suffix-enabled"
    # A run with no MTP metrics and no explicit label is a suffix-only baseline.
    if not result.mtp_active:
        return "suffix-only-baseline"
    return "unclassified"


def build_record(log_path: Path, suite: dict, head: Optional[str]) -> dict:
    """Build one sanitized record for a single measured run."""
    result = parse_engine_output(log_path)
    report = validate_result(result, expected_tokens=suite.get("expected_generated_tokens"))

    arch = None
    line_count = 0
    for line in log_path.read_bytes().decode("utf-16-le", errors="replace").splitlines():
        stripped = line.strip()
        if stripped:
            line_count += 1
        m = _RE_ARCH.search(stripped)
        if m and arch is None:
            arch = {"arch": m.group(1), "name": m.group(2).strip()}

    record = {
        "suite_id": suite["suite_id"],
        "log_file": log_path.name,
        "log_sha256": file_sha256(log_path),
        "run_timestamp_local": parse_timestamp(log_path.name),
        "configuration_label": classify_run(log_path.name, result),
        "requested_spec_depth": draft_depth_from_name(log_path.name),
        "architecture": arch,
        "measurements": {
            "generated_tokens": result.generated_tokens,
            "decode_ms": result.decode_ms,
            "decode_tps": result.decode_tps,
            "prefill_tokens": result.prefill_tokens,
            "prefill_ms": result.prefill_ms,
            "prefill_tps": result.prefill_tps,
            "ttft_ms": result.ttft_ms,
        },
        "speculation": {
            "rounds": result.speculation_rounds,
            "window": result.speculation_window,
            "drafts_accepted": result.drafts_accepted,
            "drafts_proposed": result.drafts_proposed,
            "acceptance_rate": result.draft_acceptance_rate,
            "tokens_per_round": result.tokens_per_round,
        },
        "suffix_speculation": {
            "windows": result.suffix_windows,
            "accepted": result.suffix_accepted,
            "proposed": result.suffix_proposed,
        },
    }
    record["mtp"] = {
        "active": result.mtp_active,
        "drafting_ms_per_round": result.mtp_drafting_ms_per_round,
        "rounds": result.mtp_rounds,
        "prompt_ms": result.mtp_prompt_ms,
        "vram_mib": result.mtp_vram_mib,
    }
    record["verify_window_ms"] = {
        "wait_for_rings": result.wait_for_rings_ms,
        "pool": result.pool_ms,
        "host": result.host_ms,
        "commit": result.commit_ms,
    }
    record["termination"] = {
        "finish_reason": result.finish_reason,
        "engine_generated_reported": result.engine_generated_reported,
        "output_token_count": len(result.output_token_ids),
        "eos_index": detect_eos(result.output_token_ids),
    }
    record["validation"] = {"ok": report.ok, "issues": [asdict(i) for i in report.issues]}
    # Fields that cannot be recovered for a historical run are declared unknown
    # rather than estimated.
    record["unknown_fields"] = [
        "gpu_clock_mhz",
        "gpu_power_limit_w",
        "driver_version",
        "cuda_version",
        "strata_binary_sha256",
        "engine_commit_at_run_time",
    ]
    record["provenance"] = {
        "repository_head_at_consolidation": head,
        "consolidated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_log_encoding": "utf-16-le",
        "log_line_count": line_count,
    }
    return record


def draft_depth_from_name(name: str) -> Optional[int]:
    """Recover the requested speculation depth from the log filename."""
    m = re.search(r"spec(\d+)", name.lower())
    return int(m.group(1)) if m else None


class _Tps:
    """Adapter so aggregate_runs can consume plain throughput values."""

    def __init__(self, value: float):
        self.decode_tps = value

def summarize(suite_records: List[dict]) -> dict:
    """Summarize a suite while keeping every individual run available."""
    tps_values = [r["measurements"]["decode_tps"] for r in suite_records]
    measured = [t for t in tps_values if t > 0]
    return {
        "run_count": len(suite_records),
        "measured_run_count": len(measured),
        "decode_tps_min": round(min(measured), 2) if measured else None,
        "decode_tps_max": round(max(measured), 2) if measured else None,
        "decode_tps_median": (
            aggregate_runs([_Tps(t) for t in measured])["median_decode_tps"]
            if measured
            else None
        ),
    }
def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidate engine logs into JSON records")
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "results" / "consolidated_runs.json"),
        help="Path of the consolidated JSON record file",
    )
    args = parser.parse_args()

    head = git_head()
    records: List[dict] = []
    suites_summary: Dict[str, dict] = {}

    for dirname, suite in SUITES.items():
        log_dir = REPO_ROOT / "build-recovery" / dirname
        if not log_dir.exists():
            print(f"skip {dirname}: directory not present", file=sys.stderr)
            continue

        suite_records = []
        for log_path in sorted(log_dir.glob("*.log")):
            rec = build_record(log_path, suite, head)
            records.append(rec)
            suite_records.append(rec)

        summary = summarize(suite_records)
        summary["description"] = suite["description"]
        suites_summary[suite["suite_id"]] = summary

    output = {
        "schema_version": 1,
        "generated_by": "scripts/consolidate_benchmark_runs.py",
        "note": (
            "Every record reflects the integrated upstream Strata engine, not original "
            "Inferion CUDA kernels. Functional correctness of generated code was not "
            "established for any run; output coherence was assessed from inspected "
            "excerpts and repetition diagnostics only."
        ),
        "suites": suites_summary,
        "runs": records,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(records)} run records to {out_path}")
    for suite_id, summary in suites_summary.items():
        print(
            f"  {suite_id}: {summary['measured_run_count']} measured runs, "
            f"median {summary['decode_tps_median']} tok/s, "
            f"range {summary['decode_tps_min']}-{summary['decode_tps_max']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

