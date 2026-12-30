"""Isolated evaluation harness for generated coding-benchmark candidates.

Runs a task's pytest suite against a candidate solution file in a subprocess
with a wall-clock timeout and a dedicated temporary working directory. The
candidate is never imported into this process; generated code is untrusted.

Usage:
    python evaluate_generated.py --task CB-01 --candidate path/to/solution.py

Exit code 0 means all task tests passed; nonzero means failure or harness error.
The JSON report on stdout records per-test outcomes for aggregation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_task_tests(task_dir: Path, candidate: Path, timeout_s: float) -> dict:
    """Run the task pytest suite against the candidate in an isolated subprocess."""
    test_file = task_dir / "tests" / "test_solution.py"
    if not test_file.exists():
        return {"ok": False, "error": f"missing test file: {test_file}"}

    with tempfile.TemporaryDirectory(prefix="cb-eval-") as tmp:
        tmp_path = Path(tmp)
        # Copy the candidate into the sandbox so relative imports cannot escape.
        sandbox_candidate = tmp_path / candidate.name
        sandbox_candidate.write_bytes(candidate.read_bytes())

        env = dict(os.environ)
        env["CB_SOLUTION_MODULE"] = str(sandbox_candidate)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        started = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", str(test_file), "-q", "--no-header", "-p", "no:cacheprovider"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=str(tmp_path),
                env=env,
            )
            elapsed = time.monotonic() - started
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "elapsed_s": round(elapsed, 3),
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-2000:],
            }
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - started
            return {
                "ok": False,
                "exit_code": None,
                "elapsed_s": round(elapsed, 3),
                "error": f"timeout after {timeout_s}s",
            }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a generated coding-benchmark candidate")
    parser.add_argument("--task", required=True, help="Task id, e.g. CB-01")
    parser.add_argument("--candidate", required=True, help="Path to the candidate solution file")
    parser.add_argument("--tasks-root", default=None, help="Override the tasks root directory")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-task wall-clock timeout in seconds")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    tasks_root = Path(args.tasks_root) if args.tasks_root else repo_root / "benchmarks" / "coding" / "tasks"
    task_dir = tasks_root / args.task
    candidate = Path(args.candidate)

    if not task_dir.exists():
        print(json.dumps({"ok": False, "error": f"unknown task: {args.task}"}))
        return 2
    if not candidate.exists():
        print(json.dumps({"ok": False, "error": f"candidate not found: {candidate}"}))
        return 2

    result = run_task_tests(task_dir, candidate, args.timeout)
    result["task"] = args.task
    result["candidate"] = str(candidate)
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())