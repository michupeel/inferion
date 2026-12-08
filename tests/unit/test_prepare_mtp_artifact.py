"""CPU-only tests for MTP artifact preparation safety.

Exercises the completeness validation used by scripts/prepare-mtp-artifact.ps1
with lightweight synthetic fixtures. No model conversion is executed and no GPU
workload is started; the working production artifact is never modified.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "scripts" / "prepare-mtp-artifact.ps1"


def run_validation(artifact_dir: Path) -> list:
    """Invoke the script's Test-MtpArtifactComplete against a fixture directory.

    The function is extracted from the script source so the tests exercise the same
    code path the production script uses, without running a conversion.
    """
    ps = f"""
$ErrorActionPreference = 'Stop'
$source = Get-Content -LiteralPath '{SCRIPT}' -Raw
$start = $source.IndexOf('function Test-MtpArtifactComplete')
$end = $source.IndexOf('# Determine output directory')
Invoke-Expression $source.Substring($start, $end - $start)
$problems = @(Test-MtpArtifactComplete -Dir '{artifact_dir}' -Format iq4_nl)
if ($problems.Count -eq 0) {{ 'COMPLETE' }} else {{ $problems -join '|' }}
"""
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True,
        text=True,
    )
    out = result.stdout.strip()
    if not out:
        pytest.fail(f"validation script produced no output; stderr: {result.stderr}")
    return [] if out == "COMPLETE" else out.split("|")


def write_fixture(
    root: Path,
    *,
    dense_rows=2,
    dense_extra_bytes=0,
    n_expert=4,
    blob_bytes=64,
    experts_extra_bytes=0,
    empty_files=False,
) -> Path:
    """Create a synthetic artifact directory with the given properties."""
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    offset = 0
    for i in range(dense_rows):
        length = 32
        rows.append(f"tensor.{i}.weight f32 1 {length} {offset} {length}")
        offset += length

    if dense_extra_bytes:
        # Extend the last tensor's declared length beyond the file it describes.
        parts = rows[-1].split()
        parts[5] = str(int(parts[5]) + dense_extra_bytes)
        rows[-1] = " ".join(parts)

    (root / "dense.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "experts.txt").write_text(
        f"format native\ngu_type 20\nd_type 20\nn_expert {n_expert}\n"
        f"n_embd 2048\nn_ff 512\nblob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )

    dense_len = offset + dense_extra_bytes
    experts_len = n_expert * blob_bytes + experts_extra_bytes

    # dense_extra_bytes inflates only the manifest, leaving dense.bin short so the
    # declared end offset exceeds the actual file length (simulated truncation).
    dense_file_len = offset if dense_extra_bytes else dense_len

    (root / "dense.bin").write_bytes(b"\x01" * (0 if empty_files else dense_file_len))
    (root / "experts.bin").write_bytes(b"\x02" * (0 if empty_files else experts_len))
    return root


class TestArtifactValidation:
    def test_complete_fixture_is_accepted(self, tmp_path):
        fixture = write_fixture(tmp_path / "artifact")
        assert run_validation(fixture) == []

    def test_missing_experts_file_is_rejected(self, tmp_path):
        fixture = write_fixture(tmp_path / "artifact")
        (fixture / "experts.bin").unlink()
        problems = run_validation(fixture)
        assert any("missing file: experts.bin" in p for p in problems)

    def test_dense_bin_alone_is_not_sufficient(self, tmp_path):
        # The previous implementation treated dense.bin alone as proof of a complete
        # artifact. This is the regression that the fix addresses.
        fixture = write_fixture(tmp_path / "artifact")
        (fixture / "experts.txt").unlink()
        (fixture / "experts.bin").unlink()
        assert (fixture / "dense.bin").exists()
        problems = run_validation(fixture)
        assert len(problems) >= 2

    def test_empty_file_is_rejected(self, tmp_path):
        fixture = write_fixture(tmp_path / "artifact", empty_files=True)
        problems = run_validation(fixture)
        assert any("empty file" in p for p in problems)

    def test_truncated_dense_bin_is_rejected(self, tmp_path):
        # dense.txt declares more bytes than dense.bin actually holds.
        fixture = write_fixture(tmp_path / "artifact", dense_extra_bytes=4096)
        problems = run_validation(fixture)
        assert any("dense.bin length" in p for p in problems)

    def test_expert_blob_size_mismatch_is_rejected(self, tmp_path):
        # experts.bin does not equal n_expert * blob_bytes.
        fixture = write_fixture(tmp_path / "artifact", experts_extra_bytes=128)
        problems = run_validation(fixture)
        assert any("experts.bin length" in p for p in problems)

    def test_missing_metadata_key_is_rejected(self, tmp_path):
        fixture = write_fixture(tmp_path / "artifact")
        (fixture / "experts.txt").write_text(
            "format native\ngu_type 20\n", encoding="utf-8"
        )
        problems = run_validation(fixture)
        assert any("experts.txt missing" in p for p in problems)

    def test_empty_dense_manifest_is_rejected(self, tmp_path):
        fixture = write_fixture(tmp_path / "artifact")
        (fixture / "dense.txt").write_text("\n\n", encoding="utf-8")
        problems = run_validation(fixture)
        assert any("no tensor rows" in p for p in problems)

    def test_malformed_dense_row_is_rejected(self, tmp_path):
        fixture = write_fixture(tmp_path / "artifact")
        (fixture / "dense.txt").write_text("broken row\n", encoding="utf-8")
        problems = run_validation(fixture)
        assert any("malformed dense.txt row" in p for p in problems)


class TestProductionArtifactUntouched:
    """The currently working artifact must remain valid and unmodified."""

    def test_production_artifact_validates_when_present(self):
        production = (
            REPO_ROOT / "build-recovery" / "model-cache" / "mtp-qwen4-35b-a3b-iq4_nl"
        )
        if not production.exists():
            pytest.skip("Production MTP artifact not present on this machine")

        before = {p.name: p.stat().st_size for p in sorted(production.iterdir())}
        problems = run_validation(production)
        after = {p.name: p.stat().st_size for p in sorted(production.iterdir())}

        assert problems == [], f"production artifact failed validation: {problems}"
        assert before == after, "validation must not modify the production artifact"


class TestScriptSyntax:
    def test_script_parses_without_errors(self):
        ps = (
            "$t=$null;$e=$null;"
            f"[System.Management.Automation.Language.Parser]::ParseFile('{SCRIPT}',[ref]$t,[ref]$e) | Out-Null;"
            "if ($e.Count -eq 0) { 'OK' } else { $e | ForEach-Object { $_.Message } }"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True,
            text=True,
        )
        assert result.stdout.strip() == "OK", result.stdout + result.stderr

    def test_script_has_no_hardcoded_user_paths(self):
        content = SCRIPT.read_text(encoding="utf-8-sig")
        assert "C:\\Users" not in content
        user = os.environ.get("USERNAME", "")
        if user:
            assert user not in content