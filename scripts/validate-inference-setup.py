# SPDX-License-Identifier: Apache-2.0
"""Maintainer-run validation workflow for Qwen4 inference setup.

This script validates the complete inference pipeline without executing GPU workloads.
It stops on the first failure and provides clear diagnostic information.

Usage:
    python scripts/validate-inference-setup.py

Requirements:
    - INFERION_TEST_QWEN_GGUF environment variable set to first GGUF shard
    - Strata repository at pinned commit
    - All dependencies installed (jinja2, regex)
"""
import os
import subprocess
import sys
from pathlib import Path


def run_step(name: str, command: list[str], env: dict | None = None) -> bool:
    """Run a validation step and report success/failure."""
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print('='*60)
    
    try:
        result = subprocess.run(
            command,
            env=env or os.environ.copy(),
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            print(f"[PASS] {name}")
            if result.stdout.strip():
                print(f"Output:\n{result.stdout[:500]}")
            return True
        else:
            print(f"[FAIL] {name} (exit code {result.returncode})")
            if result.stderr.strip():
                print(f"Error:\n{result.stderr[:500]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"[FAIL] {name} (timeout)")
        return False
    except Exception as e:
        print(f"[FAIL] {name} (exception: {e})")
        return False


def main() -> int:
    """Run all validation steps."""
    print("Qwen4 Inference Setup Validation")
    print("="*60)
    
    # Check environment
    gguf_path = os.environ.get("INFERION_TEST_QWEN_GGUF")
    if not gguf_path:
        print("ERROR: INFERION_TEST_QWEN_GGUF environment variable not set")
        print("Set it to the path of the first Qwen4 GGUF shard, e.g.:")
        print('  $env:INFERION_TEST_QWEN_GGUF = "C:\\path\\to\\model-00001-of-00002.gguf"')
        return 1
    
    if not Path(gguf_path).exists():
        print(f"ERROR: GGUF file not found: {gguf_path}")
        return 1
    
    repo_root = Path(__file__).resolve().parent.parent
    
    # Step 1: Verify Strata repository
    if not run_step(
        "Verify Strata repository",
        ["git", "-C", str(repo_root / "Strata"), "rev-parse", "HEAD"]
    ):
        return 1
    
    # Step 2: Run CPU-only structural tests
    if not run_step(
        "CPU-only structural tests",
        [sys.executable, "-m", "pytest", "tests/integration/test_prepare_model_cpu_only.py", "-v"],
        env={**os.environ, "PYTHONPATH": str(repo_root)}
    ):
        return 1
    
    # Step 3: Run tokenizer tests
    if not run_step(
        "Tokenizer validation tests",
        [sys.executable, "-m", "pytest", "tests/integration/test_inference_tokenizer.py::IdFileTests", "-v"],
        env={**os.environ, "PYTHONPATH": str(repo_root)}
    ):
        return 1
    
    # Step 4: Run model inspection test
    if not run_step(
        "Model inspection test",
        [sys.executable, "-m", "pytest", 
         "tests/integration/test_prepare_model.py::PreparationInspectionTests::test_inspect_reports_compatible_split_and_ple",
         "-xvs"],
        env={**os.environ, "PYTHONPATH": str(repo_root), "INFERION_TEST_QWEN_GGUF": gguf_path}
    ):
        return 1
    
    # Step 5: Verify prepare script works
    if not run_step(
        "Prepare script preflight check",
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(repo_root / "scripts" / "prepare-model.ps1"),
         "-ModelDir", str(Path(gguf_path).parent),
         "-CacheDir", "build-recovery\\validation-cache",
         "-SkipInspect"],
        env={**os.environ, "PYTHONPATH": str(repo_root)}
    ):
        return 1
    
    # Step 6: Verify inference script can be parsed (syntax check only)
    inference_script = repo_root / 'scripts' / 'run-inference.ps1'
    if not run_step(
        "Inference script syntax check",
        ["powershell.exe", "-NoProfile", "-Command",
         f"$errors = @(); try {{ [scriptblock]::Create((Get-Content '{inference_script}' -Raw)) }} catch {{ $errors += $_ }}; if ($errors.Count -gt 0) {{ $errors | ForEach-Object {{ Write-Error $_.Exception.Message }}; exit 1 }} else {{ Write-Host 'Script syntax OK'; exit 0 }}"],
        env={**os.environ, "PYTHONPATH": str(repo_root)}
    ):
        return 1
    
    print("\n" + "="*60)
    print("[SUCCESS] ALL VALIDATION STEPS PASSED")
    print("="*60)
    print("\nThe inference setup is ready. To run actual inference:")
    print("1. Build Strata: cmake --build build-recovery --target inferion_strata_qwen4_gguf")
    print("2. Run inference: .\\scripts\\run-inference.ps1 -ModelPath <path> -Prompt 'Your prompt'")
    print("\nNote: Inference requires stopping the development backend first.")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())