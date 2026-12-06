# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Qwen4 model preparation workflow that don't require actual GGUF files."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

# Add repository root to path for imports
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts.inference_model import REPOSITORY, STRATA_PIN


class PreparationScriptTests(unittest.TestCase):
    """Test the preparation script structure and basic functionality without requiring model files."""

    def test_prepare_script_exists_and_is_executable(self):
        """Verify the prepare-model.ps1 script exists and has correct structure."""
        script = REPOSITORY / "scripts" / "prepare-model.ps1"
        self.assertTrue(script.exists(), f"Preparation script not found: {script}")
        
        # Read script content and verify key sections
        content = script.read_text(encoding="utf-8")
        self.assertIn("CmdletBinding()", content)
        self.assertIn("param(", content)
        self.assertIn("$ModelDir", content)
        self.assertIn("$CacheDir", content)
        self.assertIn("$Convert", content)
        self.assertIn("$SkipInspect", content)

    def test_inference_model_module_exports_required_symbols(self):
        """Verify inference_model.py exports the required constants and functions."""
        from scripts.inference_model import REPOSITORY, STRATA_PIN, inspect_source, validate_prepared, prepare
        
        self.assertEqual(REPOSITORY, Path(__file__).resolve().parents[2])
        self.assertEqual(STRATA_PIN, "a653051aedbb93dd99473d8bbc6ad23461bb65f6")
        self.assertTrue(callable(inspect_source))
        self.assertTrue(callable(validate_prepared))
        self.assertTrue(callable(prepare))

    def test_strata_tools_exist(self):
        """Verify the required Strata tools are present."""
        strata_root = REPOSITORY / "Strata"
        if not strata_root.exists():
            self.skipTest("Strata repository not present")
        
        tools_dir = strata_root / "terminal" / "tools"
        self.assertTrue((tools_dir / "qwen4_split_gguf.py").exists())
        self.assertTrue((tools_dir / "iq_pack.py").exists())
        
        control_dir = strata_root / "terminal" / "strata_control"
        self.assertTrue((control_dir / "qwen4_family.py").exists())

    def test_prepare_script_help(self):
        """Test that the prepare script can show help without errors."""
        script = REPOSITORY / "scripts" / "prepare-model.ps1"
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
             f"& '{script}' -? 2>&1 | Out-String"],
            capture_output=True, text=True, check=False, timeout=10)
        
        # Should not crash (exit code may be non-zero for help, but shouldn't error)
        self.assertNotIn("Exception", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_inference_model_import_without_strata(self):
        """Test that inference_model can be imported even if Strata is not at the pinned version."""
        # This should not raise an import error, even if upstream() would fail
        from scripts.inference_model import REPOSITORY, STRATA_PIN, GIB, PLE, EXPERT_TYPES
        
        self.assertIsInstance(REPOSITORY, Path)
        self.assertIsInstance(STRATA_PIN, str)
        self.assertEqual(GIB, 1024**3)
        self.assertEqual(PLE, "per_layer_token_embd.weight")
        self.assertIsInstance(EXPERT_TYPES, set)


class CMakeIntegrationTests(unittest.TestCase):
    """Test that the CMake integration for Strata Qwen4 GGUF is properly structured."""

    def test_cmake_file_exists(self):
        """Verify the StrataQwen4Gguf.cmake file exists."""
        cmake_file = REPOSITORY / "cmake" / "StrataQwen4Gguf.cmake"
        self.assertTrue(cmake_file.exists(), f"CMake file not found: {cmake_file}")

    def test_cmake_includes_pinned_module(self):
        """Verify the CMake file includes the StrataPinned module."""
        cmake_file = REPOSITORY / "cmake" / "StrataQwen4Gguf.cmake"
        content = cmake_file.read_text(encoding="utf-8")
        self.assertIn("include(\"${CMAKE_CURRENT_LIST_DIR}/StrataPinned.cmake\")", content)

    def test_cmake_has_option(self):
        """Verify the CMake file defines the enable option."""
        cmake_file = REPOSITORY / "cmake" / "StrataQwen4Gguf.cmake"
        content = cmake_file.read_text(encoding="utf-8")
        self.assertIn("option(INFERION_ENABLE_STRATA_QWEN4_GGUF", content)

    def test_main_cmake_includes_qwen4_module(self):
        """Verify the main CMakeLists.txt includes the Qwen4 GGUF module."""
        cmake_main = REPOSITORY / "CMakeLists.txt"
        content = cmake_main.read_text(encoding="utf-8")
        self.assertIn("include(cmake/StrataQwen4Gguf.cmake)", content)


if __name__ == "__main__":
    unittest.main()