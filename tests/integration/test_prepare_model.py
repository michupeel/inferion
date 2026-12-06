# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Qwen4 model preparation workflow."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.inference_model import REPOSITORY, inspect_source, upstream


@unittest.skipUnless(os.environ.get("INFERION_TEST_QWEN_GGUF"), "set INFERION_TEST_QWEN_GGUF")
class PreparationInspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Path(os.environ["INFERION_TEST_QWEN_GGUF"])
        upstream()  # Set up Strata tools path

    def test_inspect_reports_compatible_split_and_ple(self):
        manifest, expected = inspect_source(self.model)
        self.assertEqual(manifest["architecture"], "qwen4exp")
        self.assertEqual(len(manifest["shards"]), 2)
        self.assertEqual(manifest["ple_type"] in {"IQ4_NL", "Q5_1", "Q8_0"}, True)
        self.assertIn("blk.0.attn_qkv.weight", expected)
        self.assertNotIn("blk.40.nextn.eh_proj.weight", expected)

    def test_prepare_script_is_cpu_only_and_reports_command(self):
        script = REPOSITORY / "scripts" / "prepare-model.ps1"
        with tempfile.TemporaryDirectory(prefix="inferion-prepare-test-") as directory:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                 "-ModelDir", str(self.model.parent), "-CacheDir", directory, "-SkipInspect"],
                capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("UD-Q4_K_S shards: 2", result.stdout)


if __name__ == "__main__":
    unittest.main()