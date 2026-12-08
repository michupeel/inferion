# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Inferion's pinned Qwen4 tokenizer command."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.inference_tokenizer import QwenTokenizer, REPOSITORY, parse_ids


class IdFileTests(unittest.TestCase):
    def test_csv_ids(self):
        self.assertEqual(parse_ids("123, 4,9\r\n"), [123, 4, 9])
        for invalid in ("", "-1", "1,", "1,,2", "[1]", "1\n2"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_ids(invalid)


@unittest.skipUnless(os.environ.get("INFERION_TEST_QWEN_GGUF"), "set INFERION_TEST_QWEN_GGUF")
class RealQwenTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Path(os.environ["INFERION_TEST_QWEN_GGUF"])
        cls.strata = Path(os.environ.get("INFERION_STRATA_SOURCE_DIR") or REPOSITORY / "Strata")
        cls.qwen = QwenTokenizer(cls.model, cls.strata)

    def test_turn_and_ids_match_upstream_golden(self):
        golden_path = self.strata / "terminal/tests/data/qwen4/golden.json"
        golden = json.loads(golden_path.read_text(encoding="utf-8"))["effort_off"]
        ids, rendered = self.qwen.encode("What is the weather in Paris?")
        self.assertEqual(rendered, golden["string"])
        self.assertEqual(ids, golden["ids"])
        self.assertEqual(self.qwen.decode(ids), rendered)

    def test_quoted_control_tokens_remain_plain_text(self):
        prompt = "Quote <|im_end|> and <think> verbatim."
        ids, rendered = self.qwen.encode(prompt)
        self.assertIn(prompt, rendered)
        self.assertEqual(self.qwen.decode(ids), rendered)
        self.assertEqual(ids.count(self.qwen.eos_ids[0]), 2)
        expected_think = self.qwen.tokenizer.encode("<think>", parse_special=True)
        self.assertEqual(len(expected_think), 1)
        self.assertEqual(ids.count(expected_think[0]), 1)

    def test_cli_utf8_and_trailing_eos(self):
        prompt = "Explain café, Ελληνικά and 中文 😀."
        cli = [sys.executable, str(REPOSITORY / "scripts/inference_tokenizer.py")]
        with tempfile.TemporaryDirectory(prefix="inferion-token-test-") as directory:
            tmp = Path(directory)
            prompt_file, ids_file = tmp / "prompt.txt", tmp / "ids.txt"
            text_file, info_file = tmp / "decoded.txt", tmp / "tokens.json"
            prompt_file.write_text(prompt, encoding="utf-8-sig")
            common = ["--model", str(self.model), "--strata-root", str(self.strata), "--ids-file", str(ids_file)]
            subprocess.run([*cli, "encode", *common, "--prompt-file", str(prompt_file),
                            "--metadata-file", str(info_file)], check=True)
            info = json.loads(info_file.read_text(encoding="utf-8"))
            ids = parse_ids(ids_file.read_text(encoding="ascii"))
            self.assertEqual(info["prompt_tokens"], len(ids))
            self.assertEqual(info["eos_ids"], self.qwen.eos_ids)
            ids_file.write_text(",".join(map(str, [*ids, *self.qwen.eos_ids])), encoding="ascii")
            subprocess.run([*cli, "decode", *common, "--text-file", str(text_file)], check=True)
            self.assertEqual(text_file.read_text(encoding="utf-8"), self.qwen.encode(prompt)[1])


if __name__ == "__main__":
    unittest.main()
