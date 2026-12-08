# SPDX-License-Identifier: Apache-2.0
"""CPU-only prompt and token I/O for the pinned Strata Qwen4 engine."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


DEFAULT_PROMPT = "Explain gravity in one sentence."
REPOSITORY = Path(__file__).resolve().parent.parent
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_REQUEST_BYTES = 256 * 1024


def read_request(path: Path) -> str:
    with path.open("rb") as stream:
        data = stream.read(MAX_REQUEST_BYTES + 1)
    if len(data) > MAX_REQUEST_BYTES:
        raise ValueError("request file exceeds the tokenizer input limit")
    return data.decode("utf-8-sig")


class QwenTokenizer:
    """Read only GGUF metadata, then use Strata's tokenizer and renderer."""

    def __init__(self, model: Path, strata_root: Path):
        terminal = strata_root.resolve() / "terminal"
        if not (terminal / "tools" / "strata_tokenizer.py").is_file():
            raise ValueError("Strata tokenizer sources are missing from the pinned checkout")
        sys.path[:0] = [str(terminal), str(terminal / "tools")]

        from gguf_reader import GGUFFile
        from serve import frontend, qwen4_dialect
        from strata_tokenizer import Tokenizer

        class BoundedHeader(GGUFFile):
            def _read(self, file, n):
                if self._pos + n > MAX_HEADER_BYTES:
                    raise ValueError("GGUF metadata exceeds the supported header size")
                return super()._read(file, n)

            def _count(self, file, count, min_bytes, what):
                if self._pos + count * min_bytes > MAX_HEADER_BYTES:
                    raise ValueError("GGUF metadata count exceeds the supported header size")
                return super()._count(file, count, min_bytes, what)

        md = BoundedHeader(model).metadata
        if md.get("general.architecture") != "qwen4exp":
            raise ValueError("GGUF architecture must be qwen4exp")
        if md.get("tokenizer.ggml.model") != "gpt2" or md.get("tokenizer.ggml.pre") != "qwen4":
            raise ValueError("GGUF must declare the Qwen4 byte-level BPE tokenizer")
        if md.get("tokenizer.ggml.add_bos_token") or md.get("tokenizer.ggml.add_eos_token"):
            raise ValueError("Qwen4 chat GGUF must use the template's own start and end markers")
        self.template = md.get("tokenizer.chat_template")
        if not isinstance(self.template, str) or not qwen4_dialect.is_qwen4_template(self.template):
            raise ValueError("GGUF must contain the Qwen4 chat template")
        tokens = md.get("tokenizer.ggml.tokens")
        merges = md.get("tokenizer.ggml.merges")
        types = md.get("tokenizer.ggml.token_type")
        if not tokens or not merges or not types or len(tokens) != len(types):
            raise ValueError("GGUF is missing a complete tokenizer vocabulary, merges or token types")
        special = {k: v for k, v in md.items()
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        self.tokenizer = Tokenizer(tokens, merges, types, "qwen4", special)
        self.frontend = frontend
        self.dialect = qwen4_dialect
        self.eos_ids = list(qwen4_dialect.EOS_IDS)
        encoded_stops = [self.tokenizer.encode(marker, parse_special=True)
                         for marker in ("<|im_end|>", "<|endoftext|>")]
        if encoded_stops != [[i] for i in self.eos_ids] or md.get("tokenizer.ggml.eos_token_id") not in self.eos_ids:
            raise ValueError("GGUF EOS markers conflict with the upstream Qwen4 dialect")
        identity = json.dumps([tokens, merges, types, special], ensure_ascii=False, sort_keys=True)
        self.metadata = {
            "architecture": md["general.architecture"],
            "vocab_size": len(tokens),
            "eos_ids": self.eos_ids,
            "tokenizer_sha256": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
            "template_sha256": hashlib.sha256(self.template.encode("utf-8")).hexdigest(),
        }

    def encode(self, prompt: str) -> tuple[list[int], str]:
        if not prompt.strip():
            raise ValueError("prompt must contain text")
        with tempfile.TemporaryDirectory(prefix="inferion-template-") as tmp:
            template_path = Path(tmp) / "chat_template.jinja"
            template_path.write_text(self.template, encoding="utf-8")
            chat = self.frontend.ChatTemplate(template_path)

        literals = self.frontend.literal_tags(self.tokenizer.control_tokens)
        messages = [{"role": "user", "content": prompt}]
        marked, tools, changed = self.frontend.mark_think_literals(messages, None, literals)
        rendered = chat.render(marked, tools=tools, **self.dialect.effort_kwargs("off"))
        plain = ()
        if changed:
            rendered, plain = self.frontend.unmark_think_literals(rendered, literals)
        ids = self.tokenizer.encode(rendered, parse_special=True, plain=plain)
        if not ids or self.tokenizer.decode(ids, errors="strict") != rendered:
            raise ValueError("Qwen4 prompt failed its tokenizer round trip")
        return ids, rendered

    def decode(self, ids: list[int]) -> str:
        if any(i < 0 or i >= len(self.tokenizer.tokens) for i in ids):
            raise ValueError("generated ID is outside the Qwen4 vocabulary")
        end = len(ids)
        while end and ids[end - 1] in self.eos_ids:
            end -= 1
        return self.tokenizer.decode(ids[:end])


def parse_ids(text: str) -> list[int]:
    if not re.fullmatch(r"\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*", text):
        raise ValueError("token ID file must contain comma-separated nonnegative integers")
    return [int(value) for value in text.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "encode", "decode"):
        command = subparsers.add_parser(action)
        command.add_argument("--model", type=Path, required=action != "check",
                             help="first Qwen4 GGUF shard with tokenizer metadata")
        command.add_argument("--strata-root", type=Path,
                             default=Path(os.environ.get("INFERION_STRATA_SOURCE_DIR") or REPOSITORY / "Strata"))
        if action != "check":
            command.add_argument("--ids-file", type=Path, required=True)
        if action == "encode":
            command.add_argument("--prompt-file", type=Path, required=True)
            command.add_argument("--metadata-file", type=Path, required=True)
        if action == "decode":
            command.add_argument("--text-file", type=Path, required=True)
    args = parser.parse_args()
    try:
        import jinja2
        import regex

        if not args.model:
            print(json.dumps({"jinja2": jinja2.__version__, "regex": regex.__version__}))
            return 0
        qwen = QwenTokenizer(args.model, args.strata_root)
        if args.action == "decode":
            text = qwen.decode(parse_ids(read_request(args.ids_file)))
            args.text_file.write_text(text, encoding="utf-8", newline="\n")
        else:
            prompt = read_request(args.prompt_file) if args.action == "encode" else DEFAULT_PROMPT
            ids, _ = qwen.encode(prompt)
            metadata = json.dumps({**qwen.metadata, "prompt_tokens": len(ids)}) + "\n"
            if args.action == "encode":
                args.ids_file.write_text(",".join(map(str, ids)) + "\n", encoding="ascii")
                args.metadata_file.write_text(metadata, encoding="utf-8", newline="\n")
            else:
                print(metadata, end="")
        return 0
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Inferion tokenizer: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
