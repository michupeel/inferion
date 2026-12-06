"""Prepare a pinned Strata qwen4exp trunk from an existing split GGUF."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

REPOSITORY = Path(__file__).resolve().parent.parent
STRATA_PIN = "a653051aedbb93dd99473d8bbc6ad23461bb65f6"
GIB = 1024**3
PLE = "per_layer_token_embd.weight"
EXPERT_TYPES = {"Q4_K", "Q5_K", "Q6_K", "IQ4_XS"}


def upstream():
    root = Path(os.environ.get("INFERION_STRATA_SOURCE_DIR", Path(__file__).resolve().parents[1] / "Strata"))
    rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if rev != STRATA_PIN:
        raise ValueError(f"Strata preparation requires {STRATA_PIN}; found {rev}")
    paths = ["terminal/tools", "terminal/strata_control", "engine/third_party"]
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", *paths]).returncode:
        raise ValueError("Strata preparation tools must match the pinned checkout")
    terminal = root.resolve() / "terminal"
    sys.path[:0] = [str(terminal / "tools"), str(terminal)]
    return terminal


def shard_stamp(gguf):
    stat = gguf.path.stat()
    with gguf.path.open("rb") as f:
        header_hash = hashlib.sha256(f.read(gguf.data_start)).hexdigest()
    return {"path": str(gguf.path), "bytes": stat.st_size,
            "mtime_ns": str(stat.st_mtime_ns), "header_sha256": header_hash}


def check_tensors(gguf):
    names = set()
    end = 0
    for t in sorted(gguf.tensors, key=lambda t: t.offset):
        size = t.expected_bytes()
        if (size is None or size <= 0 or t.offset < end or t.offset % gguf.alignment or
                gguf.data_start + t.offset + size > gguf.path.stat().st_size or t.name in names):
            raise ValueError(f"Invalid tensor span or duplicate tensor: {t.name}")
        names.add(t.name)
        end = t.offset + size


def inspect_source(path):
    from gguf_reader import GGUFFile
    from iq_pack import FLOAT, NATIVE_PLE_KEY, NOT_IN_PACK, form_of, is_expert
    from qwen4_split_gguf import merged_splits

    path = path.resolve(strict=True)
    split = re.fullmatch(r"(.+)-0000[12]-of-00002\.gguf", path.name, re.IGNORECASE)
    if not split:
        raise ValueError("Provide either shard of a two-shard Qwen4 GGUF")
    first, ple = (GGUFFile(path.with_name(f"{split[1]}-{i:05d}-of-00002.gguf")) for i in (1, 2))
    for shard in (first, ple):
        check_tensors(shard)
    meta = first.metadata
    if (meta.get("general.architecture") != "qwen4exp" or meta.get("qwen4exp.block_count") != 41 or
            meta.get("qwen4exp.nextn_predict_layers") != 1 or
            meta.get("qwen4exp.expert_count") != 256 or
            meta.get("qwen4exp.expert_used_count") != 8):
        raise ValueError("GGUF metadata does not describe the supported 40-layer Qwen4 MoE trunk plus MTP")
    count = len(first.tensors) + len(ple.tensors)
    if any(g.metadata.get("split.count") != 2 or g.metadata.get("split.no") != i or
           g.metadata.get("split.tensors.count") != count for i, g in enumerate((first, ple))):
        raise ValueError("GGUF headers disagree about the split")
    if len(ple.tensors) != 1:
        raise ValueError("Shard 2 must contain only the PLE table for this preparation route")
    table = ple.tensors[0]
    if table.name != PLE or table.shape != [128, 160003584] or table.type_name not in {"IQ4_NL", "Q5_1", "Q8_0"}:
        raise ValueError("Unsupported Qwen4 PLE table name, shape or quantization")

    trunk = {t.name: t for t in first.tensors if not t.name.startswith("blk.40.") and t.name != PLE}
    if PLE in {t.name for t in first.tensors} or "token_embd.weight" not in trunk or "output.weight" not in trunk:
        raise ValueError("Unexpected embedding, output or PLE tensor placement")
    experts = Counter()
    for layer in range(40):
        g, u, d = (trunk[f"blk.{layer}.ffn_{role}_exps.weight"] for role in ("gate", "up", "down"))
        if (g.shape != [2048, 512, 256] or u.shape != g.shape or d.shape != [512, 2048, 256] or
                g.type_name != u.type_name or not {g.type_name, d.type_name} <= EXPERT_TYPES):
            raise ValueError(f"Unsupported routed expert shape or type in layer {layer}")
        experts[f"{g.type_name}/{d.type_name}"] += 1

    splits = merged_splits(meta)
    expected = {}
    pack_bytes = 0
    trunk_bytes = first.data_start
    workspace_bytes = 0
    for name, t in trunk.items():
        parts = splits.get(name, [(name, 0, t.shape[1] if len(t.shape) > 1 else 1)])
        if name in splits and (len(t.shape) != 2 or parts[-1][2] != t.shape[1]):
            raise ValueError(f"Unsupported merged tensor shape: {name}")
        for mapped, a, b in parts:
            shape = [t.shape[0], b - a] if name in splits else t.shape
            expected[mapped] = [t.type_name, shape]
            elements = t.elements * (b - a) // t.shape[1] if name in splits else t.elements
            trunk_bytes += t.expected_bytes() * elements // t.elements + first.alignment
            if is_expert(mapped) or mapped in NOT_IN_PACK:
                continue
            native = t.type_name not in FLOAT and (form_of(mapped) is None or
                     (mapped == "blk.1.ple_key.weight" and t.type_name in NATIVE_PLE_KEY))
            if not native:
                pack_bytes += elements * 4 + 4096
                workspace_bytes = max(workspace_bytes, elements * 16)
    stamp = [shard_stamp(g) for g in (first, ple)]
    identity = hashlib.sha256(json.dumps([STRATA_PIN, stamp], sort_keys=True).encode()).hexdigest()[:20]
    return {"schema": 1, "model": meta.get("general.name"), "architecture": "qwen4exp",
            "file_type": meta.get("general.file_type"), "strata_pin": STRATA_PIN,
            "id": identity, "shards": stamp, "expert_types": dict(experts), "ple_type": table.type_name,
            "ple_bytes": table.expected_bytes(), "trunk_estimate_bytes": trunk_bytes,
            "dense_pack_bound_bytes": pack_bytes, "disk_required_bytes": trunk_bytes + pack_bytes + 2 * GIB,
            "conversion_headroom_bytes": max(4 * GIB, workspace_bytes + 2 * GIB),
            "inference_host_headroom_bytes": 12 * GIB, "minimum_free_vram_mib": 20 * 1024}, expected


def validate_prepared(folder, expected):
    from gguf_reader import GGUFFile

    trunk = GGUFFile(folder / "trunk40.gguf")
    check_tensors(trunk)
    if (trunk.metadata.get("qwen4exp.block_count") != 40 or
            not set(trunk.metadata).isdisjoint({"split.count", "qwen4exp.nextn_predict_layers"}) or
            {t.name: [t.type_name, t.shape] for t in trunk.tensors} != expected):
        raise ValueError("Prepared trunk has unexpected tensor types, shapes or layout")
    pack = folder / "pack"
    for name in ("index.txt", "dense.bin", "conversions.json", "native_experts.txt"):
        if (pack / name).stat().st_size == 0:
            raise ValueError(f"Empty Strata pack file: {name}")
    expert_rows = [line for line in (pack / "native_experts.txt").read_text().splitlines()
                   if line and not line.startswith("#")]
    if [int(line.split()[0]) for line in expert_rows] != list(range(40)):
        raise ValueError("Unexpected expert layer directory")
    with (folder / "profile.bin").open("rb") as f:
        if f.read(16) != b"STRP" + struct.pack("<3I", 1, 40, 256):
            raise ValueError("Invalid expert profile")


def prepare(terminal, manifest, expected, target):
    from strata_control.qwen4_family import write_uniform_profile

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError(f"Preparation target already exists: {target}. Use a new cache directory for a rebuild.")
    if shutil.disk_usage(target.parent).free < manifest["disk_required_bytes"]:
        raise ValueError("Insufficient disk space for the Qwen4 trunk, pack and reserve")
    staging = Path(tempfile.mkdtemp(prefix=f"{target.name}.partial-", dir=target.parent))
    tools = terminal / "tools"
    trunk, pack = staging / "trunk40.gguf", staging / "pack"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for cmd in ([tools / "qwen4_split_gguf.py", "--gguf", manifest["shards"][0]["path"], "--out", trunk],
                [tools / "iq_pack.py", "--gguf", trunk, "--out", pack, "--compat-bf16"]):
        subprocess.run([sys.executable, *map(str, cmd)], check=True, env=env)
    write_uniform_profile(staging / "profile.bin")
    validate_prepared(staging, expected)
    (staging / "prepared.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    staging.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "prepare", "validate"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--memory-headroom-bytes", type=int)
    args = parser.parse_args()
    terminal = upstream()
    manifest, expected = inspect_source(args.model)
    target = args.cache.resolve() / manifest["id"]
    if args.action == "prepare" and not target.exists():
        if args.memory_headroom_bytes is None or args.memory_headroom_bytes < manifest["conversion_headroom_bytes"]:
            raise ValueError("Insufficient available host RAM or system commit headroom for conversion")
        prepare(terminal, manifest, expected, target)
    if args.action == "validate" or target.exists():
        saved = json.loads((target / "prepared.json").read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError("Prepared manifest does not match the current GGUF sources")
        validate_prepared(target, expected)
    info = {**manifest, "artifact_dir": str(target), "prepared": target.exists()}
    print(json.dumps(info))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Qwen4 preparation: {exc}")
