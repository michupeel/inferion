"""test_mtp_integration.py - CPU-only validation tests for MTP integration."""
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STRATA_TOOLS = REPO_ROOT / "Strata" / "terminal" / "tools"
sys.path.insert(0, str(STRATA_TOOLS))

from _paths import gguf_lib
gguf = gguf_lib()


class TestMTPTensorDiscovery:
    """Test MTP tensor discovery."""

    def test_original_gguf_has_mtp_layer(self):
        """Verify original GGUF has MTP layer."""
        model_path = Path(os.environ.get("INFERION_MODEL_DIR", ""))
        if not str(model_path) or not model_path.exists():
            pytest.skip("Model directory not available (set INFERION_MODEL_DIR)")

        shard1 = model_path / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
        if not shard1.exists():
            pytest.skip("Shard not available")

        r = gguf.GGUFReader(str(shard1))
        try:
            meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
            assert meta.get("general.architecture") == "qwen4exp"
            
            block_count = int(meta.get("qwen4exp.block_count", 0))
            assert block_count == 41
            
            n_mtp = int(meta.get("qwen4exp.nextn_predict_layers", 0) or 0)
            assert n_mtp >= 1
            
            mtp_tensors = [t for t in r.tensors if t.name.startswith("blk.40.")]
            assert len(mtp_tensors) > 0
        finally:
            mm = getattr(getattr(r, "data", None), "_mmap", None)
            if mm: mm.close()

    def test_trunk40_excludes_mtp(self):
        """Verify trunk40 has no MTP layer."""
        trunk_path = REPO_ROOT / "build-recovery" / "model-cache" / "b6655e2d1da0d11e250f" / "trunk40.gguf"
        if not trunk_path.exists():
            pytest.skip("trunk40 not available")

        r = gguf.GGUFReader(str(trunk_path))
        try:
            meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
            block_count = int(meta.get("qwen4exp.block_count", 0))
            assert block_count == 40
            
            mtp_tensors = [t for t in r.tensors if t.name.startswith("blk.40.")]
            assert len(mtp_tensors) == 0
        finally:
            mm = getattr(getattr(r, "data", None), "_mmap", None)
            if mm: mm.close()


class TestMTPArtifactValidation:
    """Test MTP artifact structure."""

    def test_artifact_files_exist(self):
        """Verify required files exist."""
        mtp_dir = REPO_ROOT / "build-recovery" / "model-cache" / "mtp-qwen4-35b-a3b-iq4_nl"
        if not mtp_dir.exists():
            pytest.skip("MTP artifact not prepared")

        for f in ["dense.bin", "dense.txt", "experts.bin", "experts.txt"]:
            path = mtp_dir / f
            assert path.exists(), f"Missing: {f}"
            assert path.stat().st_size > 0


class TestMTPStateReporting:
    """Test MTP state detection."""

    def test_mtp_active_detection(self):
        """Verify MTP active can be detected."""
        output = ["strata mtp: draft layer loaded", "prefill 84 tokens"]
        mtp_active = any("strata mtp:" in line for line in output)
        assert mtp_active

    def test_mtp_inactive_detection(self):
        """Verify MTP inactive detection."""
        output = ["prefill 84 tokens", "decode 1024 tokens"]
        mtp_active = any("strata mtp:" in line for line in output)
        assert not mtp_active


if __name__ == "__main__":
    pytest.main([__file__, "-v"])