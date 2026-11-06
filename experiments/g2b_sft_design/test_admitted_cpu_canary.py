import hashlib
import json

import pytest

from experiments.g2b_sft_design.admitted_cpu_canary import read_role


def test_role_reader_requires_pinned_manifest_and_original_bytes(tmp_path):
    with pytest.raises(ValueError, match="only bounded TRAIN and DEV"):
        read_role(tmp_path, "EVAL", {}, 1)
    with pytest.raises(ValueError, match="only bounded TRAIN and DEV"):
        read_role(tmp_path, "TRAIN", {}, 0)
    raw = b"original document"
    binary = tmp_path / "TRAIN.utf8.bin"
    binary.write_bytes(raw)
    row = {"schema": "t64-p1-original-utf8-v2", "role": "train", "split": "TRAIN",
           "exclusion": None, "rights": {"private_research_only_release_unreviewed": False},
           "original_utf8": {"path": str(binary), "offset": 0, "length": len(raw)},
           "byte_len": len(raw), "doc_id": "sample", "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = tmp_path / "TRAIN.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    receipt = {"output_files": {manifest.name: {"sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}}}
    assert read_role(tmp_path, "TRAIN", receipt, 1)[0][2] == "original document"
    binary.write_bytes(b"altered document!")
    with pytest.raises(ValueError, match="original bytes mismatch"):
        read_role(tmp_path, "TRAIN", receipt, 1)
    manifest.write_text(json.dumps({**row, "role": "dev"}) + "\n")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        read_role(tmp_path, "TRAIN", receipt, 1)
    receipt["output_files"][manifest.name]["sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="invalid TRAIN row"):
        read_role(tmp_path, "TRAIN", receipt, 1)
