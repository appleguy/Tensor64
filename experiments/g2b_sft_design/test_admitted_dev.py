import hashlib
import json
from types import SimpleNamespace

import pytest

from experiments.g2b_sft_design.admitted_dev import AdmittedDev


class ByteTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[b + 9 for b in text.encode()])


def test_streamed_dev_checks_receipt_manifest_and_bytes(tmp_path):
    digest = lambda b: hashlib.sha256(b).hexdigest()
    raw = b"abcdefghijklmnopqrstuvwxyz"
    binary = tmp_path / "DEV.utf8.bin"
    binary.write_bytes(raw)
    row = {"schema": "t64-p1-original-utf8-v2", "role": "dev", "split": "DEV",
           "exclusion": None, "rights": {"private_research_only_release_unreviewed": False},
           "original_utf8": {"path": str(binary), "offset": 0, "length": len(raw)},
           "byte_len": len(raw), "doc_id": "dev-1", "sha256": digest(raw)}
    manifest = tmp_path / "DEV.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    dev_sha = digest(manifest.read_bytes())
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"status": "UNCLEAN", "admission_verdict":
        "PASS_BOUNDED_ORIGINAL_BYTE_AND_SPLIT_CHECKS", "output_files": {"DEV.jsonl": {"sha256": dev_sha}}}))
    receipt_sha = digest(receipt.read_bytes())
    dev = AdmittedDev(tmp_path, receipt_sha, dev_sha, ByteTokenizer(), 8, 2)
    batches = list(dev.val_batches("general", 3, 2, "cpu"))
    assert [batch[0].shape[0] for batch in batches] == [2, 1]
    assert batches[1][2].tolist() == [[ord("n") + 9, ord("o") + 9]]
    with pytest.raises(ValueError, match="invalid admitted DEV"):
        list(dev.val_batches("EVAL", 1, 1, "cpu"))
    binary.write_bytes(b"x" * len(raw))
    with pytest.raises(ValueError, match="original bytes mismatch"):
        list(dev.val_batches("general", 1, 1, "cpu"))
    binary.write_bytes(raw)
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ValueError, match="manifest hash mismatch"):
        list(dev.val_batches("general", 1, 1, "cpu"))
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt hash mismatch"):
        list(dev.val_batches("general", 1, 1, "cpu"))
