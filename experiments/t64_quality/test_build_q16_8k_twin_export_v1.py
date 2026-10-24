from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

import experiments.t64_quality.build_q16_root_select_export_v1 as q16_builder
import experiments.t64_quality.build_q16_8k_twin_export_v1 as twin_builder
import experiments.t64_quality.stage_q16_train_dir_v1 as stager
from experiments.t64_quality.test_build_q16_root_select_export_v1 import _build, _fixture


def _q16(paths, output: Path, monkeypatch):
    monkeypatch.setattr(q16_builder, "_rank", lambda ordinal, _sha: ordinal.to_bytes(8, "little"))
    monkeypatch.setattr(q16_builder, "PREFIX_BYTES", (1, 5, 10, 20))
    return _build(paths, output, target=1)


def _twin(paths, q16_export: Path, output: Path):
    return twin_builder.build_twin_export(q16_export, paths["root"], paths["view"], paths["t8"], output)


def test_twin_preserves_selected_documents_order_bytes_and_8k_tokens(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    q16 = tmp_path / "q16"
    _q16(paths, q16, monkeypatch)
    twin = tmp_path / "twin"
    receipt = _twin(paths, q16, twin)

    assert (twin / "selected_doc_hashes.txt").read_bytes() == (q16 / "selected_doc_hashes.txt").read_bytes()
    q16_bytes = np.load(q16 / "doc_utf8_bytes.npy", allow_pickle=False)
    twin_bytes = np.load(twin / "doc_utf8_bytes.npy", allow_pickle=False)
    assert np.array_equal(twin_bytes, q16_bytes)
    twin_starts = np.load(twin / "train.doc_spans.start.npy", allow_pickle=False)
    twin_lengths = np.load(twin / "train.doc_spans.length.npy", allow_pickle=False)
    token_counts = np.load(twin / "doc_8k_tokens.npy", allow_pickle=False)
    shard = np.fromfile(twin / "train_0000.bin", dtype="<u2")
    q16_starts = np.load(q16 / "train.doc_spans.start.npy", allow_pickle=False)
    q16_lengths = np.load(q16 / "train.doc_spans.length.npy", allow_pickle=False)
    q16_ids = np.fromfile(q16 / "train_0000.bin", dtype="<u2")
    tok8, tok16 = Tokenizer.from_file(str(paths["t8"])), Tokenizer.from_file(str(paths["t16"]))
    for i, (start, length) in enumerate(zip(twin_starts, twin_lengths)):
        doc = shard[int(start):int(start + length)]
        assert int(doc[-1]) == 0
        assert len(doc) - 1 == int(token_counts[i])
        assert doc.size >= 2
        q16_doc = q16_ids[int(q16_starts[i]):int(q16_starts[i] + q16_lengths[i])]
        assert tok8.decode(doc[:-1].tolist(), skip_special_tokens=False).encode("utf-8") == \
            tok16.decode(q16_doc[:-1].tolist(), skip_special_tokens=False).encode("utf-8")
    assert receipt["selected_documents"] == len(q16_bytes)
    assert receipt["document_count"] == len(q16_bytes)
    assert receipt["document_array_sha256"]["doc_utf8_bytes.npy"]
    assert receipt["vocab_size"] == 8192
    assert receipt["selected_utf8_bytes"] == int(q16_bytes.sum())
    assert receipt["export_manifest_sha256"] == hashlib.sha256((twin / "export_manifest.json").read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        _twin(paths, q16, twin)


def test_twin_refuses_tampered_q16_manifest_and_wrong_vocab(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    q16 = tmp_path / "q16"
    _q16(paths, q16, monkeypatch)
    manifest_path = q16 / "export_manifest.json"
    original = manifest_path.read_bytes()
    manifest = json.loads(original)
    manifest["tokenizer"]["vocab_size"] = 8192
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest SHA"):
        _twin(paths, q16, tmp_path / "bad_manifest")
    manifest_path.write_bytes(original)

    class WrongVocab:
        def get_vocab_size(self):
            return 8191

        def token_to_id(self, _name):
            return 0

    monkeypatch.setattr(twin_builder.Tokenizer, "from_file", lambda _path: WrongVocab())
    with pytest.raises(ValueError, match="vocabulary size 8192"):
        _twin(paths, q16, tmp_path / "bad_vocab")


def test_stager_accepts_verified_frozen_8k_twin(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    q16 = tmp_path / "q16"
    _q16(paths, q16, monkeypatch)
    twin = tmp_path / "twin"
    _twin(paths, q16, twin)

    tuning = tmp_path / "tuning8k"
    tuning.mkdir()
    val_path = tuning / "val.bin"
    np.asarray([1, 2, 0, 3, 4, 0], dtype="<u2").tofile(val_path)
    tuning_receipt = {
        "schema": "t64-frozen-8k-tuning-split-v1",
        "train_export_manifest_sha256": hashlib.sha256((twin / "export_manifest.json").read_bytes()).hexdigest(),
        "input_sha256": {"frozen8k_tokenizer": hashlib.sha256(paths["t8"].read_bytes()).hexdigest()},
        "output_file_sha256": {"val.bin": {"bytes": val_path.stat().st_size,
                                              "sha256": hashlib.sha256(val_path.read_bytes()).hexdigest()}},
    }
    (tuning / "tuning_receipt.json").write_text(json.dumps(tuning_receipt))
    staged = tmp_path / "staged"
    result = stager.stage(twin, tuning, staged)
    assert result["tokenizer"]["vocab_size"] == 8192
    assert (staged / "val.bin").is_symlink()
