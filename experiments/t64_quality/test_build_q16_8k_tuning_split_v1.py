from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

import experiments.t64_quality.build_q16_8k_tuning_split_v1 as tuning8k_builder
import experiments.t64_quality.build_q16_8k_twin_export_v1 as twin_builder
import experiments.t64_quality.build_q16_root_select_export_v1 as q16_builder
import experiments.t64_quality.build_q16_tuning_split_v1 as q16_tuning_builder
import experiments.t64_quality.stage_q16_train_dir_v1 as stager
from experiments.t64_quality.test_build_q16_root_select_export_v1 import _build, _fixture


def _q16_export(paths, output: Path, monkeypatch):
    monkeypatch.setattr(q16_builder, "_rank", lambda ordinal, _sha: ordinal.to_bytes(8, "little"))
    monkeypatch.setattr(q16_builder, "PREFIX_BYTES", (1, 5, 10, 20))
    return _build(paths, output, target=1)


def _outputs(paths, tmp_path: Path, monkeypatch):
    q16_export = tmp_path / "q16_export"
    _q16_export(paths, q16_export, monkeypatch)
    q16_tuning = tmp_path / "q16_tuning"
    q16_tuning_builder.build_tuning_split(
        paths["root"], paths["view"], paths["candidate"], paths["t8"], paths["t16"],
        q16_export, q16_tuning, target_bytes=4, q16_sha256=paths["q16_sha"])
    twin = tmp_path / "twin"
    twin_builder.build_twin_export(q16_export, paths["root"], paths["view"], paths["t8"], twin)
    return q16_export, q16_tuning, twin


def _build_8k(paths, q16_tuning, twin, output):
    return tuning8k_builder.build_tuning_split(
        q16_tuning, twin, paths["root"], paths["view"], paths["t8"], output)


def test_8k_tuning_preserves_q16_document_order_bytes_and_is_create_only(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    _q16_export_dir, q16_tuning, twin = _outputs(paths, tmp_path, monkeypatch)
    output = tmp_path / "tuning8k"
    receipt = _build_8k(paths, q16_tuning, twin, output)

    assert (output / "tuning_doc_hashes.txt").read_bytes() == (q16_tuning / "tuning_doc_hashes.txt").read_bytes()
    q16_bytes = np.load(q16_tuning / "doc_utf8_bytes.npy", allow_pickle=False)
    output_bytes = np.load(output / "doc_utf8_bytes.npy", allow_pickle=False)
    assert np.array_equal(output_bytes, q16_bytes)
    assert receipt["selected_documents"] == len(q16_bytes)
    assert receipt["selected_utf8_bytes"] == int(q16_bytes.sum())
    assert receipt["q16_tuning_receipt_sha256"] == hashlib.sha256(
        (q16_tuning / "tuning_receipt.json").read_bytes()).hexdigest()

    ids = np.fromfile(output / "val.bin", dtype="<u2")
    doc_tokens = np.load(output / "doc_tokens.npy", allow_pickle=False)
    cursor = 0
    for count in doc_tokens:
        document = ids[cursor:cursor + int(count) + 1]
        assert len(document) == int(count) + 1
        assert int(document[-1]) == 0
        assert int(document[:-1].max()) < 8192
        cursor += len(document)
    assert cursor == len(ids) == receipt["selected_tokens_including_eos"]
    with pytest.raises(FileExistsError):
        _build_8k(paths, q16_tuning, twin, output)


def test_8k_tuning_rejects_tampered_q16_hash_list(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    _q16_export_dir, q16_tuning, twin = _outputs(paths, tmp_path, monkeypatch)
    with (q16_tuning / "tuning_doc_hashes.txt").open("a", encoding="ascii") as stream:
        stream.write("0" * 64 + "\n")
    with pytest.raises(ValueError, match="Q16 tuning payload"):
        _build_8k(paths, q16_tuning, twin, tmp_path / "must_not_exist")
    assert not (tmp_path / "must_not_exist").exists()


def test_stager_accepts_8k_twin_with_built_q16_tuning_twin(tmp_path, monkeypatch):
    paths = _fixture(tmp_path, monkeypatch)
    _q16_export_dir, q16_tuning, twin = _outputs(paths, tmp_path, monkeypatch)
    tuning8k = tmp_path / "tuning8k"
    _build_8k(paths, q16_tuning, twin, tuning8k)

    staged = tmp_path / "staged"
    receipt = stager.stage(twin, tuning8k, staged)
    assert receipt["tokenizer"]["vocab_size"] == 8192
    assert (staged / "val.bin").is_symlink()
    assert np.array_equal(np.fromfile(staged / "val.bin", dtype="<u2"),
                          np.fromfile(tuning8k / "val.bin", dtype="<u2"))
