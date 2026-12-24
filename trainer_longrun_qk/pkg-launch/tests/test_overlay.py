"""CPU tests for H3/H5/H6 production overlay builder and batch comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from training import compare_batches, overlay_builder
from training.identity import run_id_of, sha256_file
from training.lineage import load_overlay, load_splice, splice_digest, validate_overlay


def _write_facts(root: Path, stream: np.ndarray):
    root.mkdir()
    rows = (len(stream) - 1) // 480
    assert rows >= 1 and rows * 480 + 1 == len(stream)
    train = np.zeros((rows, 5, 512), dtype=np.int16)
    train[:, 0, :480] = stream[:-1].reshape(rows, 480)
    train[rows - 1, 1, 479] = stream[-1]
    np.save(root / "train.npy", train)
    (root / "manifest.json").write_text(json.dumps({
        "format": "facts-synthetic-v1", "row_tokens": 481, "rows": rows}) + "\n")
    return train


def _facts_stream():
    # 961 tokens ending in EOS: 24 complete positive documents separated by EOS 0.
    doc40 = np.array([*range(1, 40), 0], dtype=np.uint16)
    last = np.array([*range(1, 41), 0], dtype=np.uint16)
    stream = np.concatenate([doc40] * 23 + [last])
    assert len(stream) == 961 and stream[-1] == 0
    return stream


def _write_base(root: Path, rows=24):
    root.mkdir()
    rng = np.random.default_rng(11)
    train = rng.integers(-30000, 30000, size=(rows, 5, 512), dtype=np.int16)
    np.save(root / "train.npy", train)
    manifest = {"context": 512, "rows_per_step": 4, "steps": rows // 4,
                "rows": rows, "train": {"rows": rows,
                                         "sha256": sha256_file(root / "train.npy")}}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return train, manifest


def test_overlay_builder_absolute_positions_hashes_and_epoch_cap(tmp_path):
    base_dir = tmp_path / "base"
    facts_dir = tmp_path / "facts"
    out_dir = tmp_path / "overlay"
    train, base_manifest = _write_base(base_dir)
    _write_facts(facts_dir, _facts_stream())

    result = overlay_builder.build_overlay(
        facts_dir, base_dir, out_dir, start_row=8, end_row=24, facts_rows=4,
        facts_source_rows=2, packer="simple", mask_seed=20261226)
    splice = result["splice"]
    manifest = result["manifest"]
    planes = np.load(out_dir / "planes.npy")
    positions = np.load(out_dir / "positions.npy")
    assert planes.shape == (4, 5, 512) and planes.dtype == np.int16
    assert positions.shape == (4,) and positions.dtype == np.int64
    assert np.all(positions >= 8) and np.all(positions < 24)
    assert np.all(positions[1:] > positions[:-1])
    assert manifest["rows"] == 4 and manifest["unique_facts"]["documents"] == 24
    assert manifest["unique_facts"]["tokens"] == 961
    assert manifest["repeat_factor"] == pytest.approx(4 * 480 / 961)
    assert manifest["epoch_count"] == manifest["repeat_factor"]
    assert manifest["positions"]["absolute"] is True
    assert manifest["hashes"]["planes_sha256"] == sha256_file(out_dir / "planes.npy")
    assert manifest["hashes"]["positions_sha256"] == sha256_file(out_dir / "positions.npy")
    assert splice["base"] == str(base_dir.resolve())
    assert splice["base_manifest_sha"] == sha256_file(base_dir / "manifest.json")
    assert splice["overlay"] == str(out_dir.resolve())
    assert splice["overlay_sha256"] == sha256_file(out_dir / "planes.npy")
    assert splice["positions_sha256"] == sha256_file(out_dir / "positions.npy")
    assert json.loads((out_dir / "splice.json").read_text()) == splice

    loaded_rows, loaded_pos = load_overlay(splice)
    assert np.array_equal(loaded_rows, planes) and np.array_equal(loaded_pos, positions)
    validate_overlay(loaded_rows, loaded_pos, 8, 24)
    wrapped = load_splice(train, splice)
    expected = train.copy()
    expected[positions] = planes
    assert np.array_equal(wrapped[0:24], expected)

    # H6: no silent default; epochs > 4 refused unless explicitly overridden.
    with pytest.raises(ValueError, match="exactly one"):
        overlay_builder.read_facts_documents(facts_dir)
    with pytest.raises(ValueError, match="exactly one"):
        overlay_builder.read_facts_documents(facts_dir, source_rows=2, source_docs=2)
    with pytest.raises(ValueError, match="repeat factor"):
        overlay_builder.build_overlay(
            facts_dir, base_dir, tmp_path / "over4", start_row=8, end_row=24,
            facts_rows=10, facts_source_rows=2, packer="simple")
    over = overlay_builder.build_overlay(
        facts_dir, base_dir, tmp_path / "over_allowed", start_row=8, end_row=24,
        facts_rows=10, facts_source_rows=2, packer="simple",
        allow_epochs_over_4=True)
    assert over["manifest"]["epochs_over_4_allowed"] is True
    assert over["epochs"] > 4
    with pytest.raises(FileExistsError):
        overlay_builder.build_overlay(
            facts_dir, base_dir, out_dir, start_row=8, end_row=24, facts_rows=4,
            facts_source_rows=2, packer="simple")

    # Explicit document selection is accepted and recorded.
    docs, info = overlay_builder.read_facts_documents(facts_dir, source_docs=3)
    assert len(docs) == 3 and info["documents_requested"] == 3
    doc_result = overlay_builder.build_overlay(
        facts_dir, base_dir, tmp_path / "docsel", start_row=8, end_row=24,
        facts_rows=1, facts_documents=3, packer="simple")
    assert doc_result["manifest"]["unique_facts"]["documents"] == 3
    assert doc_result["epochs"] == 4.0


def test_overlay_pins_splice_into_resolved(tmp_path):
    base_dir = tmp_path / "base"
    facts_dir = tmp_path / "facts"
    _write_base(base_dir)
    _write_facts(facts_dir, _facts_stream())
    result = overlay_builder.build_overlay(
        facts_dir, base_dir, tmp_path / "ov", start_row=8, end_row=24,
        facts_rows=2, facts_source_rows=2, packer="simple")
    manifest_sha = sha256_file(base_dir / "manifest.json")
    resolved = {"arm": "ctrl", "data": {"context": 512, "packing": "megatron-core-gpt-v1"},
                "data_sha": manifest_sha, "run_id": "old"}
    pinned = overlay_builder.set_resolved_splice(resolved, result["splice"])
    assert pinned["data"]["splice"] == result["splice"]
    assert pinned["run_id"] == run_id_of(pinned)
    assert pinned["run_id"] != "old"
    assert "splice" not in resolved["data"]
    with pytest.raises(ValueError):
        overlay_builder.set_resolved_splice(dict(resolved, data_sha="0" * 64),
                                            result["splice"])


def test_compare_batches_uses_spliced_rows_production_semantics(tmp_path):
    base_dir = tmp_path / "base"
    facts_dir = tmp_path / "facts"
    out_dir = tmp_path / "ov"
    base_train, _ = _write_base(base_dir, rows=24)
    _write_facts(facts_dir, _facts_stream())
    result = overlay_builder.build_overlay(
        facts_dir, base_dir, out_dir, start_row=8, end_row=24, facts_rows=4,
        facts_source_rows=2, packer="simple", mask_seed=7)
    splice = result["splice"]
    rows, positions = load_overlay(splice)
    data = load_splice(base_train, splice)
    reports = compare_batches.expected_batch(
        data, rows_per_update=4, start_update=1, updates=6,
        overlay_rows=rows, overlay_positions=positions)
    assert len(reports) == 6
    for report in reports:
        assert report["matches_base_plus_overlay"] is True
        assert report["non_mask_rows_match_base"] is True
        cursor = report["cursor"]
        batch = np.asarray(data[cursor:cursor + 4])
        assert report["batch_sha256"] == hashlib.sha256(batch.tobytes()).hexdigest()
        # Non-mask rows are the original base rows at base[row], not a
        # compressed/shifted facts stream.
        for local in range(4):
            absolute = cursor + local
            if absolute in set(positions.tolist()):
                assert np.array_equal(batch[local], rows[int(np.where(positions == absolute)[0][0])])
            else:
                assert np.array_equal(batch[local], base_train[absolute])
    # Script main compares against an actual steps.jsonl.
    steps = tmp_path / "steps.jsonl"
    steps.write_text("".join(json.dumps({"step": r["update"], "batch_sha256": r["batch_sha256"]}) + "\n"
                             for r in reports))
    rc = compare_batches.main([
        "--base", str(base_dir), "--splice", str(out_dir / "splice.json"),
        "--start-update", "1", "--updates", "6", "--rows-per-update", "4",
        "--steps", str(steps)])
    assert rc == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"step": 1, "batch_sha256": "0" * 64}) + "\n")
    assert compare_batches.main([
        "--base", str(base_dir), "--splice", str(out_dir / "splice.json"),
        "--start-update", "1", "--updates", "1", "--rows-per-update", "4",
        "--steps", str(bad)]) == 1


def test_overlay_builder_cli(tmp_path):
    base_dir = tmp_path / "base"
    facts_dir = tmp_path / "facts"
    _write_base(base_dir)
    _write_facts(facts_dir, _facts_stream())
    rc = overlay_builder.main([
        "--facts", str(facts_dir), "--base", str(base_dir),
        "--output", str(tmp_path / "cli"), "--start-row", "8", "--end-row", "24",
        "--facts-rows", "2", "--facts-source-rows", "2", "--mask-seed", "3",
        "--packer", "simple"])
    assert rc == 0
    assert (tmp_path / "cli" / "planes.npy").is_file()
    assert json.loads((tmp_path / "cli" / "manifest.json").read_text())["rows"] == 2
