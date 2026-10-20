"""Synthetic coverage for the token-only public-source slice exporter."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.t64_quality.document_corpus_view_v1 import METADATA_DTYPE
import experiments.t64_quality.export_view_slice_v1 as exporter
from experiments.t64_quality.export_view_slice_v1 import export_view_slice


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_root(base: Path) -> tuple[Path, Path, Path, Path]:
    root = base / "g1_root_test"
    root.mkdir()
    tokenizer_dir = base / "tokenizer"
    tokenizer_dir.mkdir()
    tokenizer = tokenizer_dir / "tokenizer.json"
    tokenizer.write_text('{"fixture":"tokenizer"}\n', encoding="utf-8")
    tokenizer_sha = _sha(tokenizer)

    flags = [0, 0, 4, 2, 0, 0, 0, 0, 1, 1, 5, 3, 1, 1, 1, 1]
    metadata = np.zeros(len(flags), dtype=METADATA_DTYPE)
    data = []
    for ordinal, holdout in enumerate(flags):
        source_id = ordinal % 2
        metadata[ordinal]["source_id"] = source_id
        metadata[ordinal]["shard_id"] = source_id
        metadata[ordinal]["policy_screen_version"] = 1
        metadata[ordinal]["token_count"] = 10
        metadata[ordinal]["holdout_flag"] = holdout
        data.append(np.asarray([ordinal + 20] * 9 + [0], dtype="<u2"))
    np.concatenate(data).tofile(root / "general.bin")
    np.save(root / "general.doc_spans.start.npy", np.arange(0, 160, 10, dtype="<i8"), allow_pickle=False)
    np.save(root / "general.doc_spans.length.npy", np.full(16, 10, dtype="<i8"), allow_pickle=False)
    np.save(root / "general.doc_spans.cumulative_starts.npy", np.arange(1, 17, dtype="<i8") * 9,
            allow_pickle=False)
    np.save(root / "general.doc_spans.metadata.npy", metadata, allow_pickle=False)

    hit_shas = sorted(hashlib.sha256(f"doc-{ordinal}".encode()).hexdigest() for ordinal in (3, 11))
    hits = {"doc_ordinals": [3, 11], "doc_sha256": hit_shas}
    (root / "locked_eval_hits.json").write_text(json.dumps(hits), encoding="utf-8")
    (root / "groups.tsv").write_text("source_group_id\tgroup_string\n", encoding="utf-8")
    files = {
        path.name: {"bytes": path.stat().st_size, "sha256": _sha(path)}
        for path in sorted(root.iterdir()) if path.is_file()
    }
    manifest = {
        "schema": "t64-document-superset-root-v1",
        "pretrain_only": True,
        "docs": 16,
        "tokens": 160,
        "document_index": {"schema": "t64-document-binary-index-v1"},
        "tokenizer": {"vocab_size": 8192, "dtype": "uint16", "sha256": tokenizer_sha},
        "files": files,
        "registries": {
            "sources": [
                {"source_id": 0, "name": "source_a", "license": "cc-by-4.0", "revision": "rev-a"},
                {"source_id": 1, "name": "wikipedia_en0", "license": "cc-by-sa-3.0+gfdl", "revision": "rev-b"},
            ],
            "shards": [
                {"shard_id": 0, "source_id": 0, "filename": "a.parquet", "lfs_sha256": "a" * 64},
                {"shard_id": 1, "source_id": 1, "filename": "b.parquet", "lfs_sha256": "b" * 64},
            ],
            "policy_screens": [
                {"policy_screen_version": 1, "rule_module_sha256": "c" * 64,
                 "marker_list_sha256": "d" * 64},
            ],
            "source_groups": {"path": "groups.tsv", "sha256": _sha(root / "groups.tsv")},
        },
        "locked_eval": {
            "schema": "t64-locked-eval-scan-v1",
            "hits_file": "locked_eval_hits.json",
            "split_hit_counts": {"train": 1, "val": 1},
            "total_hit_count": 2,
            "exclusion_set_sha256": hashlib.sha256("\n".join(hit_shas).encode()).hexdigest(),
        },
    }
    (root / "build_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    root_sha = _sha(root / "build_manifest.json")

    view_dir = base / "view" / "train"
    view_dir.mkdir(parents=True)
    index = view_dir / "train_general.view_doc_ordinals.npy"
    cumulative = view_dir / "train_general.view_cumulative_starts.npy"
    np.save(index, np.arange(8, dtype="<i8"), allow_pickle=False)
    np.save(cumulative, np.arange(1, 9, dtype="<i8") * 9, allow_pickle=False)
    receipt = {
        "schema": "t64-document-view-receipt-v1",
        "algorithm": "splitmix64-pps-token-budget-v1",
        "split": "train",
        "family": "general",
        "root_manifest_sha256": root_sha,
        "index_path": index.name,
        "index_sha256": _sha(index),
        "cumulative_starts_path": cumulative.name,
        "cumulative_starts_sha256": _sha(cumulative),
        "index_count": 8,
        "document_count": 8,
        "index_dtype": "little-endian int64 global document ordinal",
        "spec_sha256": "e" * 64,
        "spec_sha256_kind": "canonical-json-v1",
        "selected_token_count": 80,
        "selected_tokens_by_source": {"0": 40, "1": 40},
        "target_tokens_by_source": {"0": 40, "1": 40},
        "locked_eval_hit_count": 1,
        "selection_order": "ascending global document ordinal",
        "persona_marker": "include",
    }
    receipt_path = view_dir / "train_general.view_receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    return root, receipt_path, tokenizer, base


def test_exports_only_unflagged_docs_and_hashes_payload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(exporter, "TRAIN_SHARD_TOKENS", 20)
    root, receipt, tokenizer, base = _write_root(tmp_path)
    output = base / "export"
    manifest = export_view_slice(root, receipt, tokenizer, output, 40, 40, seed=123)

    assert manifest["outputs"]["train"]["tokens"] == 40
    assert manifest["outputs"]["val"]["tokens"] == 40
    assert manifest["outputs"]["train"]["documents"] == 4
    assert manifest["outputs"]["val"]["documents"] == 4
    assert manifest["view_preexcluded_locked_eval_documents"] == 1
    assert manifest["privacy"] == {
        "token_ids_only": True,
        "raw_document_text_included": False,
        "urls_included": False,
        "per_document_metadata_included": False,
    }
    assert manifest["training_sharding"]["tokens_per_shard"] == 20
    assert manifest["training_sharding"]["boundary_unit"] == "global token index"
    assert manifest["prefix_650M"] == {
        "shards": 26,
        "tokens": 650_000_000,
        "sha256": None,
        "available": False,
        "reason": "export contains 2 train shards, fewer than 26",
    }
    assert manifest["train_shards"] == [
        {"filename": "train_0000.bin", "token_count": 20,
         "sha256": _sha(output / "train_0000.bin"), "cumulative_tokens": 20},
        {"filename": "train_0001.bin", "token_count": 20,
         "sha256": _sha(output / "train_0001.bin"), "cumulative_tokens": 40},
    ]
    assert set(path.name for path in output.iterdir()) == {
        "train_0000.bin", "train_0001.bin", "val.bin",
        "train.doc_spans.start.npy", "train.doc_spans.length.npy",
        "val.doc_spans.start.npy", "val.doc_spans.length.npy",
        "LICENSES_AND_PROVENANCE.md", "export_manifest.json",
    }

    train_start = np.load(output / "train.doc_spans.start.npy", allow_pickle=False)
    train_length = np.load(output / "train.doc_spans.length.npy", allow_pickle=False)
    val_start = np.load(output / "val.doc_spans.start.npy", allow_pickle=False)
    val_length = np.load(output / "val.doc_spans.length.npy", allow_pickle=False)
    assert np.array_equal(train_start, np.asarray([0, 10, 20, 30], dtype="<i8"))
    assert np.array_equal(train_length, np.full(4, 10, dtype="<i8"))
    assert np.array_equal(val_start, np.asarray([0, 10, 20, 30], dtype="<i8"))
    assert np.array_equal(val_length, np.full(4, 10, dtype="<i8"))

    root_data = np.fromfile(root / "general.bin", dtype="<u2")
    exported_splits = {
        "train": np.concatenate([
            np.fromfile(output / "train_0000.bin", dtype="<u2"),
            np.fromfile(output / "train_0001.bin", dtype="<u2"),
        ]),
        "val": np.fromfile(output / "val.bin", dtype="<u2"),
    }
    for split, starts, lengths in (("train", train_start, train_length), ("val", val_start, val_length)):
        exported = exported_splits[split]
        for start, length in zip(starts, lengths):
            doc = exported[int(start):int(start + length)]
            assert doc[-1] == 0
            assert len(np.unique(doc[:-1])) == 1
            ordinal = int(doc[0]) - 20
            root_doc = root_data[ordinal * 10:(ordinal + 1) * 10]
            assert doc.tobytes() == root_doc.tobytes()
            flags = int(np.load(root / "general.doc_spans.metadata.npy", mmap_mode="r",
                                allow_pickle=False)[ordinal]["holdout_flag"])
            assert flags & 0b010 == 0
            assert flags & 0b100 == 0
            if split == "train":
                assert flags & 0b001 == 0
            else:
                assert flags & 0b001 != 0

    for filename, row in manifest["output_file_sha256"].items():
        assert _sha(output / filename) == row["sha256"]
    assert not (output / "train.bin").exists()
    assert manifest["sources"]["0"]["train"]["tokens"] == 20
    assert manifest["sources"]["1"]["val"]["tokens"] == 20
    assert manifest["sources"]["1"]["train"]["locked_eval_documents_in_root_split"] == 1
    assert manifest["sources"]["1"]["val"]["locked_eval_documents_in_root_split"] == 1
    for row in manifest["sources"].values():
        assert row["train"]["relative_share_error"] <= 0.01
        assert row["val"]["relative_share_error"] <= 0.01
    licenses = (output / "LICENSES_AND_PROVENANCE.md").read_text(encoding="utf-8")
    assert "Mixtral-8x7B-Instruct" in licenses
    assert "CC BY-SA attribution requirement" in licenses
    assert "Web-derived text is third-party copyrighted material released in public research datasets." in licenses


def test_create_only_and_rejects_wrong_root_link(tmp_path: Path) -> None:
    root, receipt, tokenizer, base = _write_root(tmp_path)
    output = base / "export"
    output.mkdir()
    with pytest.raises(FileExistsError):
        export_view_slice(root, receipt, tokenizer, output, 40, 40, seed=1)

    bad_root = base / "bad_root"
    bad_root.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="invalid corpus root"):
        export_view_slice(bad_root, receipt, tokenizer, base / "another_export", 40, 40, seed=1)


def test_document_span_uses_global_offsets_across_shard_boundary(tmp_path: Path) -> None:
    root_path, _, tokenizer, _ = _write_root(tmp_path)
    root = exporter._load_root(root_path, tokenizer)
    output = tmp_path / "streamed"
    output.mkdir()
    records = [
        {"ordinal": 0, "split": "train", "start": 0, "length": 10},
        {"ordinal": 1, "split": "train", "start": 10, "length": 10},
        {"ordinal": 4, "split": "train", "start": 40, "length": 10},
    ]

    _, shards, prefix = exporter._stream_selected_documents(
        root, records, output, read_chunk_bytes=16,
        expected_train_tokens=30, shard_tokens=15)
    exporter._write_spans(output, "train", records)

    assert [row["token_count"] for row in shards] == [15, 15]
    assert [row["cumulative_tokens"] for row in shards] == [15, 30]
    assert prefix["available"] is False
    starts = np.load(output / "train.doc_spans.start.npy", allow_pickle=False)
    lengths = np.load(output / "train.doc_spans.length.npy", allow_pickle=False)
    assert np.array_equal(starts, np.asarray([0, 10, 20], dtype="<i8"))
    assert np.array_equal(lengths, np.full(3, 10, dtype="<i8"))
    root_tokens = np.fromfile(root_path / "general.bin", dtype="<u2")
    exported_tokens = np.concatenate([
        np.fromfile(output / row["filename"], dtype="<u2") for row in shards
    ])
    expected = np.concatenate([root_tokens[0:10], root_tokens[10:20], root_tokens[40:50]])
    assert exported_tokens.tobytes() == expected.tobytes()
