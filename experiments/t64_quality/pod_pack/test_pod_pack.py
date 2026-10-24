from __future__ import annotations

import filecmp
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.t64_quality.pod_pack.pack_slice import pack_slice
from experiments.t64_quality.pod_pack.stream_reader import (
    iter_train_shards,
    read_val,
    verify_package,
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _mini_export(root: Path, shard_count: int = 11) -> list[np.ndarray]:
    root.mkdir()
    tokens_per_shard = 17
    arrays = [
        (np.arange(tokens_per_shard, dtype=np.uint16) + index * 100).astype("<u2")
        for index in range(shard_count)
    ]
    files: dict[str, dict[str, object]] = {}
    train_rows = []
    for index, array in enumerate(arrays):
        name = f"train_{index:04d}.bin"
        array.tofile(root / name)
        files[name] = {"bytes": (root / name).stat().st_size, "sha256": _sha(root / name)}
        train_rows.append({
            "filename": name,
            "token_count": int(array.size),
            "sha256": _sha(root / name),
            "cumulative_tokens": (index + 1) * tokens_per_shard,
        })
    val = np.asarray([8191, 0, 5, 12, 8190], dtype="<u2")
    val.tofile(root / "val.bin")
    files["val.bin"] = {"bytes": (root / "val.bin").stat().st_size, "sha256": _sha(root / "val.bin")}
    for name, payload in {
        "train.doc_spans.start.npy": b"train starts",
        "train.doc_spans.length.npy": b"train lengths",
        "val.doc_spans.start.npy": b"val starts",
        "val.doc_spans.length.npy": b"val lengths",
        "LICENSES_AND_PROVENANCE.md": b"token-only fixture\n",
    }.items():
        (root / name).write_bytes(payload)
        files[name] = {"bytes": len(payload), "sha256": _sha(root / name)}
    manifest = {
        "schema": "t64-public-token-slice-export-v1",
        "training_sharding": {"tokens_per_shard": tokens_per_shard},
        "outputs": {
            "train": {"tokens": shard_count * tokens_per_shard},
            "val": {"tokens": int(val.size)},
        },
        "train_shards": train_rows,
        "prefix_650M": {"available": False, "shards": 26, "tokens": 650_000_000, "sha256": None},
        "privacy": {
            "token_ids_only": True,
            "raw_document_text_included": False,
            "urls_included": False,
            "per_document_metadata_included": False,
        },
        "output_file_sha256": files,
    }
    (root / "export_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return arrays


def test_pack_stream_resume_verify_and_preserve_files(tmp_path: Path) -> None:
    source = tmp_path / "export"
    expected = _mini_export(source)
    output = tmp_path / "packed"
    before = {path.name: _sha(path) for path in source.iterdir() if path.is_file()}

    package = pack_slice(source, output, group_size=4, dict_size_mib=1)
    assert [group["shard_count"] for group in package["train_groups"]] == [4, 4, 3]
    assert package["prefix_650M"]["available"] is False
    assert package["totals"]["total_package_bytes"] == sum(
        path.stat().st_size for path in output.iterdir() if path.is_file()
    )
    assert verify_package(output)["train_shards"] == len(expected)
    assert np.array_equal(read_val(output), np.asarray([8191, 0, 5, 12, 8190], dtype="<u2"))
    decoded = list(iter_train_shards(output))
    assert [index for index, _array in decoded] == list(range(len(expected)))
    for (_, actual), wanted in zip(decoded, expected):
        assert actual.dtype == np.dtype("<u2")
        assert np.array_equal(actual, wanted)
    resumed = list(iter_train_shards(output, start_shard=5))
    assert [index for index, _array in resumed] == list(range(5, len(expected)))
    assert {path.name: _sha(path) for path in source.iterdir() if path.is_file()} == before
    compressed_inputs = {f"train_{index:04d}.bin" for index in range(len(expected))} | {"val.bin"}
    for name, digest in before.items():
        if name != "export_manifest.json" and name not in compressed_inputs:
            assert _sha(output / name) == digest
    assert (output / "export_manifest.json").read_bytes() == (source / "export_manifest.json").read_bytes()


def test_create_only_and_checksum_rejection(tmp_path: Path) -> None:
    source = tmp_path / "export"
    _mini_export(source, shard_count=2)
    output = tmp_path / "packed"
    pack_slice(source, output, group_size=2, dict_size_mib=1)
    with pytest.raises(FileExistsError):
        pack_slice(source, output, group_size=2, dict_size_mib=1)
    packed_group = output / "train_g000.bin.xz"
    packed_group.write_bytes(packed_group.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="compressed (byte count|SHA-256) mismatch"):
        verify_package(output)


def test_prefix_boundary_reports_partial_group(tmp_path: Path) -> None:
    source = tmp_path / "export"
    arrays = _mini_export(source, shard_count=26)
    manifest_path = source / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for index, array in enumerate(arrays):
        digest.update(array.tobytes())
    manifest["prefix_650M"] = {
        "available": True,
        "shards": 26,
        "tokens": len(arrays) * arrays[0].size,
        "sha256": digest.hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "packed"
    package = pack_slice(source, output, group_size=4, dict_size_mib=1, workers=2)
    assert package["prefix_650M"] == {
        "available": True,
        "tokens": len(arrays) * arrays[0].size,
        "shards": 26,
        "sha256": digest.hexdigest(),
        "group_size_shards": 4,
        "boundary_aligned": False,
        "complete_groups": 6,
        "partial_group_index": 6,
        "partial_group_filename": "train_g006.bin.xz",
        "shards_in_partial_group": 2,
    }
    assert package["compression"]["parallel_group_workers"] == 2


def test_real_export_round_trip_when_paths_are_supplied(tmp_path: Path) -> None:
    source_value = os.environ.get("T64_POD_PACK_REAL_EXPORT")
    package_value = os.environ.get("T64_POD_PACK_REAL_PACKAGE")
    if not source_value or not package_value:
        pytest.skip("set T64_POD_PACK_REAL_EXPORT and T64_POD_PACK_REAL_PACKAGE for the real-slice check")
    source = Path(source_value)
    package = Path(package_value)
    if not package.exists():
        pack_slice(source, package)
    summary = verify_package(package)
    export = json.loads((source / "export_manifest.json").read_text(encoding="utf-8"))
    assert summary["train_shards"] == len(export["train_shards"])

    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    for index, tokens in iter_train_shards(package):
        tokens.tofile(unpacked / f"train_{index:04d}.bin")
    read_val(package).tofile(unpacked / "val.bin")
    for name in [row["filename"] for row in export["train_shards"]] + ["val.bin"]:
        original = source / name
        restored = unpacked / name
        assert restored.stat().st_size == original.stat().st_size
        assert _sha(restored) == _sha(original)
        assert filecmp.cmp(original, restored, shallow=False)
    for name in sorted(set(export["output_file_sha256"]) - {"val.bin"} -
                       {row["filename"] for row in export["train_shards"]}):
        assert (package / name).read_bytes() == (source / name).read_bytes()
