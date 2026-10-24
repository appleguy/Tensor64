#!/usr/bin/env python3
"""Stream and verify xz-packaged uint16 token shards with bounded memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np

CHUNK_BYTES = 1 << 20
PACKAGE_SCHEMA = "t64-pod-slice-package-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _check_sha(value: str, label: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value or ""):
        raise ValueError(f"invalid SHA-256 in package manifest: {label}")


def _load_package(package_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    if not lzma.is_check_supported(lzma.CHECK_SHA256):
        raise RuntimeError("this Python/liblzma build does not support the package's XZ SHA-256 check")
    package = Path(package_dir)
    if not package.is_dir():
        raise FileNotFoundError(package)
    manifest = json.loads((package / "package_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != PACKAGE_SCHEMA:
        raise ValueError("unsupported package manifest schema")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("package manifest has no files table")
    expected = set(files) | {"package_manifest.json"}
    actual = {path.name for path in package.iterdir() if path.is_file()}
    if expected != actual:
        raise ValueError("package has missing or unexpected files")
    for name, record in files.items():
        if Path(name).name != name:
            raise ValueError(f"unsafe package filename: {name}")
        _check_sha(record.get("compressed_sha256", ""), f"{name} compressed")
        _check_sha(record.get("decompressed_sha256", ""), f"{name} decompressed")
    return package, manifest


def _check_compressed(package: Path, filename: str, record: dict[str, Any]) -> None:
    path = package / filename
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    if path.stat().st_size != record["compressed_bytes"]:
        raise ValueError(f"{filename}: compressed byte count mismatch")
    if _sha256_file(path) != record["compressed_sha256"]:
        raise ValueError(f"{filename}: compressed SHA-256 mismatch")


def _iter_xz_shards(
    package: Path,
    filename: str,
    file_record: dict[str, Any],
    shards: list[dict[str, Any]],
    materialize: bool,
) -> Iterator[tuple[int, np.ndarray | None]]:
    _check_compressed(package, filename, file_record)
    digest = hashlib.sha256()
    raw_total = 0
    with lzma.open(package / filename, "rb") as stream:
        for shard in shards:
            raw_bytes = int(shard["raw_bytes"])
            if raw_bytes < 0 or raw_bytes % 2:
                raise ValueError(f"{filename}: invalid uint16 shard byte count")
            remaining = raw_bytes
            shard_digest = hashlib.sha256()
            data = bytearray() if materialize else None
            while remaining:
                chunk = stream.read(min(CHUNK_BYTES, remaining))
                if not chunk:
                    raise ValueError(f"{filename}: truncated while reading shard {shard['index']}")
                remaining -= len(chunk)
                raw_total += len(chunk)
                digest.update(chunk)
                shard_digest.update(chunk)
                if data is not None:
                    data.extend(chunk)
            if shard_digest.hexdigest() != shard["decompressed_sha256"]:
                raise ValueError(f"{filename}: decompressed SHA-256 mismatch for shard {shard['index']}")
            array = np.frombuffer(data, dtype="<u2") if data is not None else None
            yield int(shard["index"]), array
        if stream.read(1):
            raise ValueError(f"{filename}: decompressed stream has trailing bytes")
    if raw_total != int(file_record["raw_bytes"]):
        raise ValueError(f"{filename}: decompressed byte count mismatch")
    if digest.hexdigest() != file_record["decompressed_sha256"]:
        raise ValueError(f"{filename}: decompressed SHA-256 mismatch")


def iter_train_shards(
    package_dir: str | Path,
    start_shard: int = 0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield verified little-endian uint16 arrays, one source shard at a time."""
    package, manifest = _load_package(package_dir)
    total_shards = sum(int(group["shard_count"]) for group in manifest["train_groups"])
    if start_shard < 0 or start_shard > total_shards:
        raise ValueError(f"start_shard must be in [0, {total_shards}]")
    for group in manifest["train_groups"]:
        first = int(group["first_shard_index"])
        if first + int(group["shard_count"]) <= start_shard:
            continue
        filename = group["filename"]
        record = manifest["files"][filename]
        for index, array in _iter_xz_shards(package, filename, record, group["shards"], True):
            if index >= start_shard:
                assert array is not None
                yield index, array


def read_val(package_dir: str | Path) -> np.ndarray:
    package, manifest = _load_package(package_dir)
    filename = manifest["val_file"]
    record = manifest["files"][filename]
    token_count = int(manifest["totals"]["val_tokens"])
    rows = [{
        "index": 0,
        "source_filename": "val.bin",
        "token_count": token_count,
        "raw_bytes": int(record["raw_bytes"]),
        "decompressed_sha256": record["decompressed_sha256"],
    }]
    decoded = list(_iter_xz_shards(package, filename, record, rows, True))
    _, array = decoded[0]
    assert array is not None
    return array


def verify_package(package_dir: str | Path) -> dict[str, int]:
    package, manifest = _load_package(package_dir)
    shard_count = 0
    train_bytes = 0
    for group in manifest["train_groups"]:
        filename = group["filename"]
        rows = group["shards"]
        for _index, _array in _iter_xz_shards(package, filename, manifest["files"][filename], rows, False):
            shard_count += 1
        train_bytes += int(manifest["files"][filename]["raw_bytes"])
    val_file = manifest["val_file"]
    val_record = manifest["files"][val_file]
    val_row = [{
        "index": 0,
        "source_filename": "val.bin",
        "token_count": int(manifest["totals"]["val_tokens"]),
        "raw_bytes": int(val_record["raw_bytes"]),
        "decompressed_sha256": val_record["decompressed_sha256"],
    }]
    for _index, _array in _iter_xz_shards(package, val_file, val_record, val_row, False):
        pass
    for name, record in manifest["files"].items():
        if record.get("compression") == "copy":
            path = package / name
            if path.stat().st_size != record["raw_bytes"] or path.stat().st_size != record["compressed_bytes"]:
                raise ValueError(f"{name}: copied byte count mismatch")
            if _sha256_file(path) != record["compressed_sha256"]:
                raise ValueError(f"{name}: copied file SHA-256 mismatch")
            if record["compressed_sha256"] != record["decompressed_sha256"]:
                raise ValueError(f"{name}: copied file hashes disagree")
    return {"train_shards": shard_count, "train_bytes": train_bytes,
            "val_bytes": int(val_record["raw_bytes"])}


def _write_shard(output_dir: Path, filename: str, data: bytes) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    temporary = output_dir / f".{filename}.partial"
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if destination.exists() or destination.is_symlink():
        temporary.unlink(missing_ok=True)
        raise FileExistsError(destination)
    os.rename(temporary, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="verify every compressed and decompressed SHA-256")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--resume-at", type=int, default=0, help="train shard index; prior shards in its group are verified")
    parser.add_argument("--output-dir", type=Path, help="write decompressed shard files here (create-only per filename)")
    args = parser.parse_args()
    if args.verify_only:
        if args.output_dir is not None:
            parser.error("--verify-only cannot be combined with --output-dir")
        print(json.dumps({"verified": True, **verify_package(args.package)}, sort_keys=True))
        return
    if args.output_dir is None:
        parser.error("set --output-dir or use --verify-only")
    if args.split == "val":
        if args.resume_at:
            parser.error("--resume-at applies only to train")
        array = read_val(args.package)
        path = _write_shard(args.output_dir, "val.bin", array.tobytes())
        print(json.dumps({"written": str(path), "tokens": int(array.size)}, sort_keys=True))
        return
    for index, array in iter_train_shards(args.package, args.resume_at):
        path = _write_shard(args.output_dir, f"train_{index:04d}.bin", array.tobytes())
        print(json.dumps({"written": str(path), "tokens": int(array.size)}, sort_keys=True))


if __name__ == "__main__":
    main()
