#!/usr/bin/env python3
"""Create a streamable xz package from a token-only view-slice export."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

CHUNK_BYTES = 1 << 20
PACKAGE_SCHEMA = "t64-pod-slice-package-v1"
TRAIN_RE = re.compile(r"train_(\d{4})\.bin\Z")
ANCILLARY_ALLOWLIST = {
    "LICENSES_AND_PROVENANCE.md",
    "train.doc_spans.start.npy",
    "train.doc_spans.length.npy",
    "val.doc_spans.start.npy",
    "val.doc_spans.length.npy",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _record_sha(row: dict[str, Any] | None) -> str | None:
    if not isinstance(row, dict):
        return None
    value = row.get("sha256")
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) else None


def _filter(dict_size: int) -> list[dict[str, int]]:
    return [{
        "id": lzma.FILTER_LZMA2,
        "dict_size": dict_size,
        "lc": 3,
        "lp": 1,
        "pb": 1,
        "mode": lzma.MODE_NORMAL,
    }]


def _emit(stream, digest, payload: bytes) -> int:
    if not payload:
        return 0
    stream.write(payload)
    digest.update(payload)
    return len(payload)


def _compress_sources(
    sources: Iterable[tuple[Path, str, int, str | None]],
    destination: Path,
    dict_size: int,
    prefix_digest: hashlib._Hash | None = None,
    prefix_count: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    compressor = lzma.LZMACompressor(
        format=lzma.FORMAT_XZ,
        check=lzma.CHECK_SHA256,
        filters=_filter(dict_size),
    )
    compressed_digest = hashlib.sha256()
    decompressed_digest = hashlib.sha256()
    compressed_bytes = 0
    raw_bytes = 0
    shard_rows: list[dict[str, Any]] = []
    with destination.open("xb") as output:
        for path, name, token_count, expected_sha in sources:
            shard_digest = hashlib.sha256()
            shard_bytes = 0
            with path.open("rb") as source:
                while chunk := source.read(CHUNK_BYTES):
                    shard_bytes += len(chunk)
                    raw_bytes += len(chunk)
                    shard_digest.update(chunk)
                    decompressed_digest.update(chunk)
                    if prefix_digest is not None and len(shard_rows) < prefix_count:
                        prefix_digest.update(chunk)
                    compressed_bytes += _emit(output, compressed_digest, compressor.compress(chunk))
            if shard_bytes != token_count * 2:
                raise ValueError(f"{path.name}: expected {token_count * 2} bytes, found {shard_bytes}")
            shard_sha = shard_digest.hexdigest()
            if expected_sha is not None and shard_sha != expected_sha:
                raise ValueError(f"{path.name}: SHA-256 does not match export_manifest.json")
            shard_rows.append({
                "index": len(shard_rows),
                "source_filename": name,
                "token_count": token_count,
                "raw_bytes": shard_bytes,
                "decompressed_sha256": shard_sha,
            })
        compressed_bytes += _emit(output, compressed_digest, compressor.flush())
        output.flush()
        os.fsync(output.fileno())
    return ({
        "compressed_bytes": compressed_bytes,
        "raw_bytes": raw_bytes,
        "compressed_sha256": compressed_digest.hexdigest(),
        "decompressed_sha256": decompressed_digest.hexdigest(),
    }, shard_rows)


def _compress_group_job(spec: tuple[int, int, list[dict[str, Any]], Path, int]) -> tuple[int, int, str, dict[str, Any], list[dict[str, Any]]]:
    group_index, start, members, destination_dir, dict_size = spec
    filename = f"train_g{group_index:03d}.bin.xz"
    file_info, group_shards = _compress_sources(
        ((row["path"], row["filename"], row["token_count"], row.get("sha256")) for row in members),
        destination_dir / filename,
        dict_size,
    )
    for offset, row in enumerate(group_shards):
        row["index"] = start + offset
    return group_index, start, filename, file_info, group_shards


def _sha256_prefix(rows: list[dict[str, Any]], count: int) -> str:
    digest = hashlib.sha256()
    for row in rows[:count]:
        with row["path"].open("rb") as stream:
            while chunk := stream.read(CHUNK_BYTES):
                digest.update(chunk)
    return digest.hexdigest()


def _validate_source(source: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[Path], Path]:
    if not source.is_dir() or source.is_symlink():
        raise ValueError("source must be a real export directory")
    manifest_path = source / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "t64-public-token-slice-export-v1":
        raise ValueError("unsupported export_manifest.json schema")
    privacy = manifest.get("privacy", {})
    if privacy != {
        "token_ids_only": True,
        "raw_document_text_included": False,
        "urls_included": False,
        "per_document_metadata_included": False,
    }:
        raise ValueError("source export does not declare the required token-only privacy contract")

    shard_rows = manifest.get("train_shards")
    sharding = manifest.get("training_sharding", {})
    shard_tokens = sharding.get("tokens_per_shard")
    if not isinstance(shard_rows, list) or not shard_rows or not isinstance(shard_tokens, int) or shard_tokens <= 0:
        raise ValueError("export manifest is missing train shard metadata")
    normalized_rows: list[dict[str, Any]] = []
    for expected_index, row in enumerate(shard_rows):
        name = row.get("filename")
        match = TRAIN_RE.fullmatch(name or "")
        if not match or int(match.group(1)) != expected_index:
            raise ValueError("train shards must be consecutively numbered from train_0000.bin")
        token_count = row.get("token_count")
        if not isinstance(token_count, int) or token_count != shard_tokens:
            raise ValueError(f"invalid token_count for {name}")
        if _record_sha(row) is None:
            raise ValueError(f"missing or invalid SHA-256 for {name}")
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"missing or linked train shard: {name}")
        if path.stat().st_size != token_count * 2:
            raise ValueError(f"{name}: byte size does not match token_count")
        normalized_rows.append({**row, "path": path})

    val_path = source / "val.bin"
    val_info = manifest.get("outputs", {}).get("val", {})
    val_tokens = val_info.get("tokens")
    val_sha = _record_sha(manifest.get("output_file_sha256", {}).get("val.bin"))
    if not isinstance(val_tokens, int) or val_tokens <= 0 or not val_path.is_file() or val_path.is_symlink():
        raise ValueError("missing or invalid val.bin metadata")
    if val_path.stat().st_size != val_tokens * 2:
        raise ValueError("val.bin byte size does not match manifest token count")

    file_hashes = manifest.get("output_file_sha256", {})
    names_in_manifest = set(file_hashes)
    train_names = {row["filename"] for row in normalized_rows}
    ancillary_names = names_in_manifest - train_names - {"val.bin"}
    if ancillary_names != ANCILLARY_ALLOWLIST:
        missing = sorted(ANCILLARY_ALLOWLIST - ancillary_names)
        extra = sorted(ancillary_names - ANCILLARY_ALLOWLIST)
        raise ValueError(f"ancillary payload set mismatch: missing={missing}, extra={extra}")
    ancillary: list[Path] = []
    for name in sorted(ancillary_names):
        path = source / name
        expected = _record_sha(file_hashes.get(name))
        if not path.is_file() or path.is_symlink() or expected is None:
            raise ValueError(f"missing or invalid ancillary payload: {name}")
        if _sha256_file(path) != expected:
            raise ValueError(f"{name}: SHA-256 does not match export_manifest.json")
        ancillary.append(path)

    actual_files = {p.name for p in source.iterdir() if p.is_file()}
    expected_files = names_in_manifest | {"export_manifest.json"}
    if actual_files != expected_files:
        raise ValueError("source directory contains unexpected or missing files")
    if _sha256_file(val_path) != val_sha:
        raise ValueError("val.bin SHA-256 does not match export_manifest.json")
    return manifest, normalized_rows, ancillary, val_path


def _write_copy(source: Path, target: Path, expected_sha: str) -> dict[str, Any]:
    shutil.copyfile(source, target)
    digest = _sha256_file(target)
    if digest != expected_sha:
        raise ValueError(f"{source.name}: copied SHA-256 differs from export_manifest.json")
    return {
        "compression": "copy",
        "compressed_bytes": target.stat().st_size,
        "raw_bytes": source.stat().st_size,
        "compressed_sha256": digest,
        "decompressed_sha256": digest,
    }


def pack_slice(
    source_dir: str | Path,
    output_dir: str | Path,
    group_size: int = 4,
    dict_size_mib: int = 256,
    workers: int = 1,
) -> dict[str, Any]:
    source = Path(source_dir).absolute()
    output = Path(output_dir).absolute()
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if dict_size_mib < 1 or dict_size_mib > 1024:
        raise ValueError("dict_size_mib must be between 1 and 1024")
    if workers < 1 or workers > 6:
        raise ValueError("workers must be between 1 and 6")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    manifest, shard_rows, ancillary, val_path = _validate_source(source)
    if not output.parent.is_dir():
        raise FileNotFoundError(f"output parent must already exist: {output.parent}")
    staging_root = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-data")
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{output.name}.partial-", dir=staging_root))
    try:
        package_files: dict[str, dict[str, Any]] = {}
        groups: list[dict[str, Any]] = []
        prefix = manifest.get("prefix_650M", {})
        prefix_available = prefix.get("available") is True
        prefix_count = int(prefix.get("shards", 26)) if prefix_available else 0
        if prefix_available and prefix_count > len(shard_rows):
            raise ValueError("prefix_650M refers to shards that are absent")
        prefix_digest = hashlib.sha256() if prefix_available and workers == 1 else None
        prefix_sha = None
        if prefix_available and workers > 1:
            prefix_sha = _sha256_prefix(shard_rows, prefix_count)
            if prefix_sha != prefix.get("sha256"):
                raise ValueError("concatenated 650M prefix SHA-256 does not match export_manifest.json")

        specs = [
            (group_index, start, shard_rows[start:start + group_size], staging, dict_size_mib * 1024 * 1024)
            for group_index, start in enumerate(range(0, len(shard_rows), group_size))
        ]

        def record_group(result: tuple[int, int, str, dict[str, Any], list[dict[str, Any]]]) -> None:
            _group_index, start, filename, file_info, group_shards = result
            package_files[filename] = {"compression": "xz-lzma2", **file_info}
            groups.append({
                "filename": filename,
                "first_shard_index": start,
                "shard_count": len(group_shards),
                "shards": group_shards,
            })

        if workers == 1:
            for spec in specs:
                group_index, start, members, destination_dir, dict_size = spec
                filename = f"train_g{group_index:03d}.bin.xz"
                file_info, group_shards = _compress_sources(
                    ((row["path"], row["filename"], row["token_count"], row.get("sha256")) for row in members),
                    destination_dir / filename,
                    dict_size,
                    prefix_digest=prefix_digest if start < prefix_count else None,
                    prefix_count=max(0, min(prefix_count - start, len(members))),
                )
                for offset, row in enumerate(group_shards):
                    row["index"] = start + offset
                record_group((group_index, start, filename, file_info, group_shards))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for result in pool.map(_compress_group_job, specs):
                    record_group(result)

        if prefix_available:
            observed_prefix_sha = prefix_sha or (prefix_digest.hexdigest() if prefix_digest is not None else None)
            if observed_prefix_sha != prefix.get("sha256"):
                raise ValueError("concatenated 650M prefix SHA-256 does not match export_manifest.json")

        val_file = "val.bin.xz"
        val_info, _ = _compress_sources(
            [(val_path, "val.bin", int(manifest["outputs"]["val"]["tokens"]),
              _record_sha(manifest["output_file_sha256"].get("val.bin")))],
            staging / val_file,
            dict_size_mib * 1024 * 1024,
        )
        package_files[val_file] = {"compression": "xz-lzma2", **val_info}

        for path in ancillary:
            expected_sha = _record_sha(manifest["output_file_sha256"].get(path.name))
            assert expected_sha is not None
            package_files[path.name] = _write_copy(path, staging / path.name, expected_sha)
        export_manifest = source / "export_manifest.json"
        shutil.copyfile(export_manifest, staging / "export_manifest.json")
        manifest_sha = _sha256_file(staging / "export_manifest.json")
        if manifest_sha != _sha256_file(export_manifest):
            raise ValueError("copied export_manifest.json did not remain byte-identical")
        package_files["export_manifest.json"] = {
            "compression": "copy",
            "compressed_bytes": (staging / "export_manifest.json").stat().st_size,
            "raw_bytes": (staging / "export_manifest.json").stat().st_size,
            "compressed_sha256": manifest_sha,
            "decompressed_sha256": manifest_sha,
        }

        raw_token_bytes = sum(row["path"].stat().st_size for row in shard_rows) + val_path.stat().st_size
        compressed_token_bytes = sum(
            row["compressed_bytes"] for name, row in package_files.items()
            if name.endswith(".xz")
        )
        total_package_bytes = sum(path.stat().st_size for path in staging.iterdir() if path.is_file())
        prefix_shards = prefix_count if prefix_available else 0
        partial_group = prefix_shards // group_size if prefix_shards % group_size else None
        package = {
            "schema": PACKAGE_SCHEMA,
            "source_schema": manifest["schema"],
            "compression": {
                "format": "xz",
                "filter": "LZMA2",
                "lc": 3,
                "lp": 1,
                "pb": 1,
                "dict_bytes": dict_size_mib * 1024 * 1024,
                "check": "SHA-256",
                "group_size_shards": group_size,
                "encoder_threads": 1,
                "parallel_group_workers": workers,
            },
            "train_groups": groups,
            "val_file": val_file,
            "files": package_files,
            "prefix_650M": {
                "available": prefix_available,
                "tokens": int(prefix.get("tokens", 0)) if prefix_available else 0,
                "shards": prefix_shards,
                "sha256": prefix.get("sha256") if prefix_available else None,
                "group_size_shards": group_size,
                "boundary_aligned": prefix_available and prefix_shards % group_size == 0,
                "complete_groups": prefix_shards // group_size if prefix_available else 0,
                "partial_group_index": partial_group,
                "partial_group_filename": (
                    f"train_g{partial_group:03d}.bin.xz" if partial_group is not None else None
                ),
                "shards_in_partial_group": prefix_shards % group_size if prefix_available else 0,
            },
            "totals": {
                "train_tokens": sum(int(row["token_count"]) for row in shard_rows),
                "val_tokens": int(manifest["outputs"]["val"]["tokens"]),
                "raw_token_bytes": raw_token_bytes,
                "compressed_token_bytes": compressed_token_bytes,
                "token_compression_ratio": raw_token_bytes / compressed_token_bytes,
                "package_payload_bytes_excluding_package_manifest": total_package_bytes,
                "package_payload_gb_decimal_excluding_package_manifest": total_package_bytes / 1_000_000_000,
                "package_payload_gib_excluding_package_manifest": total_package_bytes / (1024 ** 3),
                "total_package_bytes": 0,
                "total_package_gb_decimal": 0.0,
                "total_package_gib": 0.0,
            },
        }
        for _ in range(8):
            manifest_size = len((json.dumps(package, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            total_bytes = total_package_bytes + manifest_size
            totals = {
                "total_package_bytes": total_bytes,
                "total_package_gb_decimal": total_bytes / 1_000_000_000,
                "total_package_gib": total_bytes / (1024 ** 3),
            }
            if all(package["totals"].get(key) == value for key, value in totals.items()):
                break
            package["totals"].update(totals)
        manifest_out = staging / "package_manifest.json"
        with manifest_out.open("x", encoding="utf-8") as stream:
            json.dump(package, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if total_package_bytes + manifest_out.stat().st_size != package["totals"]["total_package_bytes"]:
            raise AssertionError("package_manifest.json total-size accounting did not converge")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        os.rename(staging, output)
        return package
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="export_view_slice_v1.py output directory")
    parser.add_argument("output", type=Path, help="new package directory; must not exist")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--dict-size-mib", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1, help="parallel independent group streams; maximum 6")
    args = parser.parse_args()
    result = pack_slice(args.source, args.output, args.group_size, args.dict_size_mib, args.workers)
    print(json.dumps({"package": str(args.output), "totals": result["totals"]}, sort_keys=True))


if __name__ == "__main__":
    main()
