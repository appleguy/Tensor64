#!/usr/bin/env python3
"""Compare xz, Brotli, and Zstandard on the same consecutive token groups."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

CHUNK_BYTES = 1 << 20
DEFAULT_SCRATCH = Path("/Volumes/NVM/AI Agent Runtime/tmp/t64-data")


def _copy_group(paths: list[Path], destination: Path) -> int:
    total = 0
    with destination.open("xb") as output:
        for path in paths:
            with path.open("rb") as source:
                while chunk := source.read(CHUNK_BYTES):
                    output.write(chunk)
                    total += len(chunk)
    return total


def _run_encode(command: list[str], output: Path) -> float:
    start = time.perf_counter()
    with output.open("xb") as target:
        completed = subprocess.run(command, stdout=target, stderr=subprocess.PIPE, check=False)
        target.flush()
        os.fsync(target.fileno())
    if completed.returncode:
        raise RuntimeError(f"compression command failed ({completed.returncode}): {completed.stderr.decode(errors='replace')[-1000:]}")
    return time.perf_counter() - start


def _run_decode(command: list[str]) -> float:
    start = time.perf_counter()
    completed = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
    if completed.returncode:
        raise RuntimeError(f"decompression command failed ({completed.returncode}): {completed.stderr.decode(errors='replace')[-1000:]}")
    return time.perf_counter() - start


def _verify_decode(command: list[str], expected: Path) -> None:
    digest = hashlib.sha256()
    output_bytes = 0
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert process.stdout is not None
    while chunk := process.stdout.read(CHUNK_BYTES):
        output_bytes += len(chunk)
        digest.update(chunk)
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"decompression failed verification pass ({return_code})")
    expected_digest = hashlib.sha256()
    with expected.open("rb") as source:
        while chunk := source.read(CHUNK_BYTES):
            expected_digest.update(chunk)
    if output_bytes != expected.stat().st_size or digest.digest() != expected_digest.digest():
        raise ValueError(f"decompressed bytes do not match {expected.name}")


def _decode_parallel(commands: list[list[str]]) -> float:
    start = time.perf_counter()
    processes = [
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for command in commands
    ]
    for process in processes:
        _stdout, stderr = process.communicate()
        if process.returncode:
            raise RuntimeError(f"parallel decompression failed ({process.returncode}): {stderr.decode(errors='replace')[-1000:]}")
    return time.perf_counter() - start


def _codec_commands(codec: str, raw: Path, threads: int = 1) -> tuple[list[str], Callable[[Path], list[str]]]:
    if codec == "xz":
        encode = ["xz", "--threads=1", "--check=sha256",
                  "--lzma2=dict=256MiB,lc=3,lp=1,pb=1", "-c", str(raw)]
        return encode, lambda packed: ["xz", "-T1" if threads == 1 else f"-T{threads}", "-dc", "--", str(packed)]
    if codec == "brotli-11":
        encode = ["brotli", "-q", "11", "--lgwin=24", "-c", str(raw)]
        return encode, lambda packed: ["brotli", "-d", "-c", "--", str(packed)]
    if codec == "zstd-19-long27":
        encode = ["zstd", "-q", "-19", "--long=27", "-T1", "-c", str(raw)]
        return encode, lambda packed: ["zstd", "-q", "-d", "-T1" if threads == 1 else f"-T{threads}", "-c", "--", str(packed)]
    raise ValueError(codec)


def benchmark(
    source_dir: str | Path,
    scratch_dir: str | Path = DEFAULT_SCRATCH,
    shards_per_group: int = 4,
    groups: int = 4,
) -> dict:
    source = Path(source_dir)
    export = json.loads((source / "export_manifest.json").read_text(encoding="utf-8"))
    shards = export.get("train_shards", [])
    if shards_per_group <= 0 or groups <= 0 or len(shards) < shards_per_group * groups:
        raise ValueError("not enough train shards for the requested benchmark")
    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    result = {"schema": "t64-pod-pack-backend-benchmark-v1", "shards_per_group": shards_per_group,
              "groups": groups, "codecs": {}}
    with tempfile.TemporaryDirectory(prefix="pod-pack-bench-", dir=scratch) as temporary:
        root = Path(temporary)
        raw_files = []
        raw_bytes = 0
        for group_index in range(groups):
            first = group_index * shards_per_group
            names = [row["filename"] for row in shards[first:first + shards_per_group]]
            raw = root / f"raw_{group_index:03d}.bin"
            raw_bytes += _copy_group([source / name for name in names], raw)
            raw_files.append(raw)

        for codec in ("xz", "brotli-11", "zstd-19-long27"):
            packed_files = []
            compress_seconds = 0.0
            for index, raw in enumerate(raw_files):
                packed = root / f"{codec}_{index:03d}.packed"
                command, _ = _codec_commands(codec, raw)
                compress_seconds += _run_encode(command, packed)
                packed_files.append(packed)
            compressed_bytes = sum(path.stat().st_size for path in packed_files)

            _, single_decoder = _codec_commands(codec, raw_files[0], threads=1)
            single_seconds = sum(_run_decode(single_decoder(packed)) for packed in packed_files)
            parallel_commands = [
                _codec_commands(codec, raw_files[0], threads=1)[1](packed)
                for packed in packed_files
            ]
            parallel_seconds = _decode_parallel(parallel_commands)
            for packed, raw in zip(packed_files, raw_files):
                _verify_decode(_codec_commands(codec, raw, threads=1)[1](packed), raw)
            result["codecs"][codec] = {
                "raw_bytes": raw_bytes,
                "compressed_bytes": compressed_bytes,
                "ratio_raw_over_compressed": raw_bytes / compressed_bytes,
                "compress_seconds": compress_seconds,
                "decode_single_streams_mb_s": raw_bytes / single_seconds / 1_000_000,
                "decode_4_workers_mb_s": raw_bytes / parallel_seconds / 1_000_000,
                "roundtrip_sha256_verified": True,
                "decode_4_workers_note": "four independent group streams decoded concurrently; aggregate output rate",
            }

        # Compare xz's parallel block mode with the ordinary cross-shard stream.
        # A smaller 16 MiB dictionary permits 64 MiB blocks; the ratio test decides
        # whether this format is eligible for production packaging.
        raw = raw_files[0]
        ordinary = root / "xz_default_first_group.xz"
        _run_encode(_codec_commands("xz", raw)[0], ordinary)
        block = root / "xz_block_parallel_first_group.xz"
        block_seconds = _run_encode([
            "xz", "--threads=4", "--block-size=64MiB", "--check=sha256",
            "--lzma2=dict=16MiB,lc=3,lp=1,pb=1", "-c", str(raw),
        ], block)
        ordinary_ratio = raw.stat().st_size / ordinary.stat().st_size
        block_ratio = raw.stat().st_size / block.stat().st_size
        result["xz_parallel_blocks"] = {
            "sample_bytes": raw.stat().st_size,
            "blocks_requested": 4,
            "threads": 4,
            "dictionary_mib": 16,
            "ratio_raw_over_compressed": block_ratio,
            "single_stream_256m_dictionary_ratio": ordinary_ratio,
            "ratio_loss_percent_vs_default": (1.0 - block_ratio / ordinary_ratio) * 100.0,
            "compress_seconds": block_seconds,
            "eligible_for_default": block_ratio >= ordinary_ratio * 0.99,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--shards-per-group", type=int, default=4)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = benchmark(args.source, args.scratch, args.shards_per_group, args.groups)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
