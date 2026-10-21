#!/usr/bin/env python3
"""Measure sequential, random, and sampler-shaped reads on mapped drives.

Only Python's standard library and NumPy are required. Paths are opened
read-only; this program never changes cache state or writes beside its inputs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np

if __package__:
    from .prefetch_common import (
        DEFAULT_SEED, DEFAULT_SEQ_LEN, build_sampler, iter_doc_reads,
        sampler_source_sha256, touch_window,
    )
else:
    from prefetch_common import (
        DEFAULT_SEED, DEFAULT_SEQ_LEN, build_sampler, iter_doc_reads,
        sampler_source_sha256, touch_window,
    )


BLOCK_BYTES = 8 << 20
RANDOM_SIZES = (("2.6KiB", 2662), ("64KiB", 64 << 10), ("1MiB", 1 << 20))


def _assignment(value: str, kind: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"{kind} must be LABEL=VALUE")
    label, payload = value.split("=", 1)
    if not label or not payload:
        raise argparse.ArgumentTypeError(f"{kind} must be LABEL=VALUE")
    return label, payload


def _replay_assignment(value: str) -> tuple[str, Path, Path]:
    label, payload = _assignment(value, "--replay")
    root, separator, view = payload.partition(",")
    if not separator or not root or not view:
        raise argparse.ArgumentTypeError("--replay must be LABEL=ROOT,VIEW")
    return label, Path(root), Path(view)


def _sequential_case(path: Path, file_size: int, threads: int,
                     requested_mib: int) -> dict:
    if threads < 1 or threads > 8:
        raise ValueError("sequential thread counts must be between 1 and 8")
    total_bytes = min(file_size, requested_mib << 20)
    if total_bytes < threads * BLOCK_BYTES:
        raise ValueError(
            f"{path} has fewer than {threads} complete 8 MiB reads for this case"
        )

    def read_partition(index: int) -> tuple[int, int]:
        start = (total_bytes * index) // threads
        end = (total_bytes * (index + 1)) // threads
        read_bytes = 0
        edge_checksum = 0
        with path.open("rb", buffering=0) as stream:
            stream.seek(start)
            while start + read_bytes < end:
                want = min(BLOCK_BYTES, end - start - read_bytes)
                block = stream.read(want)
                if len(block) != want:
                    raise IOError(f"short sequential read from {path}")
                read_bytes += len(block)
                edge_checksum ^= int.from_bytes(block[:8], "little")
                edge_checksum ^= int.from_bytes(block[-8:], "little")
        return read_bytes, edge_checksum

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        parts = list(pool.map(read_partition, range(threads)))
    seconds = time.perf_counter() - started
    byte_count = sum(part[0] for part in parts)
    return {
        "threads": threads,
        "block_bytes": BLOCK_BYTES,
        "bytes": byte_count,
        "seconds": seconds,
        "mib_per_second": (byte_count / (1 << 20) / seconds) if seconds else None,
        "edge_checksum": int(np.bitwise_xor.reduce([part[1] for part in parts])),
    }


def _random_case(path: Path, file_size: int, byte_count: int,
                 operations: int, seed: int) -> dict:
    if file_size < byte_count:
        raise ValueError(f"{path} is too small for a {byte_count}-byte random read")
    rng = random.Random(seed)
    latencies = np.empty(operations, dtype=np.float64)
    edge_checksum = 0
    with path.open("rb", buffering=0) as stream:
        for index in range(operations):
            max_offset = file_size - byte_count
            offset = 2 * rng.randrange(0, max_offset // 2 + 1)
            started = time.perf_counter_ns()
            stream.seek(offset)
            block = stream.read(byte_count)
            ended = time.perf_counter_ns()
            if len(block) != byte_count:
                raise IOError(f"short random read from {path} at byte {offset}")
            latencies[index] = (ended - started) / 1000.0
            edge_checksum ^= int.from_bytes(block[:8], "little")
            edge_checksum ^= int.from_bytes(block[-8:], "little")
    elapsed_seconds = float(np.sum(latencies) / 1_000_000.0)
    percentiles = np.percentile(latencies, [50, 95, 99])
    return {
        "read_bytes": byte_count,
        "operations": operations,
        "p50_us": float(percentiles[0]),
        "p95_us": float(percentiles[1]),
        "p99_us": float(percentiles[2]),
        "iops": (operations / elapsed_seconds) if elapsed_seconds else None,
        "mib_per_second": (
            operations * byte_count / (1 << 20) / elapsed_seconds
            if elapsed_seconds else None
        ),
        "edge_checksum": edge_checksum,
    }


def _probe_file(label: str, raw_path: str, *, sequential_mib: int,
                thread_counts: list[int], operations: int, seed: int) -> dict:
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {path}")
    file_size = path.stat().st_size
    if file_size <= 0:
        raise ValueError(f"input file is empty: {path}")
    sequential = [
        _sequential_case(path, file_size, threads, sequential_mib)
        for threads in thread_counts
    ]
    random_cases = {}
    for index, (name, size) in enumerate(RANDOM_SIZES):
        random_cases[name] = _random_case(
            path, file_size, size, operations, seed + index
        )
    return {
        "label": label,
        "path": str(path),
        "size_bytes": file_size,
        "sequential": sequential,
        "random": random_cases,
    }


def _probe_replay(label: str, root: Path, view: Path, *, reads: int,
                  seed: int, seq_len: int, batch_size: int,
                  start_read: int) -> dict:
    setup_started = time.perf_counter()
    sampler = build_sampler(root, view, seed=seed, seq_len=seq_len)
    setup_seconds = time.perf_counter() - setup_started
    data = sampler.tokens["general"]
    token_count = 0
    payload_bytes = 0
    checksum = 0
    started = time.perf_counter()
    for selected in iter_doc_reads(
        sampler, reads, seed=seed, seq_len=seq_len,
        start=start_read, batch_size=batch_size,
    ):
        checksum = (checksum + touch_window(data, selected)) & 0xFFFFFFFFFFFFFFFF
        token_count += selected.token_count
        payload_bytes += selected.byte_length
    elapsed = time.perf_counter() - started
    return {
        "label": label,
        "root": str(root),
        "view": str(view),
        "seed": seed,
        "seq_len": seq_len,
        "sampler_batch_size": batch_size,
        "start_read": start_read,
        "setup_seconds": setup_seconds,
        "documents": reads,
        "tokens": token_count,
        "payload_bytes": payload_bytes,
        "seconds": elapsed,
        "tokens_per_second": (token_count / elapsed) if elapsed else None,
        "effective_mib_per_second": (
            payload_bytes / (1 << 20) / elapsed if elapsed else None
        ),
        "mean_kib_per_read": payload_bytes / max(1, reads) / 1024,
        "token_checksum": checksum,
        "sampler_source_sha256": sampler_source_sha256(),
    }


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", dest="files", action="append", required=True,
        help="read-only probe input as LABEL=PATH; repeat for each mapped/local file",
    )
    parser.add_argument(
        "--replay", dest="replays", action="append", default=[],
        help="sampler replay as LABEL=ROOT,VIEW; repeat to compare roots",
    )
    parser.add_argument("--output", type=Path, help="write an atomic JSON result")
    parser.add_argument("--sequential-mib", type=int, default=256,
                        help="bytes read per sequential case, split across threads")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8],
                        help="sequential reader counts (default: 1 4 8)")
    parser.add_argument("--ops-per-size", type=int, default=1000,
                        help="random reads at each of 2.6 KiB, 64 KiB, and 1 MiB")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--replay-reads", type=int, default=100_000)
    parser.add_argument("--replay-start-read", type=int, default=0)
    parser.add_argument("--replay-seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--replay-batch-size", type=int, default=1,
                        help="sampler batch grouping for the deterministic RNG stream")
    args = parser.parse_args(argv)

    if args.sequential_mib < 8 or args.ops_per_size < 1:
        parser.error("--sequential-mib must be >= 8 and --ops-per-size must be positive")
    if len(set(args.threads)) != len(args.threads) or any(n < 1 or n > 8 for n in args.threads):
        parser.error("--threads must contain distinct values from 1 through 8")
    if args.replay_reads < 1 or args.replay_start_read < 0 or args.replay_batch_size < 1:
        parser.error("invalid replay read count, start, or batch size")

    files = [_assignment(value, "--file") for value in args.files]
    replays = [_replay_assignment(value) for value in args.replays]
    file_labels = [label for label, _ in files]
    replay_labels = [label for label, _, _ in replays]
    if (len(file_labels) != len(set(file_labels)) or
            len(replay_labels) != len(set(replay_labels))):
        parser.error("labels must be unique within --file and within --replay")

    result = {
        "schema": "t64_n_drive_probe_v1",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "cache_state": "as-found; OS page cache is not flushed by this probe",
        "settings": {
            "sequential_mib_per_case": args.sequential_mib,
            "threads": args.threads,
            "sequential_block_bytes": BLOCK_BYTES,
            "random_operations_per_size": args.ops_per_size,
            "random_sizes_bytes": {name: size for name, size in RANDOM_SIZES},
            "seed": args.seed,
        },
        "files": [],
        "sampler_replays": [],
    }
    for label, raw_path in files:
        result["files"].append(_probe_file(
            label, raw_path, sequential_mib=args.sequential_mib,
            thread_counts=args.threads, operations=args.ops_per_size,
            seed=args.seed,
        ))
    for label, root, view in replays:
        result["sampler_replays"].append(_probe_replay(
            label, root, view, reads=args.replay_reads, seed=args.seed,
            seq_len=args.replay_seq_len, batch_size=args.replay_batch_size,
            start_read=args.replay_start_read,
        ))

    if args.output:
        _write_result(args.output, result)
        result["output"] = str(args.output)
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
