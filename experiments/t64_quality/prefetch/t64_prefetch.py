#!/usr/bin/env python3
"""Warm, stage, or asynchronously read ahead Tensor64 document windows.

The helper is standalone: it does not modify or attach to a training process.
On Windows it lowers its own process priority to BelowNormal before file I/O.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

if __package__:
    from .prefetch_common import (
        DEFAULT_SEED, DEFAULT_SEQ_LEN, build_sampler, iter_doc_reads, touch_window,
    )
else:
    from prefetch_common import (
        DEFAULT_SEED, DEFAULT_SEQ_LEN, build_sampler, iter_doc_reads, touch_window,
    )


CHUNK_BYTES = 8 << 20
MIB = 1 << 20


def lower_windows_priority() -> None:
    if os.name != "nt":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel32.SetPriorityClass.restype = ctypes.c_int
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000):
        raise ctypes.WinError(ctypes.get_last_error())


def _progress(label: str, done: int, total: int, started: float,
              rate_done: int | None = None) -> None:
    width = 24
    fraction = min(1.0, done / total) if total else 1.0
    bars = int(width * fraction)
    elapsed = max(1e-9, time.perf_counter() - started)
    rate = (done if rate_done is None else rate_done) / 1_000_000.0 / elapsed
    line = f"\r{label[:28]:28s} [{'#' * bars}{'.' * (width - bars)}] "
    if total < MIB:
        line += f"{done:,}/{total:,} B {rate:,.1f} MB/s"
    else:
        line += f"{done / MIB:,.0f}/{total / MIB:,.0f} MiB {rate:,.1f} MB/s"
    print(line, end="", file=sys.stderr, flush=True)
    if done >= total:
        print(file=sys.stderr, flush=True)


def warm_files(root: Path, view: Path) -> dict:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"invalid root directory: {root}")
    if view.is_symlink() or not view.is_dir():
        raise ValueError(f"invalid view directory: {view}")
    general_bin = root / "general.bin"
    if general_bin.is_symlink() or not general_bin.is_file():
        raise FileNotFoundError(f"general.bin is missing or not a regular file: {general_bin}")
    candidates = [general_bin]
    candidates.extend(root.rglob("*.npy"))
    candidates.extend(view.rglob("*.npy"))
    files = []
    seen = set()
    for path in candidates:
        if path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        files.append(path)
    if not files:
        raise FileNotFoundError(f"general.bin or NumPy index files missing under {root}")
    total_bytes = sum(path.stat().st_size for path in files)
    started = time.perf_counter()
    done = 0
    for path in files:
        with path.open("rb", buffering=0) as stream:
            while True:
                block = stream.read(CHUNK_BYTES)
                if not block:
                    break
                done += len(block)
                _progress(path.name, done, total_bytes, started)
    elapsed = time.perf_counter() - started
    return {
        "mode": "warm",
        "root": str(root),
        "view": str(view),
        "files": [{"path": str(path), "size_bytes": path.stat().st_size} for path in files],
        "bytes": done,
        "seconds": elapsed,
        "mib_per_second": done / MIB / elapsed if elapsed else None,
    }


def _hash_stream(stream, byte_limit: int | None = None) -> tuple[hashlib._Hash, int]:
    digest = hashlib.sha256()
    total = 0
    while byte_limit is None or total < byte_limit:
        want = CHUNK_BYTES if byte_limit is None else min(CHUNK_BYTES, byte_limit - total)
        if want <= 0:
            break
        block = stream.read(want)
        if not block:
            break
        digest.update(block)
        total += len(block)
    return digest, total


def _hash_path(path: Path, byte_limit: int | None = None) -> tuple[str, int]:
    with path.open("rb", buffering=0) as stream:
        digest, total = _hash_stream(stream, byte_limit)
    return digest.hexdigest(), total


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _stage_one(source: Path, root: Path, cache: Path, max_mbps: float,
               copied_before: int, started: float) -> tuple[dict, int]:
    relative = source.relative_to(root)
    target = cache / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    receipt_path = target.with_name(target.name + ".t64-prefetch.json")
    source_before = source.stat()
    source_size = source_before.st_size

    if target.is_file() and receipt_path.is_file():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception:
            receipt = {}
        if (receipt.get("source_size_bytes") == source_size and
                receipt.get("source_mtime_ns") == source_before.st_mtime_ns and
                target.stat().st_size == source_size):
            target_sha, target_bytes = _hash_path(target)
            if (target_bytes == source_size and
                    target_sha == receipt.get("sha256")):
                return ({"source": str(source), "target": str(target),
                         "size_bytes": source_size, "sha256": target_sha,
                         "resumed": False, "skipped": True}, copied_before)

    prefix_size = part.stat().st_size if part.exists() else 0
    prefix_digest = None
    if prefix_size > source_size:
        part.unlink()
        prefix_size = 0
    if prefix_size:
        with source.open("rb", buffering=0) as source_stream:
            prefix_digest, source_read = _hash_stream(source_stream, prefix_size)
        part_prefix, part_read = _hash_path(part)
        if (source_read != prefix_size or part_read != prefix_size or
                prefix_digest.hexdigest() != part_prefix):
            part.unlink()
            prefix_size = 0

    digest = hashlib.sha256()
    if prefix_size:
        digest = prefix_digest

    copied_this_run = 0
    with source.open("rb", buffering=0) as source_stream:
        source_stream.seek(prefix_size)
        mode = "ab" if prefix_size else "wb"
        with part.open(mode, buffering=0) as target_stream:
            while True:
                block = source_stream.read(CHUNK_BYTES)
                if not block:
                    break
                target_stream.write(block)
                digest.update(block)
                copied_this_run += len(block)
                copied_total = copied_before + copied_this_run
                expected_seconds = copied_total / (max_mbps * 1_000_000.0)
                elapsed = time.perf_counter() - started
                if expected_seconds > elapsed:
                    time.sleep(expected_seconds - elapsed)
                _progress(source.name, prefix_size + copied_this_run, source_size,
                          started, rate_done=copied_before + copied_this_run)
            target_stream.flush()
            os.fsync(target_stream.fileno())

    source_after = source.stat()
    if (source_after.st_size != source_before.st_size or
            source_after.st_mtime_ns != source_before.st_mtime_ns):
        raise RuntimeError(f"source changed while staging: {source}")
    if part.stat().st_size != source_size:
        raise IOError(f"incomplete staged copy for {source}: {part.stat().st_size}/{source_size}")
    source_sha = digest.hexdigest()
    target_sha, target_bytes = _hash_path(part)
    if target_bytes != source_size or target_sha != source_sha:
        raise IOError(f"checksum mismatch while staging {source} -> {part}")
    os.replace(part, target)
    receipt = {
        "schema": "t64-prefetch-stage-receipt-v1",
        "source": str(source),
        "source_size_bytes": source_size,
        "source_mtime_ns": source_before.st_mtime_ns,
        "sha256": source_sha,
        "target": str(target),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(receipt_path, receipt)
    return ({"source": str(source), "target": str(target),
             "size_bytes": source_size, "sha256": source_sha,
             "resumed": bool(prefix_size), "skipped": False},
            copied_before + copied_this_run)


def stage_files(root: Path, cache: Path, patterns: list[str], max_mbps: float) -> dict:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"invalid root directory: {root}")
    if max_mbps <= 0:
        raise ValueError("--max-mbps must be positive")
    root_resolved = root.resolve()
    cache_resolved = cache.resolve()
    try:
        cache_resolved.relative_to(root_resolved)
    except ValueError:
        pass
    else:
        raise ValueError("cache directory must be outside the source root")

    selected = {}
    for pattern in patterns:
        matches = [path for path in root.glob(pattern) if path.is_file() and not path.is_symlink()]
        if not matches:
            raise FileNotFoundError(f"no regular files match {pattern!r} under {root}")
        for path in matches:
            if path.resolve().is_relative_to(root_resolved):
                selected[path.relative_to(root)] = path
    files = [selected[key] for key in sorted(selected)]
    if not files:
        raise ValueError("no stageable files selected")
    cache.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    copied = 0
    results = []
    for source in files:
        record, copied = _stage_one(source, root, cache, max_mbps, copied, started)
        results.append(record)
    elapsed = time.perf_counter() - started
    return {
        "mode": "stage",
        "root": str(root),
        "cache": str(cache),
        "max_mbps": max_mbps,
        "files": results,
        "copied_bytes_this_run": copied,
        "seconds": elapsed,
        "average_copied_mib_per_second": copied / MIB / elapsed if elapsed else None,
    }


def readahead(root: Path, view: Path, *, seed: int, start_step: int, steps: int,
              batch_size: int, seq_len: int, lookahead_docs: int) -> dict:
    if steps < 1 or start_step < 0 or batch_size < 1 or lookahead_docs < 1:
        raise ValueError("steps, lookahead, batch size, or start step is invalid")
    sampler = build_sampler(root, view, seed=seed, seq_len=seq_len)
    token_map = sampler.tokens["general"]
    start_read = start_step * batch_size
    requested = steps * batch_size
    reads = iter_doc_reads(
        sampler, requested, seed=seed, seq_len=seq_len,
        start=start_read, batch_size=batch_size,
    )
    pending = deque()
    checksum = 0
    bytes_touched = 0
    docs_touched = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="t64-read-ahead") as pool:
        for selected in reads:
            pending.append((selected, pool.submit(touch_window, token_map, selected)))
            if len(pending) >= lookahead_docs:
                current, future = pending.popleft()
                checksum = (checksum + future.result()) & 0xFFFFFFFFFFFFFFFF
                bytes_touched += current.byte_length
                docs_touched += 1
        while pending:
            current, future = pending.popleft()
            checksum = (checksum + future.result()) & 0xFFFFFFFFFFFFFFFF
            bytes_touched += current.byte_length
            docs_touched += 1
            if docs_touched % max(1, lookahead_docs) == 0:
                fraction = min(1.0, docs_touched / requested)
                bars = int(24 * fraction)
                rate = docs_touched / max(1e-9, time.perf_counter() - started)
                line = (f"\rsampler read-ahead           [{'#' * bars}{'.' * (24 - bars)}] "
                        f"{docs_touched:,}/{requested:,} docs {rate:,.0f} docs/s")
                print(line, end="", file=sys.stderr, flush=True)
        if docs_touched:
            print(file=sys.stderr, flush=True)
    elapsed = time.perf_counter() - started
    return {
        "mode": "read-ahead",
        "root": str(root),
        "view": str(view),
        "seed": seed,
        "start_step": start_step,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "lookahead_docs": lookahead_docs,
        "documents_touched": docs_touched,
        "bytes_touched": bytes_touched,
        "seconds": elapsed,
        "documents_per_second": docs_touched / elapsed if elapsed else None,
        "mib_per_second": bytes_touched / MIB / elapsed if elapsed else None,
        "token_checksum": checksum,
        "behavior": "deterministic continuous sampler order; bounded background worker warms OS page cache",
    }


def _write_result(path: Path | None, result: dict) -> None:
    if path is None:
        print(json.dumps(result, indent=2))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, result)
    result["output"] = str(path)
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    warm_parser = subparsers.add_parser("warm", help="sequentially warm general.bin and root/view .npy files")
    warm_parser.add_argument("--root", type=Path, required=True)
    warm_parser.add_argument("--view", type=Path, required=True, help="view directory")
    warm_parser.add_argument("--output", type=Path)

    stage_parser = subparsers.add_parser("stage", help="copy selected root files to a local cache")
    stage_parser.add_argument("--root", type=Path, required=True)
    stage_parser.add_argument("--cache-dir", type=Path, required=True)
    stage_parser.add_argument("--include", action="append", required=True,
                              help="root-relative glob; repeat to select files")
    stage_parser.add_argument("--max-mbps", type=float, default=200.0,
                              help="maximum decimal MB/s for copy traffic (default: 200)")
    stage_parser.add_argument("--output", type=Path)

    ahead_parser = subparsers.add_parser("read-ahead", help="warm deterministic sampler windows in a background thread")
    ahead_parser.add_argument("--root", type=Path, required=True)
    ahead_parser.add_argument("--view", type=Path, required=True)
    ahead_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ahead_parser.add_argument("--start-step", type=int, default=0)
    ahead_parser.add_argument("--steps", type=int, required=True)
    ahead_parser.add_argument("--batch-size", type=int, default=1)
    ahead_parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    ahead_parser.add_argument("--lookahead-docs", type=int, default=16)
    ahead_parser.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    lower_windows_priority()
    if args.mode == "warm":
        result = warm_files(args.root, args.view)
    elif args.mode == "stage":
        result = stage_files(args.root, args.cache_dir, args.include, args.max_mbps)
    else:
        result = readahead(
            args.root, args.view, seed=args.seed, start_step=args.start_step,
            steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
            lookahead_docs=args.lookahead_docs,
        )
    result["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["platform"] = platform.platform()
    _write_result(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
