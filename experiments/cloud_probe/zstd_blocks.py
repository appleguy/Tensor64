#!/usr/bin/env python3
"""Zstandard block-compressed token dataset packer and prefetching reader (lever L22).

Format (.t64z):
- 4 bytes magic b"T64Z"
- 4 bytes header length (uint32 little-endian)
- JSON header (metadata, schema, raw SHA-256, per-block compressed offsets and hashes)
- Concatenated independent zstd frames (no cross-block dependencies)
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
import zlib

import numpy as np
import zstandard as zstd

MAGIC = b"T64Z"
HEADER_PREFIX_FORMAT = "<4sI"  # magic (4 bytes) + uint32 header length
HEADER_PREFIX_LEN = struct.calcsize(HEADER_PREFIX_FORMAT)
DEFAULT_BLOCK_SIZE = 2 * 1024 * 1024  # 2 MiB raw = 1,048,576 uint16 tokens
DEFAULT_LEVEL = 19
DEFAULT_THREADS = 4
DEFAULT_PREFETCH_BLOCKS = 4


def compute_sha256(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


class ZstdBlockPacker:
    """Pack raw uint16 token streams into independent zstd blocks with a JSON manifest."""

    def __init__(
        self,
        block_size_bytes: int = DEFAULT_BLOCK_SIZE,
        level: int = DEFAULT_LEVEL,
        threads: int = DEFAULT_THREADS,
    ):
        if block_size_bytes % 2 != 0:
            raise ValueError(f"block_size_bytes must be a multiple of 2 (uint16 tokens), got {block_size_bytes}")
        self.block_size_bytes = block_size_bytes
        self.block_tokens = block_size_bytes // 2
        self.level = level
        self.threads = min(threads, 8)

    def pack_file(
        self,
        input_path: Path,
        output_path: Path,
        max_tokens: Optional[int] = None,
        progress_callback=None,
    ) -> Dict[str, Any]:
        input_path = Path(input_path)
        output_path = Path(output_path)
        file_size = input_path.stat().st_size
        if file_size % 2 != 0:
            raise ValueError(f"Input file size {file_size} is not a multiple of 2 (uint16)")

        available_tokens = file_size // 2
        tokens_to_pack = available_tokens if max_tokens is None else min(available_tokens, max_tokens)
        bytes_to_pack = tokens_to_pack * 2

        blocks_meta = []
        overall_sha = hashlib.sha256()
        temp_blocks_path = output_path.with_suffix(output_path.suffix + ".payload.tmp")
        started = time.perf_counter()

        def _compress_block(chunk: bytes, b_idx: int) -> Tuple[int, bytes, int, int, str, int]:
            raw_sha = compute_sha256(chunk)
            raw_crc = zlib.crc32(chunk) & 0xFFFFFFFF
            raw_tokens = len(chunk) // 2
            cctx = zstd.ZstdCompressor(level=self.level)
            comp_chunk = cctx.compress(chunk)
            return (b_idx, comp_chunk, raw_tokens, len(chunk), raw_sha, raw_crc)

        compressed_bytes_written = 0
        tokens_processed = 0
        tokens_read = 0
        max_in_flight = max(2, self.threads * 2)
        in_flight: List[concurrent.futures.Future] = []

        with open(input_path, "rb") as fin, open(temp_blocks_path, "wb") as fpayload, \
             concurrent.futures.ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="zstd_pack") as executor:
            block_idx = 0
            while tokens_read < tokens_to_pack or in_flight:
                while len(in_flight) < max_in_flight and tokens_read < tokens_to_pack:
                    rem_bytes = (tokens_to_pack - tokens_read) * 2
                    chunk_size = min(self.block_size_bytes, rem_bytes)
                    raw_chunk = fin.read(chunk_size)
                    if not raw_chunk:
                        break
                    overall_sha.update(raw_chunk)
                    tokens_read += len(raw_chunk) // 2
                    fut = executor.submit(_compress_block, raw_chunk, block_idx)
                    in_flight.append(fut)
                    block_idx += 1

                if in_flight:
                    fut = in_flight.pop(0)
                    b_idx, comp_chunk, raw_tokens, raw_len, raw_sha, raw_crc = fut.result()
                    comp_size = len(comp_chunk)
                    blocks_meta.append({
                        "id": b_idx,
                        "comp_offset": compressed_bytes_written,
                        "comp_size": comp_size,
                        "raw_tokens": raw_tokens,
                        "raw_bytes": raw_len,
                        "raw_sha256": raw_sha,
                        "raw_crc32": raw_crc,
                    })
                    fpayload.write(comp_chunk)
                    compressed_bytes_written += comp_size
                    tokens_processed += raw_tokens
                    if progress_callback:
                        progress_callback(tokens_processed, tokens_to_pack)

        elapsed = time.perf_counter() - started
        raw_sha_hex = overall_sha.hexdigest()

        header_dict = {
            "magic": "T64Z",
            "version": 1,
            "dtype": "uint16",
            "tokens_total": tokens_processed,
            "raw_bytes_total": bytes_to_pack,
            "raw_sha256": raw_sha_hex,
            "block_size_bytes": self.block_size_bytes,
            "block_tokens": self.block_tokens,
            "codec": "zstd",
            "level": self.level,
            "threads": self.threads,
            "num_blocks": len(blocks_meta),
            "blocks": blocks_meta,
        }

        # Compute exact payload_offset iteratively so block file offsets are exact
        comp_relative_offsets = [b["comp_offset"] for b in blocks_meta]
        payload_offset = 0
        header_bytes = b""
        for _ in range(10):
            for b, rel_off in zip(blocks_meta, comp_relative_offsets):
                b["comp_offset"] = payload_offset + rel_off
            header_dict["blocks"] = blocks_meta
            header_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
            new_payload_offset = HEADER_PREFIX_LEN + len(header_bytes)
            if new_payload_offset == payload_offset:
                break
            payload_offset = new_payload_offset
        else:
            raise RuntimeError("Failed to converge header length and offsets")
        header_len = len(header_bytes)

        # Assemble final .t64z file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_out = output_path.with_suffix(output_path.suffix + ".tmp")
        with open(temp_out, "wb") as fout, open(temp_blocks_path, "rb") as fpayload:
            fout.write(struct.pack(HEADER_PREFIX_FORMAT, MAGIC, header_len))
            fout.write(header_bytes)
            # Stream payload into output
            while True:
                buf = fpayload.read(16 * 1024 * 1024)
                if not buf:
                    break
                fout.write(buf)

        if temp_blocks_path.exists():
            temp_blocks_path.unlink()
        os.replace(temp_out, output_path)

        total_file_size = output_path.stat().st_size
        comp_ratio = bytes_to_pack / max(1, total_file_size)
        compress_mb_s = (bytes_to_pack / (1024 * 1024)) / max(1e-6, elapsed)

        return {
            "output_path": str(output_path),
            "tokens_total": tokens_processed,
            "raw_bytes": bytes_to_pack,
            "compressed_file_size": total_file_size,
            "header_bytes": header_len,
            "num_blocks": len(blocks_meta),
            "block_size_bytes": self.block_size_bytes,
            "level": self.level,
            "compression_ratio": comp_ratio,
            "elapsed_seconds": elapsed,
            "compress_mb_s": compress_mb_s,
            "raw_sha256": raw_sha_hex,
        }


class ZstdBlockReader:
    """Reader for .t64z files supporting random access and cached block reads."""

    def __init__(self, path: Union[str, Path], cache_blocks: int = 16):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"File not found: {self.path}")

        self._file = open(self.path, "rb")
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._cache_capacity = max(2, cache_blocks)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

        # Read prefix
        prefix = self._file.read(HEADER_PREFIX_LEN)
        if len(prefix) < HEADER_PREFIX_LEN:
            raise ValueError(f"File too short: {self.path}")
        magic, header_len = struct.unpack(HEADER_PREFIX_FORMAT, prefix)
        if magic != MAGIC:
            raise ValueError(f"Invalid magic header: {magic} expected {MAGIC}")

        header_bytes = self._file.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"Corrupt file: expected {header_len} header bytes, got {len(header_bytes)}")

        self.header = json.loads(header_bytes.decode("utf-8"))
        self.tokens_total: int = int(self.header["tokens_total"])
        self.block_tokens: int = int(self.header["block_tokens"])
        self.block_size_bytes: int = int(self.header["block_size_bytes"])
        self.raw_sha256: str = self.header["raw_sha256"]
        self.blocks: List[Dict[str, Any]] = self.header["blocks"]
        self.num_blocks: int = len(self.blocks)
        self.dtype = np.uint16

        # Build block index lookups
        self._block_offsets = np.array([b["comp_offset"] for b in self.blocks], dtype=np.int64)
        self._block_sizes = np.array([b["comp_size"] for b in self.blocks], dtype=np.int64)
        self._block_raw_tokens = np.array([b["raw_tokens"] for b in self.blocks], dtype=np.int64)
        self._block_raw_bytes = np.array([b["raw_bytes"] for b in self.blocks], dtype=np.int64)
        self._block_token_starts = np.zeros(self.num_blocks + 1, dtype=np.int64)
        self._block_token_starts[1:] = np.cumsum(self._block_raw_tokens)

    def close(self):
        with self._lock:
            if self._file and not self._file.closed:
                self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def read_block_raw(self, block_id: int) -> bytes:
        """Read compressed frame bytes for a given block ID."""
        if not 0 <= block_id < self.num_blocks:
            raise IndexError(f"block_id {block_id} out of range [0, {self.num_blocks})")
        offset = int(self._block_offsets[block_id])
        size = int(self._block_sizes[block_id])
        with self._lock:
            self._file.seek(offset)
            data = self._file.read(size)
        if len(data) != size:
            raise IOError(f"Truncated block read: expected {size} bytes at {offset}, got {len(data)}")
        return data

    def _get_dctx(self) -> zstd.ZstdDecompressor:
        if not hasattr(self._tls, "dctx"):
            self._tls.dctx = zstd.ZstdDecompressor()
        return self._tls.dctx

    def decompress_block(self, block_id: int, verify: bool = False) -> np.ndarray:
        """Decompress block into a uint16 numpy array."""
        comp_bytes = self.read_block_raw(block_id)
        raw_bytes_len = int(self._block_raw_bytes[block_id])
        dctx = self._get_dctx()
        decomp = dctx.decompress(comp_bytes, max_output_size=raw_bytes_len)
        if len(decomp) != raw_bytes_len:
            raise IOError(f"Decompressed size mismatch for block {block_id}: expected {raw_bytes_len}, got {len(decomp)}")
        if verify:
            expected_sha = self.blocks[block_id]["raw_sha256"]
            actual_sha = compute_sha256(decomp)
            if actual_sha != expected_sha:
                raise ValueError(f"Block {block_id} corruption detected! SHA {actual_sha} != {expected_sha}")
        return np.frombuffer(decomp, dtype=np.uint16)

    def get_block(self, block_id: int, verify: bool = False) -> np.ndarray:
        """Get block with thread-safe LRU caching."""
        with self._cache_lock:
            if block_id in self._cache:
                self._cache.move_to_end(block_id)
                return self._cache[block_id]

        arr = self.decompress_block(block_id, verify=verify)

        with self._cache_lock:
            self._cache[block_id] = arr
            self._cache.move_to_end(block_id)
            if len(self._cache) > self._cache_capacity:
                self._cache.popitem(last=False)
        return arr

    def read_tokens(self, offset: int, n: int, verify: bool = False) -> np.ndarray:
        """Random-access read of n tokens starting at offset, handling block boundaries seamlessly."""
        if n == 0:
            return np.empty(0, dtype=np.uint16)
        if offset < 0 or offset + n > self.tokens_total:
            raise IndexError(f"Read range [{offset}, {offset + n}) out of bounds [0, {self.tokens_total})")

        start_block = int(np.searchsorted(self._block_token_starts[1:], offset, side="right"))
        end_token = offset + n
        end_block = int(np.searchsorted(self._block_token_starts[1:], end_token - 1, side="right"))

        if start_block == end_block:
            block_arr = self.get_block(start_block, verify=verify)
            local_start = offset - int(self._block_token_starts[start_block])
            return block_arr[local_start : local_start + n].copy()

        # Straddle across 2 or more blocks
        out = np.empty(n, dtype=np.uint16)
        out_pos = 0
        cur_token = offset

        for b_idx in range(start_block, end_block + 1):
            block_arr = self.get_block(b_idx, verify=verify)
            b_start = int(self._block_token_starts[b_idx])
            b_tokens = int(self._block_raw_tokens[b_idx])
            local_start = cur_token - b_start
            tokens_to_copy = min(end_token - cur_token, b_tokens - local_start)

            out[out_pos : out_pos + tokens_to_copy] = block_arr[local_start : local_start + tokens_to_copy]
            out_pos += tokens_to_copy
            cur_token += tokens_to_copy

        return out

    def verify_all_blocks(self) -> bool:
        """Verify SHA-256 integrity of all compressed blocks in the file."""
        overall_sha = hashlib.sha256()
        for b_idx in range(self.num_blocks):
            arr = self.decompress_block(b_idx, verify=True)
            overall_sha.update(arr.tobytes())
        actual_overall = overall_sha.hexdigest()
        if actual_overall != self.raw_sha256:
            raise ValueError(f"Overall SHA-256 mismatch: {actual_overall} != {self.raw_sha256}")
        return True


class ZstdDatasetAdapter:
    """Drop-in adapter providing numpy memmap slicing interface over ZstdBlockReader."""

    def __init__(self, reader_or_path: Union[ZstdBlockReader, str, Path], cache_blocks: int = 16):
        if isinstance(reader_or_path, ZstdBlockReader):
            self.reader = reader_or_path
        else:
            self.reader = ZstdBlockReader(reader_or_path, cache_blocks=cache_blocks)
        self.tokens_total = self.reader.tokens_total
        self.dtype = np.uint16
        self.shape = (self.tokens_total,)
        self.nbytes = self.tokens_total * 2

    def __len__(self) -> int:
        return self.tokens_total

    def __array__(self, dtype=None) -> np.ndarray:
        arr = self.reader.read_tokens(0, self.tokens_total)
        if dtype is not None and arr.dtype != dtype:
            return arr.astype(dtype)
        return arr

    def __getitem__(self, key: Union[int, slice]) -> Union[int, np.ndarray]:
        if isinstance(key, slice):
            start = 0 if key.start is None else key.start
            stop = self.tokens_total if key.stop is None else key.stop
            if start < 0:
                start = max(0, self.tokens_total + start)
            if stop < 0:
                stop = max(0, self.tokens_total + stop)
            start = min(start, self.tokens_total)
            stop = min(max(start, stop), self.tokens_total)
            n = stop - start
            arr = self.reader.read_tokens(start, n)
            if key.step is not None and key.step != 1:
                return arr[::key.step]
            return arr
        elif isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx = self.tokens_total + idx
            if not 0 <= idx < self.tokens_total:
                raise IndexError(f"Index {idx} out of bounds for token dataset of size {self.tokens_total}")
            return int(self.reader.read_tokens(idx, 1)[0])
        else:
            raise TypeError(f"Unsupported index type: {type(key)}")

    def close(self):
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class PrefetchBlockIterator:
    """Sequential or block-shuffled iterator that pre-decodes upcoming blocks in the background."""

    def __init__(
        self,
        reader: ZstdBlockReader,
        block_sequence: Optional[Sequence[int]] = None,
        num_threads: int = 2,
        prefetch_blocks: int = DEFAULT_PREFETCH_BLOCKS,
    ):
        self.reader = reader
        self.block_sequence = list(range(reader.num_blocks)) if block_sequence is None else list(block_sequence)
        self.num_threads = max(1, num_threads)
        self.prefetch_capacity = max(2, prefetch_blocks)

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.num_threads,
            thread_name_prefix="zstd_prefetch",
        )
        self._future_ring: OrderedDict[int, concurrent.futures.Future] = OrderedDict()
        self._ring_lock = threading.Lock()
        self._seq_idx = 0
        self._closed = False

        # Prime the prefetch ring
        self._prime()

    def _prime(self):
        with self._ring_lock:
            while len(self._future_ring) < self.prefetch_capacity and self._seq_idx < len(self.block_sequence):
                b_id = self.block_sequence[self._seq_idx]
                future = self._executor.submit(self.reader.decompress_block, b_id)
                self._future_ring[b_id] = future
                self._seq_idx += 1

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        return self

    def __next__(self) -> Tuple[int, np.ndarray]:
        if self._closed:
            raise StopIteration

        with self._ring_lock:
            if not self._future_ring:
                raise StopIteration
            b_id, future = self._future_ring.popitem(last=False)

            # Advance prefetch ring
            if self._seq_idx < len(self.block_sequence):
                next_bid = self.block_sequence[self._seq_idx]
                next_fut = self._executor.submit(self.reader.decompress_block, next_bid)
                self._future_ring[next_bid] = next_fut
                self._seq_idx += 1

        arr = future.result()
        return b_id, arr

    def close(self):
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def open_dataset(path: Union[str, Path], data_format: str = "auto", cache_blocks: int = 16):
    """Open dataset using memmap for raw .bin files or ZstdDatasetAdapter for .t64z files."""
    path = Path(path)
    if data_format == "zstd-blocks" or (data_format == "auto" and path.suffix == ".t64z"):
        return ZstdDatasetAdapter(path, cache_blocks=cache_blocks)
    elif data_format == "raw" or (data_format == "auto" and path.suffix == ".bin"):
        return np.memmap(path, dtype=np.uint16, mode="r")
    else:
        raise ValueError(f"Unsupported data format '{data_format}' for file {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    # pack
    p_pack = sub.add_parser("pack", help="Compress raw uint16 binary file to .t64z")
    p_pack.add_argument("input", type=Path, help="Input .bin file")
    p_pack.add_argument("output", type=Path, help="Output .t64z file")
    p_pack.add_argument("--block-size-mb", type=float, default=2.0, help="Block size in MiB (default: 2.0)")
    p_pack.add_argument("--level", type=int, default=DEFAULT_LEVEL, help="Zstd compression level (default: 19)")
    p_pack.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="Compression threads (default: 4)")
    p_pack.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens to pack")

    # info
    p_info = sub.add_parser("info", help="Display header metadata of a .t64z file")
    p_info.add_argument("path", type=Path, help="Path to .t64z file")

    # verify
    p_ver = sub.add_parser("verify", help="Verify integrity of all blocks in a .t64z file")
    p_ver.add_argument("path", type=Path, help="Path to .t64z file")

    # unpack
    p_unp = sub.add_parser("unpack", help="Decompress .t64z back to raw uint16 binary")
    p_unp.add_argument("input", type=Path, help="Input .t64z file")
    p_unp.add_argument("output", type=Path, help="Output .bin file")

    args = ap.parse_args()

    if args.cmd == "pack":
        block_size_bytes = int(args.block_size_mb * 1024 * 1024)
        packer = ZstdBlockPacker(block_size_bytes=block_size_bytes, level=args.level, threads=args.threads)
        print(f"Packing {args.input} -> {args.output} (block={args.block_size_mb:.2f} MiB, level={args.level}, threads={args.threads})...")
        res = packer.pack_file(args.input, args.output, max_tokens=args.max_tokens)
        print(f"Pack complete: {res['tokens_total']:,} tokens, ratio {res['compression_ratio']:.3f}x, {res['compress_mb_s']:.1f} MB/s")
        print(f"File size: {res['compressed_file_size']:,} B (raw {res['raw_bytes']:,} B), SHA: {res['raw_sha256']}")

    elif args.cmd == "info":
        reader = ZstdBlockReader(args.path)
        print(f"File: {args.path}")
        print(f"Magic: {reader.header['magic']} v{reader.header['version']}")
        print(f"Tokens: {reader.tokens_total:,} ({reader.header['raw_bytes_total']:,} raw bytes)")
        print(f"Blocks: {reader.num_blocks} (block_tokens={reader.block_tokens:,}, block_bytes={reader.block_size_bytes:,})")
        print(f"Codec: {reader.header['codec']} level {reader.header['level']}")
        print(f"Raw SHA-256: {reader.raw_sha256}")
        file_size = args.path.stat().st_size
        print(f"Compressed size: {file_size:,} bytes (ratio: {reader.header['raw_bytes_total'] / file_size:.3f}x)")
        reader.close()

    elif args.cmd == "verify":
        reader = ZstdBlockReader(args.path)
        print(f"Verifying {reader.num_blocks} blocks in {args.path}...")
        t0 = time.perf_counter()
        reader.verify_all_blocks()
        elapsed = time.perf_counter() - t0
        print(f"Verification OK: {reader.tokens_total:,} tokens in {elapsed:.2f} s")
        reader.close()

    elif args.cmd == "unpack":
        reader = ZstdBlockReader(args.input)
        print(f"Unpacking {args.input} -> {args.output}...")
        t0 = time.perf_counter()
        with open(args.output, "wb") as fout:
            for b_idx in range(reader.num_blocks):
                arr = reader.decompress_block(b_idx, verify=True)
                fout.write(arr.tobytes())
        elapsed = time.perf_counter() - t0
        print(f"Unpack complete in {elapsed:.2f} s ({reader.header['raw_bytes_total'] / (1024*1024*elapsed):.1f} MB/s)")
        reader.close()


if __name__ == "__main__":
    main()
