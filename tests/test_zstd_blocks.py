#!/usr/bin/env python3
"""Unit tests for Zstandard block-compressed token dataset and prefetcher."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.cloud_probe.zstd_blocks import (
    HEADER_PREFIX_FORMAT,
    HEADER_PREFIX_LEN,
    MAGIC,
    PrefetchBlockIterator,
    ZstdBlockPacker,
    ZstdBlockReader,
    ZstdDatasetAdapter,
)


class TestZstdBlocks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work_dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_and_edge_cases(self):
        # Create synthetic token data with non-aligned length to test short last block
        # Block size: 1024 tokens = 2048 bytes. Total tokens: 2500 (2 full blocks + 1 short block of 452 tokens)
        tokens = np.arange(2500, dtype=np.uint16)
        raw_path = self.work_dir / "test.bin"
        tokens.tofile(raw_path)

        t64z_path = self.work_dir / "test.t64z"
        packer = ZstdBlockPacker(block_size_bytes=2048, level=3, threads=2)
        res = packer.pack_file(raw_path, t64z_path)

        self.assertEqual(res["tokens_total"], 2500)
        self.assertEqual(res["num_blocks"], 3)
        self.assertEqual(res["raw_sha256"], hashlib.sha256(tokens.tobytes()).hexdigest())

        # Read back
        reader = ZstdBlockReader(t64z_path)
        self.assertEqual(reader.tokens_total, 2500)
        self.assertEqual(reader.num_blocks, 3)

        # 1. Full verification of all blocks
        self.assertTrue(reader.verify_all_blocks())

        # 2. Window == block boundary (exactly first block: 0..1024)
        b0 = reader.read_tokens(0, 1024)
        np.testing.assert_array_equal(b0, tokens[:1024])

        # 3. Window straddling across block boundary (e.g. 1000..1050 crosses block 0 and block 1)
        straddle = reader.read_tokens(1000, 50)
        np.testing.assert_array_equal(straddle, tokens[1000:1050])

        # 4. Window straddling across 3 blocks (e.g. 500..2200 crosses block 0, 1, 2)
        multi_straddle = reader.read_tokens(500, 1700)
        np.testing.assert_array_equal(multi_straddle, tokens[500:2200])

        # 5. Last short block read (e.g. 2048..2500)
        last_block = reader.read_tokens(2048, 452)
        np.testing.assert_array_equal(last_block, tokens[2048:2500])

        # 6. Empty request (0 tokens)
        empty = reader.read_tokens(100, 0)
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.dtype, np.uint16)

        # 7. Out-of-bounds error handling
        with self.assertRaises(IndexError):
            reader.read_tokens(2450, 100)
        with self.assertRaises(IndexError):
            reader.read_tokens(-1, 10)

        reader.close()

    def test_corrupted_block_detection(self):
        tokens = np.arange(2048, dtype=np.uint16)
        raw_path = self.work_dir / "test_corrupt.bin"
        tokens.tofile(raw_path)

        t64z_path = self.work_dir / "test_corrupt.t64z"
        packer = ZstdBlockPacker(block_size_bytes=2048, level=3, threads=2)
        packer.pack_file(raw_path, t64z_path)

        reader = ZstdBlockReader(t64z_path)
        offset = reader.blocks[0]["comp_offset"]
        reader.close()

        # Tamper with compressed block data in file
        with open(t64z_path, "r+b") as f:
            f.seek(offset + 10)
            orig_byte = f.read(1)
            f.seek(offset + 10)
            f.write(bytes([(orig_byte[0] ^ 0xFF)]))

        reader_corrupt = ZstdBlockReader(t64z_path)
        with self.assertRaises((ValueError, Exception)):
            reader_corrupt.decompress_block(0, verify=True)
        reader_corrupt.close()

    def test_adapter_slicing_parity(self):
        tokens = np.random.randint(0, 8192, size=5000, dtype=np.uint16)
        raw_path = self.work_dir / "adapter_test.bin"
        tokens.tofile(raw_path)

        t64z_path = self.work_dir / "adapter_test.t64z"
        packer = ZstdBlockPacker(block_size_bytes=2048, level=3, threads=2)
        packer.pack_file(raw_path, t64z_path)

        mm = np.memmap(raw_path, dtype=np.uint16, mode="r")
        adapter = ZstdDatasetAdapter(t64z_path)

        self.assertEqual(len(adapter), len(mm))

        # Test various slices
        test_slices = [
            slice(0, 100),
            slice(1000, 1259),  # Typical seq_len + 1 + LEFT
            slice(1020, 1050),  # Straddle block boundary at 1024
            slice(2000, 2048),  # Ends exactly at boundary
            slice(2048, 2200),  # Starts exactly at boundary
            slice(4800, 5000),  # Reaches end of dataset
        ]
        for sl in test_slices:
            np.testing.assert_array_equal(adapter[sl], mm[sl], f"Slice {sl} failed")

        # Test integer indexing
        for idx in (0, 1023, 1024, 2048, 4999):
            self.assertEqual(adapter[idx], mm[idx], f"Index {idx} failed")

        # Test np.asarray
        np.testing.assert_array_equal(np.asarray(adapter), mm)

        adapter.close()

    def test_prefetch_block_iterator(self):
        tokens = np.arange(4096, dtype=np.uint16)
        raw_path = self.work_dir / "prefetch_test.bin"
        tokens.tofile(raw_path)

        t64z_path = self.work_dir / "prefetch_test.t64z"
        packer = ZstdBlockPacker(block_size_bytes=2048, level=3, threads=2)
        packer.pack_file(raw_path, t64z_path)

        reader = ZstdBlockReader(t64z_path)
        with PrefetchBlockIterator(reader, num_threads=2, prefetch_blocks=3) as it:
            blocks = list(it)

        self.assertEqual(len(blocks), 4)
        for b_id, arr in blocks:
            expected = tokens[b_id * 1024 : (b_id + 1) * 1024]
            np.testing.assert_array_equal(arr, expected)

        reader.close()


if __name__ == "__main__":
    unittest.main()
