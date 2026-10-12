#!/usr/bin/env python3
"""Synthetic read-only split collision regression fixtures."""
from __future__ import annotations
from pathlib import Path
import tempfile
import unittest
import numpy as np

from experiments.t64_quality.audit_matched_kv_token_splits import check_pair


class SplitTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.train = self.root / "train.bin"
        self.val = self.root / "val.bin"

    def test_exact_overlap_found(self):
        a = np.arange(2000, dtype=np.uint16) * 3
        b = np.arange(500, dtype=np.uint16) * 5
        b[:64] = a[20:84]
        a.tofile(self.train)
        b.tofile(self.val)
        result = check_pair(self.train, self.val, windows=4, span_tokens=64)
        self.assertGreaterEqual(result["match_count"], 1)
        self.assertEqual(result["matches"][0]["train_token_offset"], 20)
        self.assertEqual(result["matches"][0]["val_token_offset"], 0)
        self.assertGreaterEqual(result["matches"][0]["full_matching_token_count"], 64)
        self.assertFalse(any(str(x).startswith("b'") for x in result["matches"]))

    def test_disjoint_windows_not_proof(self):
        (np.arange(2000, dtype=np.uint16) + 3000).tofile(self.train)
        np.arange(500, dtype=np.uint16).tofile(self.val)
        result = check_pair(self.train, self.val, windows=4, span_tokens=64)
        self.assertEqual(result["match_count"], 0)
        self.assertIn("NOT_PROOF", result["conclusion"])

    def test_input_mutation_not_needed(self):
        np.arange(1000, dtype=np.uint16).tofile(self.train)
        (np.arange(500, dtype=np.uint16) + 2000).tofile(self.val)
        first = (self.train.read_bytes(), self.val.read_bytes())
        check_pair(self.train, self.val, windows=3)
        self.assertEqual(first, (self.train.read_bytes(), self.val.read_bytes()))

    def test_bounds_and_symlink(self):
        np.arange(200, dtype=np.uint16).tofile(self.train)
        np.arange(200, dtype=np.uint16).tofile(self.val)
        with self.assertRaises(ValueError):
            check_pair(self.train, self.val, windows=2000)
        symlink = self.root / "symlink.bin"
        symlink.symlink_to(self.val)
        with self.assertRaises(ValueError):
            check_pair(self.train, symlink)


if __name__ == "__main__":
    unittest.main()
