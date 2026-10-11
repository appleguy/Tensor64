#!/usr/bin/env python3
"""Content-addressed Q1 build-ID regression tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from derive_q1_rom_build_id import derive


class Q1ROMBuildIdTests(unittest.TestCase):
    def test_pack_and_flags_are_bound_and_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack.bin"
            pack.write_bytes(b"model-v1")
            one = derive(pack, ("prompt=0", "headless=1"))
            self.assertRegex(one, r"^t64rom1:[0-9a-f]{24}$")
            self.assertEqual(one, derive(pack, ("prompt=0", "headless=1")))
            self.assertNotEqual(one, derive(pack, ("prompt=1", "headless=1")))
            pack.write_bytes(b"model-v2")
            self.assertNotEqual(one, derive(pack, ("prompt=0", "headless=1")))

    def test_missing_pack_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                derive(Path(d) / "missing", ())


if __name__ == "__main__":
    unittest.main()
