"""Lossless 27,648-byte Q4 bands: the packer, and the read order that names them."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tinybrain_packed_kernels"))
import q4_tight as qt


def tiles(rng, n, fill=None):
    raw = rng.integers(0, 256, (n, qt.WIDE), np.uint8)
    raw[:, qt.CODES:qt.TIGHT] &= 63
    if fill is not None:
        raw[:, qt.TIGHT:] = fill
        raw[:, qt.CODES:qt.TIGHT] = fill & 63
    return raw.tobytes()


class TightBands(unittest.TestCase):
    def test_no_loss(self):
        rng = np.random.default_rng(1)
        for fill in (None, 0, 255, 128, 127):
            raw = tiles(rng, 48, fill)
            packed = qt.pack(raw)
            self.assertEqual(len(packed), 48 * 1152)
            self.assertEqual(qt.unpack(packed), raw)

    def test_a_wide_number_is_refused(self):
        raw = bytearray(tiles(np.random.default_rng(2), 1))
        raw[qt.CODES + 3] = 64
        with self.assertRaises(ValueError):
            qt.pack(bytes(raw))

    def test_the_program_fits_its_page(self):
        for name in ("q4_tight_words.inc", "q4_band_words.inc", "q4_band5_words.inc", "q4_band2_words.inc"):
            words = (HERE.parent / "tinybrain_packed_kernels" / name).read_text()
            self.assertLessEqual(4 * words.count("0x"), 4096)
            self.assertEqual(words.count("0x") % 2, 0)


if __name__ == "__main__":
    unittest.main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
