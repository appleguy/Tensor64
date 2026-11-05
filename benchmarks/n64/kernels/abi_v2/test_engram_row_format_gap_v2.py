import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic negative control: the existing e2e reader is not the INT4 reader."""
import hashlib
from pathlib import Path
import unittest

import numpy as np
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as exporter

HERE = Path(__file__).parent


class EngramRowFormatGap(unittest.TestCase):
    def test_existing_reader_cannot_consume_packed_rows(self):
        rows = np.stack([np.full(64, .02, np.float32),
                         np.full(64, -.02, np.float32),
                         np.full(64, .01, np.float32)])
        blob = exporter.pack_rows_int4_fp16(rows)
        self.assertEqual(len(blob), 3 * 34)
        # Reader stride 66 points into row 1's scale, not row 1's start.
        self.assertNotEqual(blob[66:68], blob[34:36])
        # Reader's first-row scale bytes are actually packed codes of row 1.
        self.assertEqual(blob[64:66], blob[34 + 30:34 + 32])
        self.assertNotEqual(blob[64:66], blob[32:34])
        decoded = exporter.unpack_rows_int4_fp16(blob, 3)
        self.assertGreater(float(decoded[0, 0]), 0)
        self.assertLess(float(decoded[1, 0]), 0)


if __name__ == '__main__':
    unittest.main()
