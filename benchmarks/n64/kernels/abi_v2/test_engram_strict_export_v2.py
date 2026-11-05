import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST-only regression for the proposed nonzero-row rejection policy."""
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import engram_strict_export_v2 as strict
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as original


class StrictRows(unittest.TestCase):
    def test_rejects_lost_nonzero_row_in_batch(self):
        rows = np.zeros((3, 64), np.float32)
        rows[1] = np.float32(0.02)
        rows[2, 7] = np.float32(-1e-10)
        self.assertEqual(original.pack_rows_int4_fp16(rows)[68:], bytes([0x88] * 32 + [0, 0]))
        with self.assertRaisesRegex(ValueError, "nonzero row"):
            strict.pack_rows_strict(rows)

    def test_valid_rows_preserve_exact_encoding_and_zero(self):
        rows = np.stack((np.zeros(64, np.float32),
                         np.linspace(-0.02, 0.02, 64, dtype=np.float32)))
        self.assertEqual(strict.pack_rows_strict(rows), original.pack_rows_int4_fp16(rows))

    def test_scale_underflow_and_dtype_fail_closed(self):
        with self.assertRaises(ValueError):
            strict.pack_rows_strict(np.full((1, 64), 1e-8, np.float32))
        with self.assertRaises(ValueError):
            strict.pack_rows_strict(np.zeros((1, 64), np.float64))


if __name__ == "__main__":
    unittest.main()
