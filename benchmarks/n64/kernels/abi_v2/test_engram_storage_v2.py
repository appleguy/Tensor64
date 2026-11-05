import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST / UNCLEAN: inspect the isolated exporter's row-scale serialization."""
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as ex


class EngramStorage(unittest.TestCase):
    def test_big_endian_scale_and_reconstruction_error(self):
        row = np.linspace(-0.02, 0.02, 64, dtype=np.float32)[None, :]
        blob = ex.pack_rows_int4_fp16(row)
        self.assertEqual(len(blob), 34)
        scale = np.frombuffer(blob[32:34], dtype='>f2')[0].astype(np.float32)
        codes = np.array([((blob[i // 2] >> (4 * (i % 2))) & 15) - 8
                          for i in range(64)], dtype=np.int16)
        direct_scale = np.float32(np.max(np.abs(row)) / np.float32(7))
        direct = codes.astype(np.float32) * direct_scale
        stored = codes.astype(np.float32) * scale
        np.testing.assert_array_equal(ex.unpack_rows_int4_fp16(blob, 1)[0], stored)
        self.assertGreater(float(np.max(np.abs(stored - direct))), 0)
        self.assertLessEqual(float(np.max(np.abs(stored - direct))),
                             7 * abs(float(scale) - float(direct_scale)) + 2e-9)

    def test_zero_code_underflow_loses_small_nonzero_input(self):
        row = np.full((1, 64), 1e-10, np.float32)
        blob = ex.pack_rows_int4_fp16(row)
        self.assertEqual(blob, bytes([0x88] * 32 + [0, 0]))
        np.testing.assert_array_equal(ex.unpack_rows_int4_fp16(blob, 1),
                                      np.zeros_like(row))


if __name__ == '__main__':
    unittest.main()
