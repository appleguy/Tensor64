import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST sampled byte-level differential test, including partial groups."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import projection_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2.test_projection_width_candidate_v2 import Width
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

class ProjectionScalar(Width):
    def test_seeded_projection(self):
        rng = np.random.default_rng(340)
        for rows in (8, 16, 24):
            for cols in (4, 60, 64, 68, 124, 128, 132):
                for _ in range(4):
                    codes = rng.integers(0, 256, rows * cols // 2, dtype=np.uint8)
                    raw_scales = rng.integers(0, 32768, ((cols + 63)//64)*(rows//8), dtype=np.uint16)
                    scales = np.frombuffer(raw_scales.astype('>u2').tobytes(), dtype=np.uint8)
                    act = rng.integers(-32768, 32768, cols, dtype=np.int16)
                    sums = np.zeros((cols + 63)//64, dtype=np.int32)
                    m = k.Mat(rows, cols, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
                    q = k.Quant(k.ptr(act, C.c_int16), k.ptr(sums, C.c_int32), 1., cols)
                    out = np.zeros(rows, dtype=np.int32)
                    scratch = np.zeros(rows, dtype=np.int32)
                    expected = scalar.scores(rows, cols, bytes(codes), bytes(scales), act)
                    status = self.f(C.byref(m), C.byref(q), k.ptr(out, C.c_int32), k.ptr(scratch, C.c_int32), rows)
                    self.assertEqual(status, 0, (rows, cols))
                    self.assertEqual(out.tolist(), expected, (rows, cols))

    def test_invalid_storage_and_scale(self):
        with self.assertRaises(ValueError):
            scalar.scores(8, 68, bytes(271), bytes(4), [0]*68)
        with self.assertRaises(ValueError):
            scalar.scores(8, 4, bytes(16), bytes([128, 0]), [0]*4)

if __name__ == '__main__':
    unittest.main()
