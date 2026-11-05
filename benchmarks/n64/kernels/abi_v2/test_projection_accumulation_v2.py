import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST candidate: wide accumulation, cancellation, and final range check."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import projection_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k
from benchmarks.n64.kernels.abi_v2.test_projection_width_candidate_v2 import Width


class Accumulation(Width):
    def test_wide_cancellation_and_final_overflow(self):
        rows, cols = 8, 384
        codes = np.zeros(rows * cols // 2, dtype=np.uint8)  # each weight -8
        scales = np.tile(np.array([0x7f, 0xff], dtype=np.uint8), 6)
        acts = np.full(cols, -32767, dtype=np.int16)
        sums = np.zeros(6, dtype=np.int32)
        m = k.Mat(rows, cols, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 1., cols)
        out = np.full(rows, 12345, dtype=np.int32)
        scratch = np.zeros(rows, dtype=np.int32)
        args = (C.byref(m), C.byref(q), k.ptr(out, C.c_int32), k.ptr(scratch, C.c_int32), rows)
        with self.assertRaises(OverflowError):
            scalar.scores(rows, cols, bytes(codes), bytes(scales), acts)
        self.assertNotEqual(self.f(*args), 0)
        self.assertTrue(np.all(out == 12345))

        # Three positive groups exceed INT32_MAX before three cancel them.
        acts[192:] = 32767
        group = (64 * 8 * 32767 * 32767) // 512
        self.assertGreater(3 * group, (1 << 31) - 1)
        self.assertEqual(scalar.scores(rows, cols, bytes(codes), bytes(scales), acts), [0] * rows)
        self.assertEqual(self.f(*args), 0)
        self.assertEqual(out.tolist(), [0] * rows)


if __name__ == '__main__':
    unittest.main()
