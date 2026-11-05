import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST negative control: checked GEMV can publish rows before a later error."""
import ctypes as C
import unittest

import numpy as np

from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k


class GemvErrorAtomicity(k.Kernels):
    def test_later_invalid_scale_leaves_prefix_written(self):
        # Two row tiles, one group: valid first tile, reserved scale in second.
        codes = np.full(512, 0x88, np.uint8)
        scales = np.array([0, 1, 0x80, 0], np.uint8)
        activation = np.zeros(64, np.int16)
        sums = np.zeros(1, np.int32)
        matrix = k.Mat(16, 64, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        quant = k.Quant(k.ptr(activation, C.c_int16), k.ptr(sums, C.c_int32), 1, 64)
        out = np.full(16, 123456, np.int32)
        status = self.lib.t64_gemv_i4_q6_checked(C.byref(matrix), C.byref(quant), k.ptr(out, C.c_int32))
        self.assertEqual(status, 3)  # T64_STATUS_RANGE
        self.assertEqual(out.tolist(), [0] * 8 + [123456] * 8)


if __name__ == '__main__':
    unittest.main()
