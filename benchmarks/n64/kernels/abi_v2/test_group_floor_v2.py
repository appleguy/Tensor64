import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST: hand-encoded packed groups test signed Q6 rounding independently of exporter."""
import ctypes as C
import unittest

import numpy as np

from benchmarks.n64.kernels.abi_v2 import head_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k


class GroupFloor(k.Kernels):
    def test_negative_products_floor_per_group(self):
        # Two 8x64 tiles; nibble 8 is zero, nibble 7 is -1.
        codes = np.full(512, 0x88, dtype=np.uint8)
        for tile in range(2):
            for row in range(8):
                codes[tile * 256 + row * 2 + 1] = 0x87
        scales = np.array([0, 1, 0, 1], dtype=np.uint8)
        activations = np.zeros(128, dtype=np.int16)
        activations[0] = activations[64] = 1
        sums = np.array([1, 1], dtype=np.int32)
        matrix = k.Mat(8, 128, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        quant = k.Quant(k.ptr(activations, C.c_int16), k.ptr(sums, C.c_int32), 1, 128)
        result = np.empty(8, dtype=np.int32)
        self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(matrix), C.byref(quant), k.ptr(result, C.c_int32)), 0)
        expected = [-2] * 8  # floor(-1/512) + floor(-1/512)
        self.assertEqual(result.tolist(), expected)
        self.assertEqual(scalar.head(8, 128, bytes(codes), bytes(scales), activations, 1)[0], expected)
        self.assertNotEqual(expected[0], (-2) // 512)  # floor after summing products
        self.assertNotEqual(expected[0], 0)  # truncate each negative product toward zero


if __name__ == '__main__':
    unittest.main()
