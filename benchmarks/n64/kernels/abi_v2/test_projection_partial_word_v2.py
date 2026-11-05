import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST probe for partial packed words, with physically allocated guard bytes."""
import ctypes as C
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k
from benchmarks.n64.kernels.abi_v2.test_projection_width_candidate_v2 import Width


class PartialWord(Width):
    def test_partial_word_guard_and_rejection(self):
        # Nominal eight-row payload: 8 * 65 / 2 = 260 bytes. Allocate
        # twelve more bytes so the demonstration never reads out of bounds.
        codes = np.full(272, 0x88, np.uint8)
        scales = np.array([0x20, 0, 0x20, 0], np.uint8)
        m = k.Mat(8, 65, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        acts = np.zeros(128, np.int16)
        acts[64] = 512
        sums = np.zeros(2, np.int32)
        q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 1., 65)
        raw = self.lib.t64_gemv_i4_q6_checked
        raw.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_int32)]
        raw.restype = C.c_int
        first = np.zeros(8, np.int32)
        second = np.zeros(8, np.int32)
        self.assertEqual(raw(C.byref(m), C.byref(q), k.ptr(first, C.c_int32)), 0)
        codes[260:] = 0x99
        self.assertEqual(raw(C.byref(m), C.byref(q), k.ptr(second, C.c_int32)), 0)
        np.testing.assert_array_equal(first[:2], second[:2])
        self.assertTrue(np.all(first[2:] != second[2:]))
        out = np.full(8, 12345, np.int32)
        scratch = np.full(8, -99, np.int32)
        self.assertEqual(self.f(C.byref(m), C.byref(q), k.ptr(out, C.c_int32),
                                k.ptr(scratch, C.c_int32), 8), 1)
        self.assertTrue(np.all(out == 12345))
        self.assertTrue(np.all(scratch == -99))
