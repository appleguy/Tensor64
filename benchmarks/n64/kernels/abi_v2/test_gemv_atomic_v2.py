import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST-only candidate: no published output on checked kernel failure."""
import ctypes as C
import pathlib
import subprocess
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

class Atomic(k.Kernels):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        src = k.ROOT / 'benchmarks/n64/kernels'
        lib = build.build_dir() / 'libgemv_atomic_v2.dylib'
        build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC',
                        '-I', str(src), str(k.HERE / 'gemv_atomic_v2.c'),
                        str(src / 'gemv_i4.c'), '-o', str(lib)], check=True)
        cls.atomic = C.CDLL(str(lib))
        cls.atomic.t64_gemv_i4_q6_atomic_candidate.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_int32), C.POINTER(C.c_int32), C.c_size_t]
        cls.atomic.t64_gemv_i4_q6_atomic_candidate.restype = C.c_int

    def test_failure_and_success_publication(self):
        codes = np.full(512, 0x88, np.uint8)
        scales = np.array([0, 1, 0x80, 0], np.uint8)
        activation = np.zeros(64, np.int16)
        sums = np.zeros(1, np.int32)
        matrix = k.Mat(16, 64, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        quant = k.Quant(k.ptr(activation, C.c_int16), k.ptr(sums, C.c_int32), 1, 64)
        out = np.full(16, 123456, np.int32)
        scratch = np.full(16, -99, np.int32)
        f = self.atomic.t64_gemv_i4_q6_atomic_candidate
        args = (C.byref(matrix), C.byref(quant), k.ptr(out, C.c_int32), k.ptr(scratch, C.c_int32))
        self.assertEqual(f(*args, 15), 1)
        self.assertTrue(np.all(out == 123456))
        self.assertEqual(f(*args, 16), 3)
        self.assertTrue(np.all(out == 123456))
        self.assertEqual(scratch[:8].tolist(), [0] * 8)
        scales[2:] = [0, 1]
        self.assertEqual(f(*args, 16), 0)
        self.assertEqual(out.tolist(), [0] * 16)

if __name__ == '__main__':
    unittest.main()
