import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST: candidate rejects unequal logical widths and ignores padded tail."""
import ctypes as C
import hashlib
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

SRC = k.ROOT / 'benchmarks/n64/kernels'
EXPECTED = {'gemv_i4.c': 'e3dce2494be12f00ed0215c4247ce194bc45f9a16466281e880ab44970aca047',
            't64_kernels.h': '78c25e9df6dbea10972fb1a6ba8dbb3a2fbbe7707d3203be6302794b4ef12af9'}

class Width(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check_sources()
        cls.temp = build.TemporaryDirectory()
        lib = pathlib.Path(cls.temp.name) / 'width.dylib'
        build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC', '-ffp-contract=off',
                        '-fno-fast-math', '-I', str(SRC), str(k.HERE / 'gemv_width_v2.c'),
                        str(SRC / 'gemv_i4.c'), '-o', str(lib)], check=True)
        cls.lib = C.CDLL(str(lib))
        cls.f = cls.lib.t64_gemv_i4_q6_width_candidate
        cls.f.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_int32), C.POINTER(C.c_int32), C.c_size_t]
        cls.f.restype = C.c_int

    @staticmethod
    def check_sources():
        for name, expected in EXPECTED.items():
            if hashlib.sha256((SRC / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError('changed input: ' + name)

    @classmethod
    def tearDownClass(cls):
        cls.check_sources()
        cls.temp.cleanup()

    def test_widths_and_tail(self):
        codes = np.full(8 * 68 // 2, 0x99, np.uint8)
        scales = np.array([0x20, 0, 0x20, 0], np.uint8)
        m = k.Mat(8, 68, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        acts = np.ones(128, np.int16)
        sums = np.zeros(2, np.int32)
        q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 1., 68)
        out = np.full(8, 12345, np.int32)
        scratch = np.full(8, -99, np.int32)
        args = (C.byref(m), C.byref(q), k.ptr(out, C.c_int32), k.ptr(scratch, C.c_int32), 8)
        for width in (1, 64, 67, 69, 128):
            q.cols = width
            self.assertEqual(self.f(*args), 1)
            self.assertTrue(np.all(out == 12345))
            self.assertTrue(np.all(scratch == -99))
        q.cols = 68
        self.assertEqual(self.f(*args), 0)
        baseline = out.copy()
        self.assertTrue(np.any(baseline != 0))
        acts[68:] = -32768
        self.assertEqual(self.f(*args), 0)
        np.testing.assert_array_equal(out, baseline)

if __name__ == '__main__':
    unittest.main()
