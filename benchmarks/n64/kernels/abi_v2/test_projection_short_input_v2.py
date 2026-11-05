import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST package-local probe: shorter logical activation versus matrix width."""
import ctypes as C
import hashlib
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

SOURCE = k.ROOT / 'benchmarks/n64/kernels/gemv_i4.c'
EXPECTED = 'e3dce2494be12f00ed0215c4247ce194bc45f9a16466281e880ab44970aca047'

class ProjectionShortInput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = build.TemporaryDirectory()
        lib = pathlib.Path(cls.temp.name) / 'probe.dylib'
        build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC',
                        '-ffp-contract=off', '-fno-fast-math', str(SOURCE),
                        '-o', str(lib)], check=True)
        cls.lib = C.CDLL(str(lib))
        cls.lib.t64_gemv_i4_q6_checked.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_int32)]
        cls.lib.t64_gemv_i4_q6_checked.restype = C.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_values_past_logical_length_change_scores(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)
        weights = np.full((8, 128), .25, np.float32)
        matrix, codes, scales = k.matrix(weights)
        acts = np.zeros(128, np.int16)
        sums = np.zeros(2, np.int32)
        q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 1., 64)
        baseline = np.zeros(8, np.int32)
        changed = np.zeros(8, np.int32)
        self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(matrix), C.byref(q), k.ptr(baseline, C.c_int32)), 0)
        acts[64:] = 100
        self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(matrix), C.byref(q), k.ptr(changed, C.c_int32)), 0)
        self.assertTrue(np.all(baseline == 0))
        self.assertTrue(np.all(changed != baseline))
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)

if __name__ == '__main__':
    unittest.main()
