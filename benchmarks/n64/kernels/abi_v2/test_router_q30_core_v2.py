import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from fractions import Fraction
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import gate

HERE = Path(__file__).resolve().parent

class CoreParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = build.TemporaryDirectory()
        lib = Path(cls.tmp.name) / 'router.dylib'
        build.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2', '-shared', str(HERE / 'router_q30_core_v2.c'), '-o', str(lib)], check=True)
        cls.fn = ctypes.CDLL(str(lib)).router_q30_core
        cls.fn.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
        cls.fn.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_core(self):
        rng = random.Random(3401)
        cases = [[0], [0, 0], [0, 16 << 24], [0, (16 << 24)-16], [0] * 16]
        # Values are exact binary32: integers below 2**24 scaled by 2**-20.
        cases += [[0] + [rng.randrange(0, 16 << 20) << 4 for _ in range(rng.randrange(1, 16))] for _ in range(5000)]
        for ds in cases:
            arr = (ctypes.c_uint32 * len(ds))(*ds)
            out = ctypes.c_uint32(0xdeadbeef)
            self.assertEqual(self.fn(arr, len(ds), 0, ctypes.byref(out)), 0)
            floats = [-float(Fraction(d, 1 << 24)) for d in ds]
            self.assertEqual(out.value, gate(floats)[1])

    def test_reject_does_not_write(self):
        arr = (ctypes.c_uint32 * 1)(1)
        out = ctypes.c_uint32(0xdeadbeef)
        self.assertEqual(self.fn(arr, 1, 0, ctypes.byref(out)), -1)
        self.assertEqual(out.value, 0xdeadbeef)
        self.assertEqual(self.fn(arr, 17, 0, ctypes.byref(out)), -1)
        self.assertEqual(out.value, 0xdeadbeef)

if __name__ == '__main__':
    unittest.main()
