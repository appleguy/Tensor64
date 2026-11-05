import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes
import hashlib
import importlib.util
import pathlib
import random
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent

class Multipliers(unittest.TestCase):
    def test_against_scalar_generator(self):
        from benchmarks.n64.kernels.abi_v2 import _test_reference as module
        with build.TemporaryDirectory() as directory:
            lib = pathlib.Path(directory) / 'multipliers.so'
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                            '-shared', str(ROOT / 'engram_multipliers_v2.c'), '-o', str(lib)], check=True)
            fn = ctypes.CDLL(str(lib)).engram_multipliers_v2
            fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
                           ctypes.POINTER(ctypes.c_uint32)]
            fn.restype = ctypes.c_int
            rng = random.Random(340)
            cases = [(o, h, s) for o in (2, 3) for h in (0, 1, 3, 0xffffffff)
                     for s in (0, 1, 0xffffffffffffffff)]
            cases += [(rng.choice((2, 3)), rng.getrandbits(32), rng.getrandbits(64))
                      for _ in range(4096)]
            for order, head, seed in cases:
                result = (ctypes.c_uint32 * 4)(*[0xdeadbeef] * 4)
                self.assertEqual(fn(order, head, seed, result), 0)
                self.assertEqual(tuple(result[:order + 1]), module.hash_multipliers(order, head, seed))
                if order == 2:
                    self.assertEqual(result[3], 0xdeadbeef)
            result = (ctypes.c_uint32 * 4)(*[0xdeadbeef] * 4)
            self.assertEqual(fn(1, 0, 0, result), -1)
            self.assertEqual(list(result), [0xdeadbeef] * 4)
            self.assertEqual(fn(4, 0, 0, result), -1)
            self.assertEqual(fn(2, 0, 0, None), -1)

if __name__ == '__main__':
    unittest.main()
