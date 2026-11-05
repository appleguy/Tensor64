import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import subprocess
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class LinearOrder(unittest.TestCase):
    def test_explicit_order_and_layout(self):
        libpath = build.build_dir() / 'liblinear_order_v2.dylib'
        build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off',
                        '-fno-fast-math', '-dynamiclib', str(HERE / 'linear_order_v2.c'),
                        '-o', str(libpath)], check=True)
        fn = C.CDLL(str(libpath)).sco340_linear
        p = C.POINTER(C.c_float)
        fn.argtypes = [p, p, p, C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t]
        fn.restype = None
        rng = np.random.default_rng(340)
        for tokens in (1, 3):
            x = rng.standard_normal((2, tokens, 129)).astype(np.float32)
            w = rng.standard_normal((2, 5, 129)).astype(np.float32)
            out = np.empty((2, tokens, 5), dtype=np.float32)
            fn(x.ctypes.data_as(p), w.ctypes.data_as(p), out.ctypes.data_as(p),
               2, tokens, 5, 129)
            expected = np.empty_like(out)
            for e in range(2):
                for t in range(tokens):
                    for o in range(5):
                        acc = np.float32(0)
                        for i in range(129):
                            product = np.float32(x[e, t, i] * w[e, o, i])
                            acc = np.float32(acc + product)
                        expected[e, t, o] = acc
            np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
            # The training backend is observational only, not an acceptance oracle.
            backend = np.matmul(x, w.transpose(0, 2, 1))
            delta = np.max(np.abs(backend - out))
            print(f'tokens={tokens} backend_max_abs_delta={delta:.9g} '
                  f'bit_mismatches={np.count_nonzero(backend.view(np.uint32) != out.view(np.uint32))}')


if __name__ == '__main__':
    unittest.main()
