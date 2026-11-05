import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Host-only counterexample: normalization order changes overflow behavior."""
import ctypes
import pathlib
import subprocess
import sys
import tempfile
import unittest


class AttentionNormalizationOrderTest(unittest.TestCase):
    def test_equal_values_have_finite_mean_but_unnormalized_sum_overflows(self):
        source = pathlib.Path(__file__).with_name('attention_host_c_v2.c')
        with build.TemporaryDirectory() as directory:
            library = pathlib.Path(directory) / 'attention.dylib'
            build.run(['cc', '-shared', '-O2', '-fno-fast-math', '-ffp-contract=off',
                            str(source), '-o', str(library)], check=True)
            fn = ctypes.CDLL(str(library)).attention_host_c
            dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)
            fn.argtypes = [dp, dp, dp, ip, ip] + [ctypes.c_size_t] * 5 + [dp]
            fn.restype = ctypes.c_int
            q = (ctypes.c_double * 1)(0.0)
            k = (ctypes.c_double * 2)(0.0, 0.0)
            v = (ctypes.c_double * 2)(sys.float_info.max, sys.float_info.max)
            qp, kp = (ctypes.c_int64 * 1)(1), (ctypes.c_int64 * 2)(0, 1)
            out = (ctypes.c_double * 1)(17.0)
            self.assertEqual(fn(q, k, v, qp, kp, 1, 1, 1, 2, 1, out), -1)
            self.assertEqual(out[0], 17.0)
            # Normalize weights first: each term is finite and their sum is max.
            self.assertEqual(0.5 * v[0] + 0.5 * v[1], sys.float_info.max)


if __name__ == '__main__':
    unittest.main()
