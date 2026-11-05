import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
F = np.float32


def scalar(x, k, v, hg, kg, eps, scale):
    xs = ks = F(0)
    for a, b in zip(x, k):
        xs = F(xs + F(a * a))
        ks = F(ks + F(b * b))
    xi = F(F(1) / F(math.sqrt(F(F(xs / F(len(x))) + eps))))
    ki = F(F(1) / F(math.sqrt(F(F(ks / F(len(x))) + eps))))
    dot = F(0)
    for a, b, c, d in zip(x, k, hg, kg):
        dot = F(dot + F(F(F(a * xi) * c) * F(F(b * ki) * d)))
    z = F(dot * scale)
    e = F(math.exp(float(-z if z >= 0 else z)))
    gate = F(F(1) / F(F(1) + e)) if z >= 0 else F(e / F(F(1) + e))
    return np.array([F(a + F(gate * b)) for a, b in zip(x, v)], dtype=F), gate


class Gate(unittest.TestCase):
    def test_host_candidate(self):
        with build.TemporaryDirectory() as tmp:
            lib = Path(tmp) / 'gate.dylib'
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off',
                            '-fno-fast-math', '-Wall', '-Wextra', '-Werror',
                            '-dynamiclib', str(HERE / 'engram_gate_v2.c'),
                            '-o', str(lib)], check=True)
            fn = C.CDLL(str(lib)).sco340_engram_gate
            p = C.POINTER(C.c_float)
            fn.argtypes = [p, p, p, p, p, C.c_size_t, C.c_float, C.c_float, p, p, p]
            fn.restype = C.c_int
            rng = np.random.default_rng(340)
            for n in (1, 3, 64, 129):
                for _ in range(8):
                    arrays = [rng.normal(size=n).astype(F) for _ in range(5)]
                    scratch, out = np.empty(n, dtype=F), np.empty(n, dtype=F)
                    gate = C.c_float()
                    args = [a.ctypes.data_as(p) for a in arrays]
                    eps, scale = F(1e-6), F(1 / math.sqrt(n))
                    self.assertEqual(fn(*args, n, eps, scale, scratch.ctypes.data_as(p),
                                        out.ctypes.data_as(p), C.byref(gate)), 0)
                    expected, g = scalar(*arrays, eps, scale)
                    # Host expf can differ from double exp rounded to FP32.
                    np.testing.assert_allclose(out, expected, rtol=2e-6, atol=2e-6)
                    self.assertLessEqual(abs(gate.value - float(g)), 1e-7)
            arrays = [np.ones(3, dtype=F) for _ in range(5)]
            arrays[2][-1] = np.inf
            scratch, out = np.zeros(3, dtype=F), np.full(3, 91, dtype=F)
            gate = C.c_float(42)
            self.assertEqual(fn(*[a.ctypes.data_as(p) for a in arrays], 3, F(1e-6), F(1),
                                scratch.ctypes.data_as(p), out.ctypes.data_as(p), C.byref(gate)), -1)
            np.testing.assert_array_equal(out, np.full(3, 91, dtype=F))
            self.assertEqual(gate.value, 42)


if __name__ == '__main__':
    unittest.main()
