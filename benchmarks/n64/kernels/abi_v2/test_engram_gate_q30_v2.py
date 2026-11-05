import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import gate, Q

HERE = Path(__file__).resolve().parent
F = np.float32

def scalar(arrays, eps, scale):
    x, k, v, hg, kg = arrays
    sums = []
    for row in (x, k):
        s = F(0)
        for a in row:
            s = F(s + F(a * a))
        sums.append(F(F(s / F(len(row))) + eps))
    xi, ki = (F(F(1) / F(math.sqrt(float(s)))) for s in sums)
    dot = F(0)
    for a, b, c, d in zip(x, k, hg, kg):
        dot = F(dot + F(F(F(a * xi) * c) * F(F(b * ki) * d)))
    z = F(dot * scale)
    w, q = gate([0.0, float(z)])
    g = F((q if w == 1 else Q - q) / Q)
    return np.array([F(a + F(g * b)) for a, b in zip(x, v)], dtype=F), g

class GateQ30(unittest.TestCase):
    def test_composition(self):
        with build.TemporaryDirectory() as td:
            lib = Path(td) / 'gate.dylib'
            files = ('engram_gate_q30_v2.c', 'sigmoid_q30_v2.c', 'router_input_bits_v2.c', 'router_q30_core_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-fno-fast-math', '-Wall', '-Wextra', '-Werror', '-dynamiclib', *(str(HERE / f) for f in files), '-o', str(lib)], check=True)
            fn = C.CDLL(str(lib)).sco340_engram_gate_q30
            p = C.POINTER(C.c_float)
            fn.argtypes = [p,p,p,p,p,C.c_size_t,C.c_float,C.c_float,p,p,p]
            fn.restype = C.c_int
            rng = np.random.default_rng(340)
            for n in (1, 3, 64, 129):
                for _ in range(50):
                    arrays = [rng.normal(size=n).astype(F) for _ in range(5)]
                    scratch, out = np.empty(n, dtype=F), np.empty(n, dtype=F)
                    result = C.c_float()
                    eps, scale = F(1e-6), F(1 / math.sqrt(n))
                    self.assertEqual(fn(*[a.ctypes.data_as(p) for a in arrays], n, eps, scale, scratch.ctypes.data_as(p), out.ctypes.data_as(p), C.byref(result)), 0)
                    expected, g = scalar(arrays, eps, scale)
                    np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
                    self.assertEqual(struct.pack('f', result.value), struct.pack('f', g))
            arrays = [np.ones(3, dtype=F) for _ in range(5)]
            arrays[2][-1] = np.inf
            scratch, out = np.zeros(3, dtype=F), np.full(3, 91, dtype=F)
            result = C.c_float(42)
            self.assertEqual(fn(*[a.ctypes.data_as(p) for a in arrays], 3, F(1e-6), F(1), scratch.ctypes.data_as(p), out.ctypes.data_as(p), C.byref(result)), -1)
            np.testing.assert_array_equal(out, np.full(3, 91, dtype=F))
            self.assertEqual(result.value, 42)

if __name__ == '__main__': unittest.main()
