import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from benchmarks.n64.kernels.abi_v2.test_engram_gate_q30_v2 import scalar

HERE = Path(__file__).resolve().parent
F = np.float32


class IntegerGate(unittest.TestCase):
    def run_gate(self, bad_sqrt=False):
        with build.TemporaryDirectory() as td:
            root = Path(td)
            lib = root / 'gate.dylib'
            sqrt = HERE / 'sqrt_f32_v2.c'
            if bad_sqrt:
                sqrt = root / 'fail.c'
                sqrt.write_text('#include <stdint.h>\nint sco340_sqrt_f32_bits(uint32_t x, uint32_t *p) {(void)x; (void)p; return -1;}\n')
            files = ['engram_gate_integer_v2.c', 'sigmoid_q30_v2.c',
                     'router_input_bits_v2.c', 'router_q30_core_v2.c']
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off',
                            '-fno-fast-math', '-Wall', '-Wextra', '-Werror',
                            '-dynamiclib', *(str(HERE / f) for f in files),
                            str(sqrt), '-o', str(lib)], check=True)
            fn = C.CDLL(str(lib)).sco340_engram_gate_integer
            p = C.POINTER(C.c_float)
            fn.argtypes = [p, p, p, p, p, C.c_size_t, C.c_float, C.c_float, p, p, p]
            fn.restype = C.c_int
            rng = np.random.default_rng(340)
            for n in ((3,) if bad_sqrt else (1, 3, 64, 129)):
                for _ in range(1 if bad_sqrt else 50):
                    arrays = [rng.normal(size=n).astype(F) for _ in range(5)]
                    scratch, out = np.empty(n, dtype=F), np.full(n, 91, dtype=F)
                    result = C.c_float(42)
                    eps, scale = F(1e-6), F(1 / math.sqrt(n))
                    rc = fn(*[a.ctypes.data_as(p) for a in arrays], n, eps, scale,
                            scratch.ctypes.data_as(p), out.ctypes.data_as(p), C.byref(result))
                    if bad_sqrt:
                        self.assertEqual(rc, -1)
                        np.testing.assert_array_equal(out, np.full(n, 91, dtype=F))
                        self.assertEqual(result.value, 42)
                    else:
                        self.assertEqual(rc, 0)
                        expected, gate = scalar(arrays, eps, scale)
                        np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
                        self.assertEqual(F(result.value).view(np.uint32), gate.view(np.uint32))

    def test_scalar_comparison(self):
        self.run_gate()

    def test_sqrt_failure_preserves_outputs(self):
        self.run_gate(bad_sqrt=True)


if __name__ == '__main__':
    unittest.main()
