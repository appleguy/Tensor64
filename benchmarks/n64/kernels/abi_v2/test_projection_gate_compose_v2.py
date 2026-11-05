import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST synthetic projection -> epilogue -> memory gate; not a model oracle."""
import ctypes as C
import math
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import projection_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k
from benchmarks.n64.kernels.abi_v2.test_projection_width_candidate_v2 import Width
from benchmarks.n64.kernels.abi_v2.test_engram_gate_v2 import scalar as gate_scalar

F = np.float32
HERE = pathlib.Path(__file__).resolve().parent

class Composition(Width):
    def test_two_projections_and_gate(self):
        with build.TemporaryDirectory() as tmp:
            lib = pathlib.Path(tmp) / 'gate.dylib'
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-fno-fast-math',
                            '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                            str(HERE / 'engram_gate_v2.c'), '-o', str(lib)], check=True)
            gate_fn = C.CDLL(str(lib)).sco340_engram_gate
            p = C.POINTER(C.c_float)
            gate_fn.argtypes = [p, p, p, p, p, C.c_size_t, C.c_float, C.c_float, p, p, p]
            gate_fn.restype = C.c_int
            ep = self.lib.t64_q6_epilogue
            ep.argtypes = [C.c_int32, C.c_float, p]
            ep.restype = C.c_bool
            rng = np.random.default_rng(34001)
            for rows, cols in ((8, 64), (16, 68), (24, 128)):
                for _ in range(8):
                    acts = rng.integers(-8191, 8192, cols, dtype=np.int16)
                    sums = np.zeros((cols + 63)//64, dtype=np.int32)
                    q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), F(.001), cols)
                    actual, expected = [], []
                    for projection in range(2):
                        codes = rng.integers(0, 256, rows * cols // 2, dtype=np.uint8)
                        raw = rng.integers(0, 32768, ((cols+63)//64)*(rows//8), dtype=np.uint16)
                        scales = np.frombuffer(raw.astype('>u2').tobytes(), dtype=np.uint8)
                        mat = k.Mat(rows, cols, k.ptr(codes,C.c_uint8), k.ptr(scales,C.c_uint8))
                        out, scratch = np.zeros(rows,np.int32), np.zeros(rows,np.int32)
                        self.assertEqual(self.f(C.byref(mat), C.byref(q), k.ptr(out,C.c_int32),
                                                k.ptr(scratch,C.c_int32), rows), 0)
                        ref = scalar.scores(rows, cols, bytes(codes), bytes(scales), acts)
                        self.assertEqual(out.tolist(), ref)
                        result = np.empty(rows, dtype=F)
                        for i, score in enumerate(out):
                            value = C.c_float()
                            self.assertTrue(ep(int(score), q.scale, C.byref(value)))
                            result[i] = value.value
                        ref_float = np.array([F(F(F(s) * F(F(q.scale)/F(64)))) for s in ref], dtype=F)
                        np.testing.assert_array_equal(result.view(np.uint32), ref_float.view(np.uint32))
                        actual.append(result)
                        expected.append(ref_float)
                    x, hg, kg = [rng.normal(size=rows).astype(F) for _ in range(3)]
                    scratch, out = np.empty(rows,dtype=F), np.empty(rows,dtype=F)
                    gate = C.c_float()
                    eps, scale = F(1e-6), F(1/math.sqrt(rows))
                    args = [a.ctypes.data_as(p) for a in (x, *actual, hg, kg)]
                    self.assertEqual(gate_fn(*args, rows, eps, scale, scratch.ctypes.data_as(p),
                                             out.ctypes.data_as(p), C.byref(gate)), 0)
                    ref_out, ref_gate = gate_scalar(x, *expected, hg, kg, eps, scale)
                    np.testing.assert_allclose(out, ref_out, rtol=2e-6, atol=2e-6)
                    self.assertLessEqual(abs(gate.value - float(ref_gate)), 1e-7)

if __name__ == '__main__': unittest.main()
