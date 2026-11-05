import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from benchmarks.n64.kernels.abi_v2.test_expert_swiglu_v2 import bits, val
from benchmarks.n64.kernels.abi_v2.expert_swiglu_v2 import swiglu

HERE = Path(__file__).resolve().parent

class IndependentSwiGLU(unittest.TestCase):
    def test_c_against_scalar_candidate(self):
        with build.TemporaryDirectory() as td:
            lib = Path(td) / 'expert.dylib'
            build.run(['cc', '-std=c11', '-O2', '-fno-fast-math', '-ffp-contract=off',
                '-Wall', '-Wextra', '-Werror', '-dynamiclib', *(str(HERE / p) for p in (
                    'expert_swiglu_scalar_v2.c', 'sigmoid_q30_v2.c',
                    'router_input_bits_v2.c', 'router_q30_core_v2.c')), '-o', str(lib)], check=True)
            dll = C.CDLL(str(lib))
            fn = dll.expert_swiglu_scalar_v2
            fn.argtypes = [C.c_uint32, C.c_uint32, C.POINTER(C.c_uint32)]
            fn.restype = C.c_int
            sig = dll.sigmoid_q30_bits
            sig.argtypes = [C.c_uint32, C.POINTER(C.c_uint32)]
            def sigmoid(x):
                out = C.c_uint32()
                self.assertEqual(sig(bits(x), C.byref(out)), 0)
                return val(out.value)
            rng = random.Random(34001)
            cases = [(0, 0x3f800000), (0x80000000, 0x3f800000),
                     (0x7f7fffff, 0x40000000), (0x7fc00000, 0x3f800000)]
            cases += [(bits(rng.uniform(-16, 16)), bits(rng.uniform(-4, 4))) for _ in range(10000)]
            for gb, ub in cases:
                out = C.c_uint32(0xdeadbeef)
                rc = fn(gb, ub, C.byref(out))
                try:
                    expected = swiglu([val(gb)], [val(ub)], sigmoid)[0]
                except ValueError:
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(out.value, 0xdeadbeef)
                else:
                    self.assertEqual(rc, 0)
                    self.assertEqual(out.value, bits(expected))
            self.assertNotEqual(fn(0, 0, None), 0)

if __name__ == '__main__': unittest.main()
