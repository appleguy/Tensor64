import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes as C
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
import torch
from benchmarks.n64.kernels.abi_v2.expert_swiglu_v2 import swiglu, f32

HERE = Path(__file__).resolve().parent

def bits(x): return struct.unpack('=I', struct.pack('=f', x))[0]
def val(x): return struct.unpack('=f', struct.pack('=I', x))[0]

class ExpertSwiGLU(unittest.TestCase):
    def test_integer_sigmoid_composition(self):
        with build.TemporaryDirectory() as td:
            lib = Path(td) / 'sigmoid.dylib'
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                *(str(HERE / p) for p in ('sigmoid_q30_v2.c', 'router_input_bits_v2.c', 'router_q30_core_v2.c')),
                '-o', str(lib)], check=True)
            fn = C.CDLL(str(lib)).sigmoid_q30_bits
            fn.argtypes = [C.c_uint32, C.POINTER(C.c_uint32)]
            fn.restype = C.c_int
            def sigmoid(x):
                out = C.c_uint32()
                if fn(bits(x), C.byref(out)): raise ValueError('sigmoid error')
                return val(out.value)
            rng = random.Random(340)
            g = [0.0, -0.0, 16.0, -16.0] + [f32(rng.uniform(-12, 12)) for _ in range(10000)]
            u = [1.0, 1.0, -2.0, 2.0] + [f32(rng.uniform(-3, 3)) for _ in range(10000)]
            got = swiglu(g, u, sigmoid)
            expected = [f32(f32(x * sigmoid(x)) * y) for x, y in zip(g, u)]
            self.assertEqual([bits(x) for x in got], [bits(x) for x in expected])
            reference = torch.nn.functional.silu(torch.tensor(g)) * torch.tensor(u)
            max_error = max(abs(a - float(b)) for a, b in zip(got, reference))
            self.assertLess(max_error, 0.01)
            self.assertEqual(bits(got[1]), 0x80000000)
            print('sample max absolute error:', max_error)
    def test_fail_closed(self):
        for g, u, fn in [([float('nan')], [1], lambda x: .5),
                          ([1], [1], lambda x: float('nan')),
                          ([3.4028234663852886e38], [2], lambda x: 1),
                          ([1], [], lambda x: .5)]:
            with self.assertRaises(ValueError): swiglu(g, u, fn)

if __name__ == '__main__': unittest.main()
