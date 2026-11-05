import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST synthetic dispatch -> SwiGLU -> combine; no projections or RSP oracle."""
import ctypes as C
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from benchmarks.n64.kernels.abi_v2.expert_combine_v2 import combine
from benchmarks.n64.kernels.abi_v2.expert_dispatch_v2 import dispatch
from benchmarks.n64.kernels.abi_v2.expert_swiglu_v2 import swiglu
from benchmarks.n64.kernels.abi_v2.test_expert_swiglu_v2 import bits, val

HERE = Path(__file__).resolve().parent


class ExpertPipeline(unittest.TestCase):
    def test_capacity_and_activation_composition(self):
        with build.TemporaryDirectory() as td:
            lib = Path(td) / 'expert.dylib'
            sources = ('expert_swiglu_scalar_v2.c', 'sigmoid_q30_v2.c',
                       'router_input_bits_v2.c', 'router_q30_core_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-fno-fast-math', '-ffp-contract=off',
                            '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                            *(str(HERE / p) for p in sources), '-o', str(lib)], check=True)
            dll = C.CDLL(str(lib))
            activation = dll.expert_swiglu_scalar_v2
            activation.argtypes = [C.c_uint32, C.c_uint32, C.POINTER(C.c_uint32)]
            activation.restype = C.c_int
            sigmoid = dll.sigmoid_q30_bits
            sigmoid.argtypes = [C.c_uint32, C.POINTER(C.c_uint32)]
            sigmoid.restype = C.c_int

            def sig(x):
                out = C.c_uint32()
                self.assertEqual(sigmoid(bits(x), C.byref(out)), 0)
                return val(out.value)

            rng = random.Random(34002)
            for experts, tokens, choices, capacity, dim in ((3, 9, 2, 2, 8), (4, 5, 2, 5, 8)):
                routes = [[rng.randrange(experts) for _ in range(choices)] for _ in range(tokens)]
                weights = [[rng.uniform(-1, 1) for _ in row] for row in routes]
                gates = [[rng.uniform(-4, 4) for _ in range(dim)] for _ in range(tokens)]
                ups = [[rng.uniform(-2, 2) for _ in range(dim)] for _ in range(tokens)]
                slots = [[[0.0] * dim for _ in range(capacity)] for _ in range(experts)]
                schedule = dispatch(routes, experts, capacity)
                expected = torch.zeros(tokens, dim, dtype=torch.float32)
                for token, choice, expert, position, keep in schedule:
                    if not keep:
                        continue
                    slots[expert][position] = swiglu(gates[token], ups[token], sig)
                    independent = []
                    for g, u in zip(gates[token], ups[token]):
                        out = C.c_uint32()
                        self.assertEqual(activation(bits(g), bits(u), C.byref(out)), 0)
                        independent.append(val(out.value))
                    expected[token] += torch.tensor(independent) * torch.tensor(weights[token][choice], dtype=torch.float32)
                actual = combine(routes, weights, slots, experts, capacity)
                self.assertEqual([bits(v) for row in actual for v in row],
                                 [bits(v) for row in expected.tolist() for v in row])
                if capacity == 2:
                    self.assertTrue(any(not keep for *_, keep in schedule))


if __name__ == '__main__':
    unittest.main()
