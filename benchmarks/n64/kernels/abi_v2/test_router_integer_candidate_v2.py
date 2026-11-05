import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import math
import random
import struct
import unittest
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import Q, gate, rne_div


def f32(x):
    return struct.unpack('>f', struct.pack('>f', x))[0]


class RouterIntegerCandidate(unittest.TestCase):
    def test_rounding_and_ties(self):
        self.assertEqual([rne_div(n, 2) for n in (1, 3, 5, 7)], [0, 2, 2, 4])
        self.assertEqual(gate([0.0, -0.0]), (0, Q // 2))
        self.assertEqual(gate([0.0, -16.0]), (0, Q))
        self.assertEqual(gate([0.0, f32(2**-25)])[0], 1)
        for x in (float('nan'), float('inf'), 0.1):
            with self.assertRaises(ValueError):
                gate([0.0, x])
        with self.assertRaises(ValueError):
            gate([])

    def test_error_sample_and_prior_fixture(self):
        rng = random.Random(340)
        cases = [[0.0, struct.unpack('>f', bytes.fromhex('c036a384'))[0],
                  struct.unpack('>f', bytes.fromhex('be4b3300'))[0]]]
        cases += [[f32(rng.uniform(-16, 0)) for _ in range(3)] for _ in range(10000)]
        worst = 0.0
        for xs in cases:
            idx, weight = gate(xs)
            m = max(xs)
            expected = 1 / sum(math.exp(x - m) for x in xs)
            worst = max(worst, abs(weight / Q - expected))
            self.assertEqual(xs[idx], m)
        print(f'sampled_max_gate_abs_error={worst:.10g}; prior_fixture_q30={gate(cases[0])[1]}')
        self.assertLess(worst, 0.001)


if __name__ == '__main__':
    unittest.main()
