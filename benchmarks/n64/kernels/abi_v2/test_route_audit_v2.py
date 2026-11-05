import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import unittest
import torch
from benchmarks.n64.kernels.abi_v2.route_audit_v2 import compare_routes


def trace(ids, margins, router='r'):
    return {'router': router, 'ids': torch.tensor(ids, dtype=torch.int64).reshape(-1, 1),
            'margin': torch.tensor(margins, dtype=torch.float64)}


class RouteAudit(unittest.TestCase):
    def test_missing_call_rejected(self):
        a = [trace([0], [0.2]), trace([1], [0.3], 's')]
        with self.assertRaisesRegex(ValueError, 'call count'):
            compare_routes(a, a[:1])

    def test_margin_boundary_and_no_route_forcing(self):
        a = [trace([0, 1, 2], [0.009, 0.01, 0.02])]
        b = [trace([1, 0, 2], [0.02, 0.03, 0.04])]
        flips, passed = compare_routes(a, b)
        self.assertEqual([(f['reference_id'], f['candidate_id']) for f in flips], [(0, 1), (1, 0)])
        self.assertFalse(passed)
        self.assertTrue(compare_routes(a, [trace([1, 1, 2], [0.02, 0.03, 0.04])])[1])

    def test_invalid_trace_rejected(self):
        good = [trace([0], [0.1])]
        for bad in ([trace([0], [float('nan')])], [trace([0], [-0.1])],
                    [trace([0, 1], [0.1, 0.2])], [trace([0], [0.1], 'other')]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_routes(good, bad)
        with self.assertRaises(ValueError):
            compare_routes(good, good, float('nan'))
        with self.assertRaisesRegex(ValueError, 'empty'):
            compare_routes([], [])


if __name__ == '__main__':
    unittest.main()
