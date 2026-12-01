"""Source-bound dispatch ordering checks; not numerical or RSP parity."""
import hashlib
import random
import sys
import unittest
from pathlib import Path
import torch

ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
SOURCE = ROOT / 'experiments/t64_quality/t64cs_hybrid.py'
EXPECTED = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.t64cs_hybrid import _expert_positions
from expert_dispatch_v2 import dispatch

class ExpertDispatchTests(unittest.TestCase):
    def test_source_order_and_capacity(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)
        rng = random.Random(340)
        for experts in (3, 32, 40):
            for n, k, cap in ((1, 2, 1), (9, 3, 2), (9, 3, 9)):
                rows = [[rng.randrange(experts) for _ in range(k)] for _ in range(n)]
                rows[0] = [0] * k
                got = dispatch(rows, experts, cap)
                flat = torch.tensor(rows, dtype=torch.int64).reshape(-1)
                for static in (False, True):
                    positions = _expert_positions(flat, experts, static).tolist()
                    self.assertEqual([x[3] for x in got], positions)
                    self.assertEqual([x[4] for x in got], [p < cap for p in positions])
                self.assertEqual([(x[0], x[1], x[2]) for x in got],
                                 [(i, j, rows[i][j]) for i in range(n) for j in range(k)])
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)

    def test_overflow_and_invalid(self):
        self.assertEqual([x[4] for x in dispatch([[0, 0], [0, 0]], 2, 2)],
                         [True, True, False, False])
        for routes, e, cap in (([[2]], 2, 1), ([[0], [0, 1]], 2, 1), ([[0]], 1, 0)):
            with self.assertRaises(ValueError):
                dispatch(routes, e, cap)

if __name__ == '__main__':
    unittest.main()
