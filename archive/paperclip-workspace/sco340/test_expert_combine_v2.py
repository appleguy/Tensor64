"""HOST comparison to source-shaped PyTorch accumulation, not full graph parity."""
import hashlib
import random
import struct
import unittest
from pathlib import Path
import torch
from expert_dispatch_v2 import dispatch
from expert_combine_v2 import combine

SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py')
EXPECTED = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'


def bits(values):
    return [struct.pack('=f', x) for row in values for x in row]


class ExpertCombineTests(unittest.TestCase):
    def test_source_shaped_accumulation(self):
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)
        rng = random.Random(34001)
        for experts, n, k, capacity, dim in ((3, 7, 3, 2, 5), (32, 8, 2, 8, 4), (2, 1, 3, 1, 1)):
            routes = [[rng.randrange(experts) for _ in range(k)] for _ in range(n)]
            weights = [[rng.uniform(-2, 2) for _ in range(k)] for _ in range(n)]
            slots = [[[rng.uniform(-5, 5) for _ in range(dim)] for _ in range(capacity)] for _ in range(experts)]
            schedule = dispatch(routes, experts, capacity)
            indices = torch.tensor([e * capacity + p for _, _, e, p, keep in schedule if keep])
            tokens = torch.tensor([t for t, _, _, _, keep in schedule if keep])
            flat_weights = torch.tensor([weights[t][c] for t, c, _, _, keep in schedule if keep], dtype=torch.float32)
            expert_out = torch.tensor(slots, dtype=torch.float32).reshape(-1, dim)
            result = torch.zeros(n, dim, dtype=torch.float32)
            result.index_add_(0, tokens, expert_out[indices] * flat_weights[:, None])
            self.assertEqual(bits(combine(routes, weights, slots, experts, capacity)), bits(result.tolist()))
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), EXPECTED)

    def test_order_and_invalid(self):
        routes = [[0, 1, 2]]
        slots = [[[16777216.0]], [[-16777216.0]], [[1.0]]]
        self.assertEqual(combine(routes, [[1, 1, 1]], slots, 3, 1), [[1.0]])
        with self.assertRaises(ValueError):
            combine(routes, [[1, float('nan'), 1]], slots, 3, 1)

if __name__ == '__main__':
    unittest.main()
