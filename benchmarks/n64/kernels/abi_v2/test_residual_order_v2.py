import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST package-local control for the candidate graph's residual addition order."""
import hashlib
from pathlib import Path
import unittest
import torch


class ResidualOrder(unittest.TestCase):
    def test_source_order_distinguishes_reassociation(self):
        x = torch.tensor([16777216.0], dtype=torch.float32)
        shared = torch.tensor([1.0], dtype=torch.float32)
        routed = torch.tensor([-16777216.0], dtype=torch.float32)
        self.assertEqual((x + (shared + routed)).item(), 1.0)
        self.assertEqual(((x + shared) + routed).item(), 0.0)

if __name__ == '__main__':
    unittest.main()
