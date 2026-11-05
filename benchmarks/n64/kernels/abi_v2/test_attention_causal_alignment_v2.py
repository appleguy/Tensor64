import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic host probe; not a complete decoder or target oracle."""
import hashlib
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F



class AttentionCausalAlignment(unittest.TestCase):
    def test_non_square_causal_mask_is_upper_left(self):
        # All scores are equal. Distinct V values expose which keys are visible.
        q = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        k = torch.zeros((1, 1, 4, 2), dtype=torch.float32)
        v = torch.tensor([[[[1.0], [3.0], [5.0], [7.0]]]])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.assertEqual(out.item(), 1.0)
        # Explicit suffix-position mask represents a query at absolute position 3.
        suffix = F.scaled_dot_product_attention(q, k, v, attn_mask=torch.ones((1, 4), dtype=torch.bool))
        self.assertEqual(suffix.item(), 4.0)


if __name__ == '__main__':
    unittest.main()
