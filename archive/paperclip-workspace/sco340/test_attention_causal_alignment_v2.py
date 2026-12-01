"""Source-bound host probe; not a complete decoder or target oracle."""
import hashlib
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py')
EXPECTED = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'


class AttentionCausalAlignment(unittest.TestCase):
    def test_non_square_causal_mask_is_upper_left(self):
        before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        self.assertEqual(before, EXPECTED)
        self.assertIn('v.repeat_interleave(rep, dim=1), is_causal=True)', SOURCE.read_text())
        # All scores are equal. Distinct V values expose which keys are visible.
        q = torch.zeros((1, 1, 1, 2), dtype=torch.float32)
        k = torch.zeros((1, 1, 4, 2), dtype=torch.float32)
        v = torch.tensor([[[[1.0], [3.0], [5.0], [7.0]]]])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        self.assertEqual(out.item(), 1.0)
        # Explicit suffix-position mask represents a query at absolute position 3.
        suffix = F.scaled_dot_product_attention(q, k, v, attn_mask=torch.ones((1, 4), dtype=torch.bool))
        self.assertEqual(suffix.item(), 4.0)
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), before)


if __name__ == '__main__':
    unittest.main()
