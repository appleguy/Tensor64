import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST-only positional mask experiment; not a target oracle."""
import hashlib
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F



def causal_mask(query_positions, key_positions):
    """True for keys no later than each query, using absolute positions."""
    return torch.tensor([[k <= q for k in key_positions] for q in query_positions], dtype=torch.bool)


class ChunkedAttention(unittest.TestCase):
    def test_explicit_positions_match_full_causal_attention(self):
        torch.manual_seed(340)
        q = torch.randn(2, 3, 7, 8)
        k = torch.randn(2, 3, 7, 8)
        v = torch.randn(2, 3, 7, 5)
        full = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        for splits in ((1, 1, 1, 1, 1, 1, 1), (2, 3, 2), (7,)):
            chunks = []
            start = 0
            for size in splits:
                end = start + size
                mask = causal_mask(range(start, end), range(end))
                chunks.append(F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, :end], v[:, :, :end], attn_mask=mask))
                start = end
            self.assertEqual(start, 7)
            torch.testing.assert_close(torch.cat(chunks, dim=2), full, rtol=1e-6, atol=1e-6)

    def test_mask_uses_positions_not_array_offsets(self):
        self.assertEqual(causal_mask([11, 13], [9, 11, 12, 14]).tolist(),
                         [[True, True, False, False], [True, True, True, False]])

if __name__ == '__main__':
    unittest.main()
