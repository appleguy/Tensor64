"""HOST-only positional mask experiment; not an ABI or target oracle."""
import hashlib
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F

SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py')
EXPECTED = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'


def causal_mask(query_positions, key_positions):
    """True for keys no later than each query, using absolute positions."""
    return torch.tensor([[k <= q for k in key_positions] for q in query_positions], dtype=torch.bool)


class ChunkedAttention(unittest.TestCase):
    def test_explicit_positions_match_full_causal_attention(self):
        before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        self.assertEqual(before, EXPECTED)
        source = SOURCE.read_text()
        self.assertIn('cos, sin = self.rope(s, input_ids.device)', source)
        self.assertIn('kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}', source)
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
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), before)

    def test_mask_uses_positions_not_array_offsets(self):
        self.assertEqual(causal_mask([11, 13], [9, 11, 12, 14]).tolist(),
                         [[True, True, False, False], [True, True, True, False]])

if __name__ == '__main__':
    unittest.main()
