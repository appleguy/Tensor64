"""HOST-only positional-rotation cache experiment; no target parity claim."""
import hashlib
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
SOURCE = ROOT / 'experiments/t64_quality/model.py'
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.model import RotaryEmbedding, apply_rotary_pos_emb

class RotaryChunks(unittest.TestCase):
    def test_absolute_positions_and_reset_negative_control(self):
        before = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        torch.manual_seed(340)
        q = torch.randn(1, 4, 7, 8)
        k = torch.randn(1, 2, 7, 8)
        rope = RotaryEmbedding(8, max_seq_len=16)
        cos, sin = rope(7, torch.device('cpu'))
        full_q, full_k = apply_rotary_pos_emb(q, k, cos, sin)
        parts_q, parts_k, reset_q = [], [], []
        for start, end in ((0, 2), (2, 5), (5, 7)):
            a, b = apply_rotary_pos_emb(q[:, :, start:end], k[:, :, start:end], cos[start:end], sin[start:end])
            bad, _ = apply_rotary_pos_emb(q[:, :, start:end], k[:, :, start:end], cos[:end-start], sin[:end-start])
            parts_q.append(a); parts_k.append(b); reset_q.append(bad)
        self.assertTrue(torch.equal(torch.cat(parts_q, dim=2), full_q))
        self.assertTrue(torch.equal(torch.cat(parts_k, dim=2), full_k))
        self.assertGreater((torch.cat(reset_q, dim=2) - full_q).abs().max().item(), 0.1)
        self.assertEqual(before, hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        print('model.py sha256', before)

if __name__ == '__main__':
    unittest.main()
