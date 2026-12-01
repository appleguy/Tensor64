"""HOST source-bound control for the candidate graph's residual addition order."""
import hashlib
from pathlib import Path
import unittest
import torch

SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py')
SHA = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'

class ResidualOrder(unittest.TestCase):
    def test_source_order_distinguishes_reassociation(self):
        content = SOURCE.read_bytes()
        self.assertEqual(hashlib.sha256(content).hexdigest(), SHA)
        source = content.decode()
        start = source.index('def _forward_impl(')
        end = source.index('x = self.final_norm(x)', start)
        block = source[start:end]
        self.assertLess(block.index('ffn = ffn + routed.view(b, s, -1)'), block.index('x = x + ffn'))
        x = torch.tensor([16777216.0], dtype=torch.float32)
        shared = torch.tensor([1.0], dtype=torch.float32)
        routed = torch.tensor([-16777216.0], dtype=torch.float32)
        self.assertEqual((x + (shared + routed)).item(), 1.0)
        self.assertEqual(((x + shared) + routed).item(), 0.0)
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SHA)

if __name__ == '__main__':
    unittest.main()
