import hashlib
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiments.t64_quality import t64cs_hybrid as hyb


class OriginalLayoutRepair(unittest.TestCase):
    def test_original_singleton_layout(self):
        binding = json.loads((HERE / 'input_binding_v1.json').read_text())
        for suffix in ('/t64cs_hybrid.py', '/reproduce.py'):
            item = next(x for x in binding['inputs'] if x['path'].endswith(suffix))
            self.assertEqual(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest(), item['sha256'])
        torch.manual_seed(173)
        w = torch.randn(10, 512, 1280) * .05
        x = torch.randn(10, 1, 512)
        qat = hyb._fq_stacked(w)
        packed_control = qat.contiguous()
        repaired = packed_control.transpose(1, 2).contiguous().transpose(1, 2)
        self.assertTrue(torch.equal(qat, packed_control))
        self.assertEqual(qat.stride(), repaired.stride())
        reference = torch.bmm(x, qat)
        control = torch.bmm(x, packed_control)
        result = torch.bmm(x, repaired)
        self.assertFalse(torch.equal(reference, control))
        self.assertTrue(torch.equal(reference, result))
        print('qat_stride=', qat.stride(), 'contiguous_stride=', packed_control.stride(),
              'control_max_abs_delta=', (reference - control).abs().max().item())


if __name__ == '__main__':
    unittest.main()
