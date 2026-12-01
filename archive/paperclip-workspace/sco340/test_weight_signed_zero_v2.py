"""Original SCO-173 weight signed-zero fixture, HOST only."""
import hashlib
import json
import pathlib
import sys
import unittest

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
sys.path.insert(0, str(ROOT))
import export_tile_bits_v2 as ex
from experiments.t64_quality.model import fake_quantize_tile_int4


class WeightSignedZero(unittest.TestCase):
    def test_original_fixture(self):
        binding = json.loads((HERE / 'input_binding_v1.json').read_text())
        paths = {str(HERE / 'export_tile_bits_v2.py'),
                 str(ROOT / 'experiments/t64_quality/model.py')}
        pinned = {x['path']: x['sha256'] for x in binding['inputs']}
        for path in paths:
            self.assertIn(path, pinned)
            self.assertEqual(hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(), pinned[path])
        w = torch.zeros(8, 64)
        w[0, 0], w[0, 1] = .07, -.001
        qat = fake_quantize_tile_int4(w).numpy()
        scale = ex.tile_scales_f32(w.numpy(), 4)[0, 0]
        float_control = np.clip(np.round(w.numpy() / scale), -8, 7) * scale
        decoded = ex.unpack_tiles(ex.pack_tiles(w.numpy(), scale_format='q15'), 8, 64, 'q15')
        self.assertEqual(qat[0, 1], 0)
        self.assertFalse(np.signbit(qat[0, 1]))
        self.assertTrue(np.signbit(float_control[0, 1]))
        self.assertEqual(decoded[0, 1], 0)
        self.assertFalse(np.signbit(decoded[0, 1]))


if __name__ == '__main__':
    unittest.main()
