"""HOST: compare source-bound old decoder hashes with the CE graph hasher."""
import hashlib
import pathlib
import re
import sys
import unittest

import torch

ROOT = pathlib.Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
CORE = ROOT / 'benchmarks/n64/e2e_decoder_v1/e2e_core.c'
HEADER = CORE.with_name('e2e_core.h')
MODEL = ROOT / 'experiments/t64_quality/engram_v2.py'
CONFIG = ROOT / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json'
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.engram_v2 import engram_v2_indices, hash_multipliers


class AddressCompatibility(unittest.TestCase):
    def test_source_bound_indices(self):
        core = CORE.read_text()
        header = HEADER.read_text()
        self.assertEqual(hashlib.sha256(CORE.read_bytes()).hexdigest(),
                         '0e5b62bb4d8f867e289d1e265235869a2b76101d0ac207c27cbd95bd7ea37c0b')
        self.assertEqual(hashlib.sha256(HEADER.read_bytes()).hexdigest(),
                         '7d5283ab69d13e3258791b1978c008eb9574ef9381b9e74faa43daf7681460ee')
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                         '74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced')
        self.assertEqual(hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                         'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92')
        self.assertRegex(header, r'E_VOCAB\s*=\s*8192')
        for order in (2, 3):
            section = core.split(f'engram_mult_o{order}[4][{order+1}] = {{', 1)[1].split('};', 1)[0]
            nums = [int(s, 16) for s in re.findall(r'0x([0-9A-F]+)U', section)]
            self.assertEqual(nums, [x for head in range(4) for x in hash_multipliers(order, head, 0)])
        self.assertIn('return h % 98317U;', core)
        self.assertIn('return h % 163841U;', core)
        tokens = [1, 2, 3, 8191, 8192, 16383]
        trained = engram_v2_indices(torch.tensor([tokens]), (2, 3), 4,
                                    (1179649, 1966123), 16384)

        def calculate(order, head, pos, sentinel, modulus):
            context = ([sentinel] * (order - 1) + tokens)[pos:pos + order]
            mult = hash_multipliers(order, head, 0)
            h = 0
            for token, m in zip(context, mult):
                h ^= (token * m) & 0xffffffff
            h ^= h >> 15
            h = (h * mult[-1]) & 0xffffffff
            return (h ^ (h >> 13)) % modulus

        for oi, order in enumerate((2, 3)):
            for head in range(4):
                for pos in range(len(tokens)):
                    expected = trained[oi][head][0, pos].item()
                    self.assertEqual(expected, calculate(order, head, pos, 16384, (1179649, 1966123)[oi]))
                    old = calculate(order, head, pos, 8192, (98317, 163841)[oi])
                    self.assertNotEqual(expected, old)
        # Even with corrected table dimensions, the old sentinel changes the first lookup.
        for oi, order in enumerate((2, 3)):
            self.assertNotEqual(trained[oi][0][0, 0].item(),
                                calculate(order, 0, 0, 8192, (1179649, 1966123)[oi]))


if __name__ == '__main__':
    unittest.main()
