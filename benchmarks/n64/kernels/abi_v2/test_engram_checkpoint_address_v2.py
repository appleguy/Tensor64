"""Synthetic address fixtures, without checkpoint/source-binding claims."""
import unittest
import torch
from benchmarks.n64.kernels.abi_v2._test_reference import engram_v2_indices, hash_multipliers
from benchmarks.n64.kernels.abi_v2.memory_address_scalar_v2 import indices


class AddressCompatibility(unittest.TestCase):
    def test_sentinel_modulus_and_scalar_agree(self):
        tokens = [1, 2, 3, 8191, 8192, 16383]
        batched = engram_v2_indices(torch.tensor([tokens]), (2, 3), 4,
                                    (1179649, 1966123), 16384)
        for oi, order in enumerate((2, 3)):
            for head in range(4):
                expected = indices([], tokens, order, head, (1179649, 1966123)[oi], 16384)
                self.assertEqual(batched[oi][head][0].tolist(), expected)
                legacy_rows = indices([], tokens, order, head, (98317, 163841)[oi], 16384)
                self.assertNotEqual(expected, legacy_rows)
                short_tokens = [1, 2, 3]
                self.assertNotEqual(indices([], short_tokens, order, head, 1179649, 16384)[0],
                                    indices([], short_tokens, order, head, 1179649, 8192)[0])
