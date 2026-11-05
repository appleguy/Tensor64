"""Synthetic outer scheduling contract; no training-source execution."""
import unittest
from benchmarks.n64.kernels.abi_v2.forward_pass_schedule_v2 import forward_passes


class PassScheduleTests(unittest.TestCase):
    def test_pass_count_and_lineage(self):
        for mode in (None, 'prev_token', 'early_layer', 'prev_token_early'):
            for count in (1, 2, 4):
                for detach in (False, True):
                    if mode == 'prev_token' and count == 1 and detach:
                        with self.assertRaises(ValueError):
                            forward_passes(mode, count, detach)
                        continue
                    result = forward_passes(mode, count, detach)
                    n = count if mode == 'prev_token' else 1
                    self.assertEqual(len(result), n)
                    self.assertEqual([i for i, _, _ in result], list(range(n)))
                    self.assertEqual([p for _, p, _ in result], [None] + list(range(n - 1)))
                    self.assertEqual([last for _, _, last in result], [False] * (n - 1) + [True])

    def test_invalid_configuration(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                forward_passes('prev_token', value)
        with self.assertRaises(ValueError):
            forward_passes('other')
        with self.assertRaises(ValueError):
            forward_passes('prev_token', 2, 1)
