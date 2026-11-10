import math
import unittest
from nemotron_fullhead_bench import audit_head, window_tokens


class BenchmarkTest(unittest.TestCase):
    def test_mass_and_duplicate(self):
        row = {'completion_probabilities': [{'top_logprobs': [
            {'id': 0, 'logprob': math.log(.2)}, {'id': 1, 'logprob': math.log(.3)}]}]}
        self.assertEqual(audit_head(row, 2)[0], 2)
        self.assertAlmostEqual(audit_head(row, 2)[1], .5)
        row['completion_probabilities'][0]['top_logprobs'][1]['id'] = 0
        with self.assertRaises(ValueError): audit_head(row, 2)

    def test_only_assistant_and_stop(self):
        self.assertEqual(window_tokens([1, 2], [1, 2, 7, 8, 11]),
                         [[1, 2], [1, 2, 7], [1, 2, 7, 8]])
        with self.assertRaises(ValueError): window_tokens([1, 2], [1, 3, 7, 11])
        with self.assertRaises(ValueError): window_tokens([1, 2], [1, 2, 7])
