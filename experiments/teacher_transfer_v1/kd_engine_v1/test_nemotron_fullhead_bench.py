import math
import unittest
from nemotron_fullhead_bench import audit_head, answer_prefixes, token_boundary


class BenchmarkTest(unittest.TestCase):
    def test_mass_and_duplicate(self):
        row = {'completion_probabilities': [{'top_logprobs': [
            {'id': 0, 'logprob': math.log(.2)}, {'id': 1, 'logprob': math.log(.3)}]}]}
        self.assertEqual(audit_head(row, 2)[0], 2)
        self.assertAlmostEqual(audit_head(row, 2)[1], .5)
        row['completion_probabilities'][0]['top_logprobs'][1]['id'] = 0
        with self.assertRaises(ValueError): audit_head(row, 2)

    def test_boundary_allows_one_whitespace_merge(self):
        self.assertEqual(token_boundary([1, 2, 3], [1, 2, 4, 5]), 2)
        self.assertEqual(token_boundary([1, 2, 3], [1, 2, 3, 4]), 3)
        with self.assertRaises(ValueError): token_boundary([1, 2, 3, 4], [1, 9, 8])

    def test_only_assistant_and_stop(self):
        self.assertEqual(answer_prefixes([1, 2, 7, 8, 11], 2),
                         [[1, 2], [1, 2, 7], [1, 2, 7, 8]])
        self.assertEqual(answer_prefixes([1, 2, 7, 8, 11], 2),
                         [[1, 2], [1, 2, 7], [1, 2, 7, 8]])
        with self.assertRaises(ValueError): answer_prefixes([1, 2, 7], 2)
        with self.assertRaises(ValueError): answer_prefixes([1, 2, 11], 2)
