import unittest

from rsp_clock_trace import analyze, MODULUS


class ClockTraceTest(unittest.TestCase):
    def test_wrap_and_sampled_transition(self):
        data = {'clock_bits': 24, 'max_gap_ticks': 20, 'lost': 0, 'events': [
            {'kind': 'group_start', 'group': 3, 'tick': MODULUS - 5},
            {'kind': 'dma_issue', 'class': 'weight', 'tick': MODULUS - 3},
            {'kind': 'dma_sample', 'busy': 1, 'tick': MODULUS - 1},
            {'kind': 'group_end', 'group': 3, 'tick': 3},
            {'kind': 'dma_sample', 'busy': 0, 'tick': 7},
        ]}
        result = analyze(data)
        self.assertEqual(result['groups'][0]['duration_ticks'], 8)
        self.assertEqual(result['dma_sample_transitions'][0]['uncertainty_ticks'], 8)
        self.assertEqual(result['dma_issues'][0]['tick'], 2)

    def test_rejects_loss_and_unfinished_groups(self):
        base = {'clock_bits': 24, 'max_gap_ticks': 10, 'lost': 0,
                'events': [{'kind': 'group_start', 'group': 1, 'tick': 1}]}
        with self.assertRaises(ValueError):
            analyze(base)
        base['lost'] = 1
        with self.assertRaises(ValueError):
            analyze(base)

    def test_rejects_gap_and_bad_samples(self):
        base = {'clock_bits': 24, 'max_gap_ticks': 2, 'lost': 0,
                'events': [{'kind': 'dma_sample', 'busy': 1, 'tick': 1},
                           {'kind': 'dma_sample', 'busy': 0, 'tick': 4}]}
        with self.assertRaises(ValueError):
            analyze(base)
        base['events'][1]['tick'] = 2
        base['events'][1]['busy'] = True
        with self.assertRaises(ValueError):
            analyze(base)


if __name__ == '__main__':
    unittest.main()
