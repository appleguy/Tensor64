import unittest

from .analyze_capture_overlap import capture_intervals, intersection, length


class CaptureOverlapTest(unittest.TestCase):
    def test_interval_union_and_overlap(self):
        self.assertEqual(12, length([(0, 5), (3, 8), (10, 14)]))
        self.assertEqual(5, intersection([(0, 5), (3, 8), (10, 14)], [(4, 6), (11, 14)]))

    def test_chain_id_reuse_and_unmatched_end(self):
        rows = [(68, 6, 99), (65, 7, 100), (120, 0, 101),
                (67, 7, 110), (66, 7, 111), (121, 0, 112), (68, 7, 120)]
        capture = {'timestamped_events': [dict(event=str(code), id=str(ident), tick=str(tick), detail='0')
                                          for code, ident, tick in rows]}
        intervals, unmatched = capture_intervals(capture)
        self.assertEqual({'pi_expert_window_end': 1}, unmatched)
        self.assertEqual([('pi_shared_window', 1, 11, 7, '0'),
                          ('gemv_command_window', 2, 13, 0, '0'),
                          ('pi_expert_window', 12, 21, 7, '0')], intervals)


if __name__ == '__main__':
    unittest.main()
