import unittest

from .vi_score import phase, interaction


class BeamTest(unittest.TestCase):
    def test_wrap_and_interior(self):
        def span(start, end):
            return phase(dict(start_current=start, end_current=end), 146, 402, 525)
        self.assertEqual(span(196,324), "active")
        self.assertEqual(span(430,32), "blank")
        self.assertEqual(span(430,146), "edge")
        self.assertEqual(span(0,402), "edge")
        self.assertEqual(span(400,402), "edge")
        self.assertEqual(span(146,401), "active")

    def test_interaction_removes_both_offsets(self):
        self.assertEqual(interaction(dict(high_196=117, low_196=103,
                                          high_430=109, low_430=100)), 5)
