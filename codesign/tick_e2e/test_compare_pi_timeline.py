import unittest

from .compare_pi_timeline import idle_gaps, physical_phases


class PhysicalPiTimelineTest(unittest.TestCase):
    def test_token127_capture_has_one_compute_startup_gap(self):
        rows, token_ms = physical_phases()
        self.assertEqual(len(rows), 20)
        self.assertAlmostEqual(sum(e - s for *_, s, e in rows), 714.309, places=2)
        self.assertEqual([g[1] for g in idle_gaps(rows)], [44.38])
        self.assertAlmostEqual(token_ms, 783.7048, places=3)


if __name__ == '__main__':
    unittest.main()
