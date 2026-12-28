import unittest

from codesign.event_sim.t1_causal import PAGE, PI, SD, plan, savings


class PrefixTest(unittest.TestCase):
    def test_window_and_resident_skip(self):
        self.assertEqual(plan([0, 1, 2, 3], 4, {(4, 0)}, 2.5*PAGE/SD, 0),
                         [(4, 1), (4, 2)])
        self.assertEqual(plan([0], 4, set(), PAGE/SD, 0.001), [])

    def test_saves_only_exposed_demand(self):
        stage = {"sd_B": 2*PAGE, "pi_B": int(1.5*PAGE/SD*PI)}
        self.assertEqual(savings(stage, [(2, 2)], [(2, 1)]), (0, 0))
        used, saved = savings(stage, [(2, 2)], [(2, 2)])
        self.assertEqual(used, PAGE)
        self.assertAlmostEqual(saved, 0.5*PAGE/SD, places=7)
