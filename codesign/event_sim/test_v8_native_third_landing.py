import unittest

from .test_v8_native_width_overlap import fixture
from .v8_native_rdram import Policy
from .v8_native_third_landing import ThirdLanding
from .v8_native_width_overlap import Terms


class ThirdLandingTests(unittest.TestCase):
    def test_tiny_slot_retires_without_dropping_the_current_reader(self):
        calls, clocks = fixture([180, 120, 39, 70], slots=4000)
        args = (calls, clocks, {}, 0, Policy(check=1, reserve=0),
                "unmerged", Terms(), {}, 2)
        controls = ThirdLanding(*args, local_pi=True, extra_sectors=0)
        small = ThirdLanding(*args, local_pi=True, extra_sectors=39)
        before, after = controls.run(), small.run()
        self.assertEqual(controls.extra_issues, set())
        self.assertIn(2, small.extra_issues)
        self.assertEqual(after["rdram_peak"], 3)
        self.assertEqual(after["pi_sectors"], before["pi_sectors"])
        self.assertEqual(after["sd_sectors"], before["sd_sectors"])
        self.assertEqual(after["work"], before["work"])
