"""Trained ROM timing must match its baseline unless drift is explicit."""
import unittest

from scripts.g3_pi_timing import FAST, SLOW, check_extra_flags, check_timing, manifest_timing


class PiTimingTest(unittest.TestCase):
    def test_baselines_and_override(self):
        self.assertEqual(manifest_timing({'pi_fast': {'enabled': True, 'dom1': FAST}}), FAST)
        self.assertEqual(manifest_timing({}), SLOW)
        check_timing(FAST, FAST)
        with self.assertRaisesRegex(ValueError, 'differs from baseline'):
            check_timing(SLOW, FAST)
        check_timing(SLOW, FAST, allow_drift=True)
        with self.assertRaises(ValueError):
            manifest_timing({'pi_fast': {'enabled': True, 'dom1': [5, 4]}})
        with self.assertRaises(ValueError):
            manifest_timing({'build_flags': ['-DX5V6_PI_FAST=1']})
        with self.assertRaises(ValueError):
            check_extra_flags('-UX5V6_PI_FAST')


if __name__ == '__main__':
    unittest.main()
