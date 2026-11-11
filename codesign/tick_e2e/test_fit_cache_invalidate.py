import json
import unittest
from fractions import Fraction
from pathlib import Path

from .fit_cache_invalidate import fit


class CacheCalibrationTest(unittest.TestCase):
    def test_affine_fit(self):
        intercept, slope = fit({64: Fraction(111), 256: Fraction(171), 512: Fraction(251)})
        self.assertEqual(intercept, 91)
        self.assertEqual(slope, Fraction(5, 16))
        self.assertEqual(intercept + slope * 128, 131)

    def test_record_preserves_out_of_sample_scope(self):
        record = json.loads(Path(__file__).with_name('cache_invalidate_primitive_calibration.json').read_text())
        self.assertNotIn(record['heldout_size_bytes'], record['training_sizes_bytes'])
        self.assertTrue(any(row['bytes'] == 128 and row['capture'] == 'guest-1' for row in record['heldout']))
        self.assertLess(record['max_relative_error'], .03)
        self.assertIn('not a full event service price', record['limitation'])
        self.assertIn('guest-0.log', record['train_log'])
        self.assertIn('guest-1.log', record['heldout_log'])


if __name__ == '__main__':
    unittest.main()
