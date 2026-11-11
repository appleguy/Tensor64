import unittest
from codesign.tick_e2e.sp_dma_count_spin import PARAMETERS, estimate_count


class DmaCountSpinTest(unittest.TestCase):
    def test_fits_within_median_observation_brackets(self):
        for direction, fit in PARAMETERS['directions'].items():
            self.assertEqual(len(fit['rows']), 10)
            for row in fit['rows']:
                estimate = estimate_count(direction, row['size'])
                self.assertLessEqual(row['median_lower_count'], estimate)
                self.assertLessEqual(estimate, row['median_upper_count'])
                self.assertEqual(len(row['samples']), 9)

    def test_rejects_outside_measured_domain(self):
        for direction, size in [('to_dmem', 7), ('from_dmem', 4097), ('unknown', 8)]:
            with self.assertRaises(ValueError):
                estimate_count(direction, size)

    def test_queue_observation(self):
        q = PARAMETERS['queue']
        self.assertEqual((q['full_after_second'], q['trials']), (31, 31))


if __name__ == '__main__':
    unittest.main()
