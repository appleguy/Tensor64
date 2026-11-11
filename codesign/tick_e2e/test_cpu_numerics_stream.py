import statistics
import unittest
from codesign.tick_e2e.cpu_numerics_stream import PARAMETERS, cycles_per_element


class CpuNumericsStreamTest(unittest.TestCase):
    def test_captured_stream_differences_reproduce_calibration(self):
        self.assertEqual(len(PARAMETERS['cases']), 18)
        for name, case in PARAMETERS['cases'].items():
            self.assertEqual(len(case['elapsed_count_pairs']), 7)
            values = [(long - short) * PARAMETERS['cycles_per_count'] / case['elements_difference']
                      for short, long in case['elapsed_count_pairs']]
            self.assertEqual(cycles_per_element(name), statistics.median(values))
            self.assertEqual(case['observed_range_cycles_per_element'], [min(values), max(values)])
            self.assertGreater(min(values), 0)

    def test_unknown_case_rejected(self):
        with self.assertRaises(ValueError):
            cycles_per_element('unknown')


if __name__ == '__main__':
    unittest.main()
