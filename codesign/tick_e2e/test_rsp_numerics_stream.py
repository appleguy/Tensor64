import statistics
import unittest
from codesign.tick_e2e.rsp_numerics_stream import PARAMETERS, cycles_per_element


class RspNumericsStreamTest(unittest.TestCase):
    def test_brackets_reproduce_estimates_and_spread(self):
        self.assertEqual(len(PARAMETERS['cases']), 4)
        scale = PARAMETERS['cycles_per_count'] / (PARAMETERS['vector_lanes'] * PARAMETERS['vector_instruction_difference'])
        for name, case in PARAMETERS['cases'].items():
            self.assertEqual(len(case['samples']), 7)
            low = [(p['long'][0] - p['short'][1]) * scale for p in case['samples']]
            high = [(p['long'][1] - p['short'][0]) * scale for p in case['samples']]
            mids = [(a+b)/2 for a,b in zip(low,high)]
            self.assertEqual(cycles_per_element(name), statistics.median(mids))
            self.assertEqual(case['observed_bounds_cycles_per_element'], [min(low), max(high)])
            self.assertTrue(all(a <= cycles_per_element(name) <= b for a,b in zip(low,high)))

    def test_unknown_case_rejected(self):
        with self.assertRaises(ValueError):
            cycles_per_element('unknown')


if __name__ == '__main__':
    unittest.main()
