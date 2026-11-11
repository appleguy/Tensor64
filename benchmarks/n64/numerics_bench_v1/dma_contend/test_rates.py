import unittest
from rates import summarize
from test_verify import log


class RatesTest(unittest.TestCase):
    def test_rates_and_uncontended_sp_absent(self):
        result = summarize(log())
        self.assertEqual(result['0']['pi_bytes_per_count_median'], 65536 / 11)
        self.assertNotIn('sp_bytes_per_count_median', result['0'])
        self.assertEqual(result['1']['sp_bytes_per_count_median'], 8192 / 6)
        self.assertEqual(result['2']['pi_bytes_per_count_range'], [65536 / 11] * 2)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            summarize(log()[:-1])


if __name__ == '__main__':
    unittest.main()
