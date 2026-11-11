import unittest
from analysis import summarize


class AnalysisTest(unittest.TestCase):
    def test_paired_wrap_and_negative_noise(self):
        result = summarize([((250, 3), (250, 5)), ((0, 10), (0, 8)),
                            ((1, 4), (1, 7))], counter_bits=8)
        self.assertEqual(result, {"median": 2, "min": -2, "max": 3,
                                  "count": 3, "samples": [2, -2, 3]})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize([((0, 256), (0, 1))], counter_bits=8)


if __name__ == '__main__':
    unittest.main()
