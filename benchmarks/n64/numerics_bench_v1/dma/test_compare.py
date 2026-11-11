import unittest
from compare import compare
from test_verify import log


class CompareTest(unittest.TestCase):
    def test_repeat_and_counter_wrap(self):
        rows = compare([log(), log()])
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[0]['median_counts'], [11, 11])
        self.assertEqual((rows[0]['sample_min_count'], rows[0]['sample_max_count']), (11, 11))

    def test_reject_bad_capture(self):
        for captures in ([log()], [log(), log()[:-1]]):
            with self.assertRaises(ValueError):
                compare(captures)


if __name__ == '__main__':
    unittest.main()
