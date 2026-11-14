import unittest

from verify_logs import check_visits


class VisitLogTest(unittest.TestCase):
    def test_requires_both_matching_well_formed_visits(self):
        good = {'visits': '2', 'output_crc': '0123abcd',
                'output_crc_visit1': '0123abcd'}
        check_visits(good)
        for change in ({'visits': '1'}, {'output_crc_visit1': '0123abce'},
                       {'output_crc': 'invalid!'}, {'output_crc_visit1': None}):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_visits({**good, **change})
        with self.assertRaises(KeyError):
            check_visits({'visits': '2', 'output_crc': '0123abcd'})


if __name__ == '__main__':
    unittest.main()
