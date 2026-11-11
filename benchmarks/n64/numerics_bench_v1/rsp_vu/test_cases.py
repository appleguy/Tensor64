import unittest
from cases import FUNCTIONS, cases, vector


class CasesTest(unittest.TestCase):
    def test_words_and_controls(self):
        all_cases = cases(8)
        self.assertEqual(len({case.name for case in all_cases}), 2 * (len(FUNCTIONS) - 3) + 5)
        for case in all_cases:
            self.assertEqual(len(case.body), len(case.control))
            self.assertEqual(case.control, (0,) * 8)
            self.assertTrue(all(word >> 26 == 0x12 for word in case.body))
        self.assertEqual(vector('vmudh', 4, 1, 2), 0x4a020907)
        self.assertEqual(vector('vsar', 4, 0, 0, 8), 0x4b00011d)

    def test_rejects_invalid(self):
        for args in [('bad', 0, 0, 0, 0), ('vmulf', 32, 0, 0, 0), ('vrsq', 0, 0, 0, 16)]:
            with self.assertRaises(ValueError): vector(*args)
        for count in (0, 513):
            with self.assertRaises(ValueError): cases(count)


if __name__ == '__main__': unittest.main()
