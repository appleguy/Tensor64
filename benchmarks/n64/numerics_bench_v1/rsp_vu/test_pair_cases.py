import unittest
from collections import Counter
from pair_cases import cases
from pair_images import header
from images import image


class PairTest(unittest.TestCase):
    def test_balanced_work(self):
        self.assertEqual(len(cases()),6)
        for case in cases():
            self.assertEqual(len(case.body),128)
            self.assertEqual(Counter(case.body),Counter(case.control))
            self.assertNotEqual(case.body,case.control)
            self.assertEqual(len(image(case.body)),1024)
        self.assertIn('#define VU_CASES 6',header())


if __name__=='__main__': unittest.main()
