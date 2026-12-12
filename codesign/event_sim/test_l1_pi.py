import unittest
from .l1_pi import check_readbacks, DEFAULT, PROFILES, COUNT_HZ


class ProfileTests(unittest.TestCase):
    def test_adopted(self):
        self.assertEqual(DEFAULT, "e3fix")
        self.assertEqual(COUNT_HZ, 46_875_000)
        p = PROFILES[DEFAULT]
        self.assertEqual(p.dom1, (5, 3, 15, 0))
        self.assertEqual(p.service(22_860_000), COUNT_HZ)
        self.assertEqual(PROFILES["e3fix_sweep"].service(2**25), 68_845_637)
        self.assertEqual(PROFILES["stock"].dom1, (5, 4, 15, 0))
        self.assertLess(abs(PROFILES["stock"].service(65536) - 157854), 40)
        with self.assertRaises(ValueError):
            p.service(1031)

    def test_regression(self):
        fast = [5, 3, 15, 0]
        # Fabricated fields for validation tests, never a console receipt.
        row = dict(entry=fast, after_sd=fast, timed_start=fast, timed_end=fast,
                   gateware="E3fix-ceea59df", exact_compare=True,
                   pi_error=False, median_ticks_64k_idle=134465)
        check_readbacks(row)
        for bad in [dict(entry=None), dict(after_sd=[64,18,7,3]),
                    dict(timed_end=[5,4,15,0]), dict(timed_start=[5,2,15,0]),
                    dict(exact_compare=False), dict(pi_error=True),
                    dict(gateware="stock"), dict(median_ticks_64k_idle=207336)]:
            with self.assertRaises(ValueError):
                check_readbacks(row | bad)
        with self.assertRaises(ValueError):
            check_readbacks(row | {"gateware": "stock"}, "stock")
