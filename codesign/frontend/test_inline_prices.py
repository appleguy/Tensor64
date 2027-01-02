import unittest

from price_join import Prices


class InlinePricesTest(unittest.TestCase):
    def test_sources_and_missing(self):
        p = Prices({"unit_prices": {"known": {"us": 2.5, "source": "synthetic"},
                                    "unattributed": {"us": 3}}, "launches": {}})
        self.assertEqual(p.get("known"), 2.5)
        self.assertEqual(p.used["known"], (2.5, "synthetic"))
        self.assertIsNone(p.get("unattributed"))
        self.assertEqual(p.missing["unattributed"], 1)


if __name__ == "__main__":
    unittest.main()
