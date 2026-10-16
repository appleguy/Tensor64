import unittest
from experiments.t64_quality.scorecard_report_v1 import if_checks


class T(unittest.TestCase):
    def test_if_checks(self):
        g = lambda i, t: {"id": i, "continuation": t}
        self.assertTrue(if_checks(g("EF128-033", " Blue. "))["only_blue"])
        self.assertFalse(if_checks(g("EF128-033", "The color blue is nice"))["only_blue"])
        self.assertTrue(if_checks(g("EF128-031", "Rain falls because clouds get heavy."))["one_sentence"])
        self.assertFalse(if_checks(g("EF128-036", "No. Sorry. Bye."))["two_sentences"])
        self.assertFalse(if_checks(g("EF128-035", "It blocks the Moon"))["no_moon"])
        self.assertTrue(if_checks(g("EF128-032", "a; b; c"))["three_semicolon_items"])

if __name__ == "__main__":
    unittest.main()
