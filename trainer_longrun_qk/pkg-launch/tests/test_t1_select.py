"""Synthetic T1 selection cases. No model files needed."""
import unittest

from experiments.t1_select import DOMAINS, choose, summarize


def arm(ce=6., top=.5, rare=20, zero=0, spread=0.):
    domains = dict.fromkeys(DOMAINS, ce)
    domains["dclm"] += spread
    domains["fineweb"] -= spread
    return dict(ce=ce, domains=domains, top4_share=top, below_one_pct=rare, zero=zero)


class SelectionTest(unittest.TestCase):
    def test_clear_and_tied(self):
        self.assertEqual(choose(arm(), arm(5.9))["main"], "layer")
        self.assertEqual(choose(arm(), arm())["main"], "pooled")

    def test_close_loss_with_substantial_balance_win(self):
        result = choose(arm(), arm(6.004, .41, 10))
        self.assertEqual((result["main"], result["secondary_mix"]), ("layer", "wiki16"))
        for other in (arm(6.004, .46, 10), arm(6.004, .41, 20), arm(6.004, .41, 10, 1)):
            self.assertEqual(choose(arm(), other)["main"], "pooled")

    def test_keep_both_on_tradeoff(self):
        for candidate in (arm(6.006, .41, 10), arm(6.004, .41, 10, spread=.02)):
            pair = choose(arm(), candidate)
            self.assertEqual((pair["main"], pair["secondary"], pair["secondary_mix"]),
                             ("pooled", "layer", "compass"))
        pair = choose(arm(), arm(5.99, spread=.04))
        self.assertEqual((pair["main"], pair["secondary"]), ("layer", "pooled"))

    def test_counts_use_two_denominators(self):
        r = [[65536, 65536, 65536, 65536 - 656 - 655, 656, 655] + [0] * 18] * 12
        s = summarize(dict(routes=r, targets=65536, by_domain=arm()["domains"], ce=6.))
        self.assertEqual((s["below_one_pct"], s["zero"]), (12 * 19, 12 * 18))
        self.assertAlmostEqual(s["top4_share"], 1 - 1311 / 262144)


if __name__ == "__main__":
    unittest.main()
