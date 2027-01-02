import unittest

from score_plan import score
from test_places import MACHINE, small


def priced():
    price = dict(source="t", sd_clock_mhz=100, pi=dict(default=dict(rate_MBps=50., fixed_us=20., handover_us=0., irq_us=None, cpu_us=5.)),
                 sd=dict(default=dict(rate_MBps=40., fixed_us=300., jump_us=100., cpu_us=0.)))
    return dict(work=small(), machine={**MACHINE, "build_prices": dict(t=price)}, build="t", prompt_positions=3, words=3, start="cold")


class ScorePlan(unittest.TestCase):
    def test_one_plan_is_timed_and_a_program_that_can_do_less_is_not_faster(self):
        given = priced()
        free = score(given, [4, 4, 0, [], 1, {}, 0, False])
        held = score(given, [4, 4, 0, [], 1, {}, 0, False], {"queued": False, "one_block_ahead": True})
        self.assertEqual(len(free["words_ms"]), 3)
        self.assertAlmostEqual(sum(free["words_ms"]), free["whole_ms"])
        self.assertGreaterEqual(held["whole_ms"], free["whole_ms"])
        self.assertEqual(given["machine"]["build_prices"]["t"]["pi"]["default"].get("queued"), None)      # the price list is not changed

    def test_an_option_that_is_not_offered_stops_it(self):
        with self.assertRaises(ValueError):
            score(priced(), [4, 4, 0, [], 1, {"no such choice": "x"}, 0, False])


if __name__ == "__main__":
    unittest.main()
