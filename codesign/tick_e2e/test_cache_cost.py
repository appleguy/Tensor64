from collections import Counter
import unittest

from codesign.tick_e2e import joint_cache as jc

from codesign.tick_e2e.cache_cost import Interval, choice, loop_issue_floor, price, subset_visits, work


class TestCost(unittest.TestCase):
    def test_shared_plan_tails_and_read_direction(self):
        lo = 0x80010000
        replay = jc.Replay()
        replay.acquire(jc.Lease("loan", lo, lo + 48))
        replay.begin(jc.Dma(1, "loan", lo + 8, 24))
        replay.join(1)
        replay.begin(jc.Dma(2, "loan", lo + 32, 4, writes_ram=False))
        replay.join(2)
        observed = work(replay.finish())
        self.assertEqual(observed["BEFORE_WRITE", "WBINV"], 2)
        self.assertEqual(observed["AFTER_WRITE", "INV"], 2)
        self.assertEqual(observed["BEFORE_READ", "WB"], 1)
        self.assertEqual(observed["AFTER_READ", "fence"], 1)
        self.assertEqual(observed["AFTER_READ", "span"], 0)
        self.assertIsNone(price(observed, {("BEFORE_WRITE", "WBINV"): Interval(1, 2)}))
        prices = dict.fromkeys(observed, Interval(1, 2))
        self.assertEqual(price(observed, prices), Interval(12, 24))

    def test_interval_choice_and_histogram(self):
        self.assertEqual(choice(Interval(15, 16), Interval(2, 10)), "incumbent")
        self.assertEqual(choice(Interval(2, 10), Interval(15, 16)), "candidate")
        self.assertIsNone(choice(Interval(2, 10), Interval(10, 16)))
        self.assertEqual(subset_visits(Counter({16: 2, 32: 3, 512: 1}), 3), (64, 576))
        with self.assertRaises(ValueError):
            subset_visits({16: 2}, 3)
        self.assertEqual(loop_issue_floor(6, 2, body=4, skipped_first=1, issues_per_tick=2), 11)

if __name__ == "__main__":
    unittest.main(verbosity=2)
