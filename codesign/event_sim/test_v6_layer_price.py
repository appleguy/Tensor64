"""Exercise V6QL timing with the public capture decoder and synthetic stamps."""
import unittest

from scripts.test_v6_qkv_layer import receipt, TARGET, runner
from .v6_stream_price import PINS, score


def capture(**kwargs):
    return dict(target=TARGET, state=TARGET, status="complete", evidence="physical-capture",
                readback_verified=True, sram_before="a", sram_after="a",
                result=runner.logs.verify(TARGET, receipt(**kwargs)), rom_zhash=PINS[TARGET])


class Price(unittest.TestCase):
    def test_matched_wall_and_preloads(self):
        self.assertEqual(runner.IMAGES[TARGET][1], PINS[TARGET])
        for early in (True, False):
            s = score(capture(early=early, origin=2**32-1412))
            self.assertEqual([c["ids"] for c in s["pairs"]], [[0,1],[3,2],[5,4],[6,7]])
            self.assertEqual(s["metrics"]["saved_total"], 0)
            self.assertEqual(s["metrics"]["saved_with_maintenance"], 30)
            self.assertEqual(s["metrics"]["r_total"], 44000)
            self.assertEqual(s["metrics"]["r_append_poll"], 200)
            for arm in "fr":
                d = s["diagnostic"][arm]
                self.assertEqual(sum(d["parts"].values()), 14000)
                self.assertEqual(sum(d["qkv"]["parts"].values()), 30000)
                self.assertEqual(sum(x["size"] for x in d["o_pi"]), 312576)
                self.assertEqual([x["band"] for x in d["o_pi"] if x["cache_lines"]],
                                 [4,8] if arm=="r" else list(range(1,12)))
                self.assertEqual(d["busy"], 10 if early else 13)

    def test_scope(self):
        with self.assertRaises(ValueError):
            score(capture(physical=False))
        for key in ("o_mask", "qkv", "after_qkv", "o_lines"):
            c = capture()
            c["result"]["cases"][5][key] -= 1
            with self.assertRaises(ValueError):
                score(c)
        c = capture()
        c["result"]["cases"][8]["pi"][-1]["bytes"] -= 1
        with self.assertRaises(ValueError):
            score(c)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.247
