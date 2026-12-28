"""Synthetic receipt tests for signed split pricing and the native replay interface."""
import unittest

from scripts.test_v6_split_checkpoint import TARGET, receipt, runner
from .v6_pi_lookahead import SplitProbe
from .v6_split_price import PIN, prices, score


def capture(physical=True):
    return dict(target=TARGET, state=TARGET, status="complete", evidence="physical-capture",
                sram_before="same", sram_after="same", readback_verified=True,
                rom_zhash=PIN, result=runner.logs.verify(TARGET, receipt(physical)))


class SplitPrice(unittest.TestCase):
    def test_setup_and_join_partition(self):
        self.assertEqual(runner.IMAGES[TARGET][1], PIN)
        result = score(capture())
        details = result["details"]
        self.assertEqual(details["controls"], [10, 11])
        self.assertEqual([p["ids"] for p in details["paired"]["pairs"] if p["included"]],
                         [[2, 3], [5, 4], [7, 6], [8, 9]])
        self.assertEqual(result["metrics"]["hits"], 2)
        self.assertEqual(result["metrics"]["steady_hits"], 1)
        for scenario, clock in result["clocks"].items():
            # Only case 3 is a retained hit with an idle terminal. Its 5
            # Count high join belongs to the donor, outside this clock.
            self.assertEqual(details["components"][scenario]["clear_low_cases"], [3])
            self.assertEqual(SplitProbe(**clock), SplitProbe(probe=15, low_to_len=20,
                             low_lead=35, low_join=55, first_work=100))

    def test_penalty_and_no_negative_credit(self):
        rows = score(capture())["details"]["observations"]
        s, c = rows[2], rows[3]
        controls = [dict(work=180), dict(work=190)]
        hits = [dict(c, body=207), dict(c, body=217), dict(c, body=231, terminal_busy=True, low_join=3000)]
        nominal, terms = prices([s]*3, hits, controls, False)
        cautious, _ = prices([s]*3, hits, controls, True)
        self.assertEqual(terms["split_body"], 15)
        self.assertEqual((nominal["probe"], cautious["probe"]), (30, 35))
        self.assertEqual((nominal["low_join"], cautious["low_join"]), (55+17, 55+31))
        reduced, _ = prices([s], [dict(c, body=180)], [dict(work=240)], False)
        self.assertEqual((reduced["probe"], reduced["low_join"]), (15, 55))
        with self.assertRaises(ValueError):
            prices([s], [hits[-1]], controls, False)

    def test_rejects_fallback_invalid_receipt_and_altered_clocks(self):
        with self.assertRaises(ValueError):
            score(capture(False))
        for field, bad in (("state", "idle"), ("evidence", "offline-replay"), ("rom_zhash", "other"),
                           ("readback_verified", False), ("sram_after", "different")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                score(dict(capture(), **{field: bad}))
        for key, part in (("high_wr", "pi"), ("ack_mid", "pi"), ("low_join", "pi"),
                          ("seam", "stamp"), ("pi_bad", "check"), ("work", None), ("hit", None)):
            cap = capture()
            c = cap["result"]["cases"][3]
            (c if part is None else c[part])[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(cap)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.148
