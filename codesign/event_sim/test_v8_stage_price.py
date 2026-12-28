"""Tests use made-up paired timestamps, including unsigned Count wrap."""
import unittest

from scripts.test_tinybrain_staging import receipt
from scripts.tinybrain_staging_log import verify
from .v6_stream_price import PINS, score


def panel(native=True):
    fixture = "tinybrain-staging"
    return dict(target=fixture, state=fixture, status="complete", evidence="physical-capture",
                readback_verified=True, sram_before="a", sram_after="a", rom_zhash=PINS[fixture],
                result=verify(receipt(native)))


class StagingPrice(unittest.TestCase):
    def test_signed_pairs(self):
        data = score(panel())
        for shape in data["shapes"].values():
            self.assertEqual(shape["staged_wins"], 2)
            self.assertEqual(shape["saved_count"], -82.5)
            self.assertEqual(shape["pi_share"], 144/700)
            self.assertEqual(sum(shape["mean"].values()), 700)
            self.assertEqual([r["saved"] for r in shape["pairs"]], [35,-200,35,-200])

    def test_mismatched_case_or_pair(self):
        for row, key in (("cases","lba"), ("pairs","saved"), ("cases","off")):
            p = panel()
            p["result"][row][2][key] += 1
            with self.assertRaises(ValueError):
                score(p)
        p = panel()
        p["result"]["cases"][1]["intervals"]["pi_wait"] += 1
        with self.assertRaises(ValueError):
            score(p)

    def test_no_fallback_prices(self):
        with self.assertRaises(ValueError):
            score(panel(False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.303
