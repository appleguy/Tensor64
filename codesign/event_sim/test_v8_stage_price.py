"""Tests use made-up paired timestamps, including unsigned Count wrap."""
import unittest

from scripts.test_tinybrain_staging import fast_receipt, receipt
from scripts.tinybrain_staging_log import verify, verify_fast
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


def profiled(native=True):
    fixture = "tinybrain-stage-fast"
    return dict(panel(), target=fixture, state=fixture, rom_zhash=PINS[fixture],
                result=verify_fast(fast_receipt(native)))


class ProfilePrice(unittest.TestCase):
    def test_full_triplets(self):
        data = score(profiled())
        self.assertEqual(len(data["shapes"]), 15)
        for shape in data["shapes"].values():
            self.assertEqual([t["saved_fast"] for t in shape["triplets"]], [140, -80])
            self.assertEqual(shape["profile_cost_count"], 68 + 72)
            self.assertEqual(shape["pi_wait_saved_count"], 225 - 106)
            self.assertEqual(shape["staged_minus_fast_count"], -12.5)
            self.assertEqual(shape["fast_wins"], 1)

    def test_profile_rejects_mismatch(self):
        for key in ("lba", "total", "off"):
            p = profiled()
            p["result"]["cases"][2][key] += 1
            with self.assertRaises(ValueError):
                score(p)
        for key, nested in (("intervals", "fast_arm"), ("fast", "restored")):
            p = profiled()
            p["result"]["cases"][2][key][nested] += 1
            with self.assertRaises(ValueError):
                score(p)
        p = profiled()
        p["result"]["triplets"][1]["saved_fast"] += 1
        with self.assertRaises(ValueError):
            score(p)
        with self.assertRaises(ValueError):
            score(profiled(False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.303 / .312
