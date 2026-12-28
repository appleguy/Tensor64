"""Synthetic timing and handback checks for the CPU-only Q4 band scorer."""
import unittest

from scripts.test_tinybrain_q4_bands_log import sample, verify
from .v8_q4_bands import HZ, score
from .v6_stream_price import PINS


def receipts():
    rows = sample()
    # Distinct signed savings ensure the scorer keeps every triplet in time order.
    for i, arm in enumerate("srwrwsswrwrs"):
        ticks = {"s": [100, 200, 180, 900], "r": [80, 90, 95, 140],
                 "w": [70, 180, 130, 100]}[arm][i // 3]
        rows[i+2] = rows[i+2].replace("end=3,", f"end={ticks},").replace("work=3,", f"work={ticks},")
    common = dict(status="complete", evidence="physical-capture", readback_verified=True,
                  sram_before="same", sram_after="same")
    target = "tinybrain-q4-bands"
    return (dict(common, action="capture", result=verify(rows), target=target, state=target,
                 terminal=rows[-1], revision={}, rom_zhash=PINS[target]),
            dict(common, action="restore", result=dict(idle=True), target="idle",
                 terminal="SAVE_DMA_COMPLETE,DONE"))


class Bands(unittest.TestCase):
    def test_comparisons_use_matched_groups(self):
        result = score(*receipts())
        self.assertEqual(result["paired"]["s_to_w"]["saved_count"], [30, 20, 50, 800])
        self.assertEqual(result["metrics"]["s_to_w_median_s"], 40 / HZ)
        self.assertEqual(result["metrics"]["r_to_w_wins"], 2)
        self.assertEqual(result["metrics"]["compared_words"], 66516)

    def test_physical_and_idle(self):
        for i, field, val in ((0, "evidence", "emulated"), (0, "rom_zhash", "other"),
                              (1, "terminal", "failed"), (1, "sram_after", "changed")):
            pair = receipts()
            pair[i][field] = val
            with self.assertRaises(ValueError):
                score(*pair)

    def test_unverified_timing(self):
        pair = receipts()
        pair[0]["result"]["cases"][1]["work"] += 1
        with self.assertRaises(ValueError):
            score(*pair)
