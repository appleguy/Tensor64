import unittest

from codesign.planner.score_n1_slots import ORACLE_ZHASH, POSITIONS, TICKS_PER_MS, score


def fixture():
    arms = ("P062", "P060", "P060", "P062")
    times = (440, 443, 452, 448)
    forecasts = {}
    results = []
    for arm, ms in zip(arms, times, strict=True):
        slots = int(arm[1:])
        total = 440 if slots == 62 else 442
        forecasts[arm] = {
            str(pos): dict(total_ms=total, pi_ms=67 + total - 440, rsp_ms=187,
                           sd_ms=0, other_ms=186, loader_bytes=20_000)
            for pos in POSITIONS
        }
        samples = [
            dict(pos=pos, id=pos + 1, crc="0123abcd", token_ticks=ms * TICKS_PER_MS,
                 cart_bytes=20_001, dma_ticks=TICKS_PER_MS, busy_ticks=2 * TICKS_PER_MS,
                 bursts=3, profile={})
            for pos in POSITIONS
        ]
        results.append(dict(arm=arm, oracle_zhash=ORACLE_ZHASH, tokens=64, steps=58,
                            samples=samples, vi={}, kept={}, sd={}, place={}, slots={}, slot_map={}))
    return results, forecasts


class SlotsScoreTests(unittest.TestCase):
    def test_abba_pairs_use_outer_controls(self):
        results, forecasts = fixture()
        report = score(results, forecasts)
        group = report["slot_penalty_60_minus_62"]["P"]
        self.assertEqual([pair["observed"]["total_ms"] for pair in group["pairs"]], [3, 4])
        self.assertEqual(group["observed"]["total_ms"], 3.5)
        self.assertEqual(group["wall_residual_ms"], 1.5)
        self.assertEqual(group["loader_residual_bytes"], 0)
        self.assertEqual(report["boots"][0]["observed"]["service_gap_ms"], 1)

    def test_mismatched_inputs_rejected(self):
        results, forecasts = fixture()
        results[1]["samples"][0]["crc"] = "ffffffff"
        with self.assertRaisesRegex(ValueError, "token/CRC"):
            score(results, forecasts)

    def test_out_of_order_boots_rejected(self):
        results, forecasts = fixture()
        with self.assertRaisesRegex(ValueError, "ABBA"):
            score([results[i] for i in (0, 1, 3, 2)], forecasts)

    def test_missing_prediction_position_rejected(self):
        results, forecasts = fixture()
        del forecasts["P062"]["6"]
        with self.assertRaisesRegex(ValueError, "forecast positions"):
            score(results, forecasts)


if __name__ == "__main__":
    unittest.main()
