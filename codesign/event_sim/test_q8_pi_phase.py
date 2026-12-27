import unittest

from .q8_pi_phase import PAIR_BYTES, from_capture, forecast


def matched_capture():
    return {
        "mode": "image_c",
        "timing_usable": True,
        "vi_config": {"start": 146, "end": 402, "v_sync": 525},
        "by_phase": {
            "active": {
                "off_count": 101360.5, "on_count": 101367.5,
                "planes": {"weights": [95403, 95371, 95371, 95313],
                           "scales": [6010, 5996, 5997, 5995]},
            },
            "blank": {
                "off_count": 94920.5, "on_count": 94894.5,
                "planes": {"weights": [89244, 89263, 89234, 89307],
                           "scales": [5645, 5647, 5645, 5645]},
            },
        },
    }


class PhasePI(unittest.TestCase):
    def test_effective_delay_is_opt_in_and_keeps_pure_phase_rates(self):
        result = matched_capture()
        baseline = forecast(result)
        alternate = forecast(result, effective_delays=(0, 3000))
        for base, placement, sign in zip(baseline["placements"], alternate["placements"], (1, -1)):
            control, shifted = placement.pop("effective_vi_service")
            self.assertEqual(placement, base)
            self.assertEqual(control["immediate"], base["immediate"])
            self.assertGreater(sign * (shifted["immediate"]["pi_count"]
                                       - base["immediate"]["pi_count"]), 0)
        law = from_capture(result)
        delayed = law.with_effective_delay(3000)
        for position in (34, 178):
            self.assertEqual(law.pair(position), delayed.pair(position))
        with self.assertRaises(ValueError):
            law.with_effective_delay(-1)

    def test_recovers_pure_phase_pairs_without_charging_the_gap_as_pi(self):
        for on, active, blank in ((False, 101360.5, 94920.5), (True, 101367.5, 94894.5)):
            law = from_capture(matched_capture(), recorder_on=on)
            self.assertAlmostEqual(law.pair(178)["pi_count"], active)
            self.assertAlmostEqual(law.pair(34)["pi_count"], blank)
            self.assertAlmostEqual(law.pair(34)["elapsed_count"] - blank, 584)

    def test_mixed_forecasts_count_all_groups_and_keep_direction(self):
        active, blank = forecast(matched_capture())["placements"]
        for arm, order, total in ((active, ["active", "blank"], 97948),
                                  (blank, ["blank", "active"], 97921)):
            pair = arm["immediate"]
            self.assertEqual(round(pair["pi_count"]), total)
            spans = pair["weights"]["data_segments"]
            self.assertEqual([seg["phase"] for seg in spans], order)
            self.assertAlmostEqual(sum(seg["groups"] for seg in spans), PAIR_BYTES[0]/128)
        self.assertEqual(round(active["extra_count_to_wait"]), 44652)
        self.assertEqual(blank["wait_count"], 0)

    def test_wrap_keeps_blank_and_waiting_does_not_help_for_matched_placement(self):
        law = from_capture(matched_capture())
        pair = law.pair(500)
        self.assertTrue(all(s["phase"] == "blank" for s in pair["weights"]["data_segments"]))
        self.assertAlmostEqual(pair["pi_count"], 94920.5)
        for position in range(146, 402):
            self.assertGreater(law.placement(position)["extra_count_to_wait"], 0)
        with self.assertRaises(ValueError):
            law.request(112, 6145)
