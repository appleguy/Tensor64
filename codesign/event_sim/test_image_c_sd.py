import unittest

from .image_c_sd import (
    Costs, EXPERT_BYTES, GATE_BAND_BYTES, JOB_BYTES, PI_CHUNK_BYTES, RING_SLOTS,
    compare, probe_rate_control, replay_observed, ticks,
)


class ImageCSD(unittest.TestCase):
    def test_ring_credits_require_observation_and_pi_is_nonpreemptive(self):
        result = compare(Costs(40, 2, 3, 7, 200), background_bytes=PI_CHUNK_BYTES + 8)
        for mode in ("full_bundle", "per_band"):
            arm = result[mode]
            count = 0
            for start, _, issued in arm["issue_spans"]:
                count += issued
                self.assertLessEqual(count - sum(t <= start for t in arm["observed_at"]), RING_SLOTS)
            self.assertEqual(count, 153)
            self.assertEqual(arm["issue_spans"][0][2], 63)
            self.assertEqual(sum(x[2] for x in arm["expert_pi"]), EXPERT_BYTES)
            self.assertEqual([x[2] for x in arm["background_pi"]], [PI_CHUNK_BYTES, 8])
            self.assertTrue(all(m <= o for m, o in zip(arm["media_done"], arm["observed_at"])))
            for start, end, _ in arm["poll_spans"]:
                for ps, pe, _ in arm["expert_pi"] + arm["background_pi"]:
                    self.assertTrue(end <= ps or pe <= start)
        self.assertLess(result["per_band"]["consumer_data_ready"][0],
                        result["full_bundle"]["consumer_data_ready"][0])

    def test_observed_batch_and_cross_descriptor_cuts(self):
        observed = [100] * 6 + [500] * 56 + [10000] * 91
        result = replay_observed(observed, bands=(GATE_BAND_BYTES, EXPERT_BYTES - GATE_BAND_BYTES))
        self.assertEqual(result["band_sd_observed"], [500, 10000])
        self.assertEqual(result["bundle_observed"], 10000)
        self.assertEqual(result["full_bundle"]["consumer_data_ready"][0]
                         - result["per_band"]["consumer_data_ready"][0], 9500)
        with self.assertRaises(ValueError):
            replay_observed(observed[::-1])

    def test_observed_probe_terminal_has_no_second_poll_charge(self):
        result = probe_rate_control()
        self.assertEqual(result["band_sd_observed"][0], ticks(7 * 12625 / 16))
        self.assertEqual(result["bundle_observed"], ticks(153 * 12625 / 16))
        self.assertFalse(result["consumer_priced"])

    def test_consumer_backpressure_releases_two_buffers(self):
        band = JOB_BYTES
        bands = (band, band, band, EXPERT_BYTES - 3 * band)
        work = (100000, 100000, 100000, 100000)
        result = replay_observed([0] * 153, bands=bands, consumer_ticks=work)["per_band"]
        self.assertGreater(result["consumer_data_ready"][2], result["consumer_end_known_work"][0])
        self.assertEqual(result["known_wall"], result["consumer_end_known_work"][-1])
