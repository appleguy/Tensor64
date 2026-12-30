import unittest

from .v8_tile_replay import attention_exposure, expert_exposure, reconcile_observed, rolling_population


class TileExposure(unittest.TestCase):
    def test_rolling_sd_crosses_activation_but_first_down_pi_starts_cold(self):
        model = {"expert_layers": [{"layer": 0,
                                   "packets": [{"role": role} for role in ("gate", "up", "down")],
                                   "roles": {role: {"padded_bytes": 10} for role in ("gate", "up", "down")}}]}
        ring = dict.fromkeys(("posted", "ready", "pi", "use", "release"), 3)
        ring.update(bytes=30, ahead=2)
        phase = {"ring": ring, "rpi": {"early": 1}}
        batches = [(0, 0, 0, 1, "bypass"), (0, 0, 1, 1, "fill")]
        self.assertEqual(rolling_population(batches, model, phase)["batches"], 1)
        phase["rpi"]["early"] = 2
        with self.assertRaisesRegex(ValueError, "lifetimes disagree"):
            rolling_population(batches, model, phase)

    def test_bypass_uses_only_predecessor_in_same_batch(self):
        geometry = {"layer": 0, "packets": [{"role": "gate"}, {"role": "down"}],
                    "roles": {"gate": {"padded_bytes": 10}, "down": {"padded_bytes": 10}}}
        rates = dict(sd_ticks_per_byte=1, sd_submit_ticks=1,
                     pi_ticks_per_byte=1, pi_control_ticks=1)
        schedule = {"experts": []}
        model = {"expert_layers": [geometry]}
        first, second = expert_exposure([(0, 0, 0, 1, "bypass"), (1, 0, 0, 3, "bypass")],
                                        model, schedule, rates, {"gate": 4, "down": 7})
        self.assertEqual([first["sd_exposed_ticks"], second["sd_exposed_ticks"]], [16, 10])
        self.assertEqual([first["pi_ticks"], second["pi_ticks"]], [22, 22])

    def test_final_layer_kv_only_then_query_and_output(self):
        geometry = {role: {"bands": 1, "padded_bytes": 10} for role in ("q", "k", "v", "o")}
        rows = attention_exposure((1, 2), {"layers": 2, "attention": [geometry, geometry]},
                                  {"attention_runs": [], "chunks": []}, 1,
                                  dict.fromkeys(geometry, 10))
        self.assertEqual([(row["calls"], row["exposed"]) for row in rows], [(6, 60), (2, 20)])
        single = attention_exposure((3,), {"layers": 2, "attention": [geometry, geometry]},
                                    {"attention_runs": [], "chunks": []}, 1,
                                    dict.fromkeys(geometry, 10))
        self.assertEqual([(row["calls"], row["exposed"]) for row in single], [(8, 80)])
        with self.assertRaisesRegex(ValueError, "one whole prompt"):
            attention_exposure((1, 1, 1), {}, {}, 1, {})

    def test_mixed_slots_keep_down_sd_for_prefix_hit_and_fill(self):
        geometry = {"layer": 0, "packets": [{"role": "gate"}, {"role": "down"}],
                    "roles": {"gate": {"padded_bytes": 10}, "down": {"padded_bytes": 20}}}
        rates = dict(sd_ticks_per_byte=1, sd_submit_ticks=1,
                     pi_ticks_per_byte=1, pi_control_ticks=1)
        batches = [(0, 0, 0, 1, "prefix_hit"), (0, 0, 1, 1, "prefix_fill"),
                   (0, 0, 2, 1, "hit")]
        replay = expert_exposure(batches, {"expert_layers": [geometry]},
                                 {"experts": [{"layer": 0, "chunks": []}]},
                                 rates, {"gate": 100, "down": 7})
        traffic = {r["residence"]: (r.get("sd_bytes", 0), r["pi_bytes"]) for r in replay}
        self.assertEqual(traffic, {"bypass": (40, 40), "fill": (10, 10), "hit": (0, 40)})
        self.assertEqual(replay[0]["sd_exposed_ticks"], 40)

    def test_observed_reversal_keeps_serial_baseline(self):
        def capture(ticks, singleton, rolling):
            return dict(hz=1000, ids=dict(prefill=7, stop=1, total=ticks), phases=[
                dict(i=0, ticks=0),
                dict(i=1, ticks=ticks, sd_calls=2, sd_bytes=100, calls=2, pi_bytes=100,
                     rail=dict(sd=singleton+rolling, select=1, pi=1),
                     singleton={"wait": singleton}, ring={"wait": rolling}),
            ])

        forecast = dict(sd_ticks_per_byte=1, sd_submit_ticks=1, pi_ticks_per_byte=1,
                        pi_control_ticks=1, serial_delta_ms=10, causal_incumbent="32+1")
        result = reconcile_observed(capture(100, 40, 10), capture(90, 10, 20), forecast)
        self.assertEqual(result["prefill_residual_ms"], -20)
        second = result["first_thirty_two"]["prefill"]
        self.assertEqual(second["serial_rail_ms"], 204)
        self.assertEqual(second["exposure_ms"]["sd_other"], 0)
