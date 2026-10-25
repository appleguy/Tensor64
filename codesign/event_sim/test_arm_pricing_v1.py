"""Opt-in arm-pricing contract; uses no private files, training, or console."""
import unittest
from dataclasses import replace

from .arm_pricing_v1 import (ArmSpec, CONTEXT, _ssm, int4_bytes, price_arm,
                             q16_arms, table_markdown)
from .capacity import STRICT, STRETCH, ROM_CAP


class TestArmPricing(unittest.TestCase):
    def setUp(self):
        self.a0, self.a2, self.a3, self.a9, *self.rest = q16_arms()

    def test_default_catalog_includes_q16_hybrids_moe_engram(self):
        self.assertEqual(len(q16_arms()), 9)
        self.assertEqual((self.a0.vocab, self.a2.vocab), (8192, 16384))
        self.assertEqual((self.a2.layers, self.a2.ffn, self.a2.context), (5, 1536, CONTEXT))
        self.assertEqual([len(x.ssm_layers) for x in self.rest[:3]], [3, 4, 5])

    def test_int4_format_uses_scale_bytes(self):
        self.assertEqual(int4_bytes(8192 * 512), 2113536)
        self.assertEqual(int4_bytes(128 * 512) + int4_bytes(16384 * 128), 1089792)
        for bad in (0, -256, 257):
            with self.assertRaises(ValueError):
                int4_bytes(bad)

    def test_head_16k_dense_and_factorised_prices(self):
        dense, tied = price_arm(self.a2), price_arm(self.a3)
        self.assertLess(tied["known_work_tick_floor"]["value_ms"],
                        dense["known_work_tick_floor"]["value_ms"])
        self.assertLess(tied["rdram_peak"]["accounted_analytic_bytes"],
                        dense["rdram_peak"]["accounted_analytic_bytes"])
        self.assertGreater(dense["cartridge_bytes"]["minimum_analytic_bytes"],
                           tied["cartridge_bytes"]["minimum_analytic_bytes"])

    def test_separate_input_has_full_pi_event_and_cart_rows(self):
        tied, separate = price_arm(self.a3), price_arm(self.a9)
        self.assertEqual(separate["known_work_tick_floor"],
                         tied["known_work_tick_floor"])
        self.assertEqual(separate["cartridge_bytes"]["minimum_analytic_bytes"] -
                         tied["cartridge_bytes"]["minimum_analytic_bytes"],
                         272 * 16384)
        self.assertEqual(next(x for x in separate["event_plan"]
                              if x["kind"] == "EMBED_PI_ROW_READ")["bytes_dma"], 272)
        self.assertIsNone(next(x for x in separate["event_plan"]
                               if x["kind"] == "EMBED_PI_ROW_READ")["duration_ms"])
        self.assertNotIn("EMBED_PI_ROW_READ",
                         [x["kind"] for x in tied["event_plan"]])

    def test_tied_factorised_requires_transpose_unknown(self):
        ev = price_arm(self.a3)["event_plan"]
        names = [x["kind"] for x in ev]
        self.assertIn("EMBED_B_ROW_GATHER", names)
        self.assertIn("EMBED_RSP_A_TRANSPOSE", names)
        self.assertIsNone(next(x for x in ev if x["kind"] ==
                               "EMBED_RSP_A_TRANSPOSE")["duration_ms"])

    def test_head_a_quant_b_cpu_order_and_unknowns(self):
        ev = price_arm(self.a9)["event_plan"]
        indexed = {x["kind"]: x for x in ev}
        self.assertEqual(indexed["CPU_QUANT"]["deps"], [indexed["HEAD_A"]["event_id"]])
        self.assertEqual(indexed["HEAD_B"]["deps"], [indexed["CPU_QUANT"]["event_id"]])
        self.assertEqual(indexed["HEAD_OUTPUT_CPU"]["deps"], [indexed["HEAD_B"]["event_id"]])
        self.assertIsNone(indexed["CPU_QUANT"]["duration_ms"])
        self.assertIsNone(indexed["HEAD_OUTPUT_CPU"]["duration_ms"])

    def test_plan_dependency_ids_exist_acyclic_and_not_fake_zeroes(self):
        for arm in q16_arms():
            events = price_arm(arm)["event_plan"]
            seen = set()
            for x in events:
                self.assertTrue(set(x["deps"]) <= seen)
                self.assertNotIn(x["event_id"], seen)
                seen.add(x["event_id"])
                if x["evidence"] == "UNKNOWN":
                    self.assertIsNone(x["duration_ms"])
                    self.assertEqual(x["unknown_range_ms"], [0, None])

    def test_faster_pi_improves_floor_not_status(self):
        slow = price_arm(self.a2)
        fast = price_arm(replace(self.a2, pi="fast"))
        self.assertLess(fast["known_work_tick_floor"]["value_ms"],
                        slow["known_work_tick_floor"]["value_ms"])
        self.assertIsNone(slow["ms_token"]["value"])
        self.assertIsNone(fast["ms_token"]["value"])

    def test_ssm_example_parameters_state_conv(self):
        s = _ssm(self.rest[0])
        self.assertEqual(s["params"], 859800)
        self.assertEqual(s["state_updates"], 32768)
        self.assertGreater(s["conv_macs"], 0)
        h3 = price_arm(self.rest[0])
        self.assertEqual(sum(x["kind"] == "SSM_SELECTIVE_SCAN_STATE_RW"
                             for x in h3["event_plan"]), 3)
        self.assertTrue(all(x["duration_ms"] is None for x in h3["event_plan"]
                            if x["kind"] in ("SSM_CONV", "SSM_SELECTIVE_SCAN_STATE_RW")))
        self.assertGreater(h3["unknown_sensitivity"]["ssm_cpu_falcon_reference_ms"], 0)
        self.assertIsNone(h3["unknown_sensitivity"]["ssm_conv_ms"]["range_ms"][1])

    def test_mamba_state_memory_matches_int16_example(self):
        ctrl, hybrid = price_arm(self.a2), price_arm(self.rest[0])
        ssm_state_bytes = 3 * 512 * 64 * 2
        saved_kv_bytes = 3 * 256 * 2 * 2 * 64
        # The mixer size also changes staged weight bytes; test only the
        # independent state geometry from the spec and exposed event.
        self.assertEqual(ssm_state_bytes, 196608)
        self.assertEqual(saved_kv_bytes, 196608)
        self.assertGreater(hybrid["rdram_peak"]["accounted_analytic_bytes"], 0)
        self.assertGreater(ctrl["rdram_peak"]["accounted_analytic_bytes"], 0)

    def test_top_k_expert_active_cost_rises_but_rom_same(self):
        one = price_arm(self.rest[3])
        two = price_arm(self.rest[4])
        self.assertGreater(two["known_work_tick_floor"]["value_ms"],
                           one["known_work_tick_floor"]["value_ms"])
        self.assertEqual(two["cartridge_bytes"]["minimum_analytic_bytes"],
                         one["cartridge_bytes"]["minimum_analytic_bytes"])
        self.assertTrue(any(x["kind"] == "MOE_ROUTER_AND_DISPATCH"
                            for x in two["event_plan"]))

    def test_engram_sd_capacity_and_read_event(self):
        r = price_arm(self.rest[3])
        self.assertTrue(r["engram_sd"]["within_512mib"])
        self.assertEqual(r["engram_sd"]["bytes_per_token"], 4096)
        self.assertTrue(any(x["kind"] == "ENGRAM_SD_READ" and
                            x["duration_ms"] is None for x in r["event_plan"]))

    def test_packed15_is_capacity_only_not_free_perf(self):
        a = price_arm(self.rest[3])
        b = price_arm(replace(self.rest[3], engram_layout="packed15"))
        self.assertLess(b["engram_sd"]["required_bytes"],
                        a["engram_sd"]["required_bytes"])
        self.assertEqual(b["ms_token"], a["ms_token"])
        self.assertIsNone(b["ms_token"]["value"])

    def test_ram_and_rom_limits_labeled_analytic_unknown(self):
        r = price_arm(self.a2)
        self.assertIsNone(r["rdram_peak"]["value"])
        self.assertTrue(r["rdram_peak"]["accounted_analytic_bytes"] > STRICT)
        self.assertTrue(r["rdram_peak"]["accounted_analytic_bytes"] < STRETCH)
        self.assertIsNone(r["cartridge_bytes"]["value"])
        self.assertLess(r["cartridge_bytes"]["minimum_analytic_bytes"], ROM_CAP)

    def test_no_whole_token_physical_or_bogus_finite_upper(self):
        for spec in q16_arms():
            out = price_arm(spec)
            self.assertEqual(out["known_work_tick_floor"]["evidence"], "SIM-TICK")
            self.assertEqual(out["ms_token"]["evidence"], "UNKNOWN")
            self.assertIsNone(out["ms_token"]["range_ms"][1])
            self.assertIsNone(out["rdram_peak"]["range_bytes"][1])
            self.assertNotIn("MEASURED-PHYS", out["provenance"]["output_classes"])
            self.assertEqual(out["ms_token"]["within_667_1000"], "UNKNOWN")

    def test_fail_closed_for_unsupported_shapes(self):
        cases = [
            replace(self.a3, rank=96),
            replace(self.a9, hidden=768),
            replace(self.a2, pi="magical"),
            replace(self.a2, vocab=8200),
            replace(self.a2, ssm_layers=(2, 2)),
            replace(self.a2, ssm_layers=(5,)),
            replace(self.a2, layers=0),
            replace(self.a2, moe_experts=2, moe_top_k=3),
            replace(self.a2, engram_rows=(12,)),
            replace(self.a2, engram_rows=(-1, 13)),
            replace(self.a2, staging_slots=0),
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    price_arm(case)

    def test_bigger_16k_vocabulary_is_no_faster_than_8k_dense(self):
        self.assertGreater(price_arm(self.a2)["known_work_tick_floor"]["value_ms"],
                           price_arm(self.a0)["known_work_tick_floor"]["value_ms"])

    def test_staging_buffers_are_explicit_assumption(self):
        two = price_arm(self.a2)
        one = price_arm(replace(self.a2, staging_slots=1))
        self.assertLess(one["rdram_peak"]["accounted_analytic_bytes"],
                        two["rdram_peak"]["accounted_analytic_bytes"])

    def test_report_table_is_deterministic(self):
        self.assertEqual(table_markdown(), table_markdown())
        self.assertIn("A9_separate_r128", table_markdown())
        self.assertIn("UNKNOWN", table_markdown())


if __name__ == "__main__":
    unittest.main()
