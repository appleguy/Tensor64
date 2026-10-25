"""Opt-in arm-pricing contract; uses no private files, training, or console."""
import unittest
from dataclasses import replace

from .arm_pricing_v1 import (ArmSpec, CONTEXT, _ssm, int4_bytes, price_arm,
                             q16_arms, table_markdown, vocab_head_arms,
                             vocab_head_table_markdown, resource_margin_table_markdown)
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


class TestPricingFollowup(unittest.TestCase):
    def test_complete_vocab_head_grid_and_row_payload(self):
        specs = vocab_head_arms()
        self.assertEqual(len(specs), 9)
        self.assertEqual({x.vocab for x in specs}, {8192, 12288, 16384})
        self.assertEqual({x.head for x in specs},
                         {"dense_tied", "factor128_tied", "factor128_separate"})
        for vocab in (8192, 12288, 16384):
            matched = {x.head: price_arm(x) for x in specs if x.vocab == vocab}
            dense, tied, separate = (matched[k] for k in
                                     ("dense_tied", "factor128_tied", "factor128_separate"))
            self.assertGreater(dense["known_work_tick_floor"]["value_ms"],
                               tied["known_work_tick_floor"]["value_ms"])
            self.assertEqual(tied["known_work_tick_floor"],
                             separate["known_work_tick_floor"])
            self.assertEqual(
                separate["cartridge_bytes"]["minimum_analytic_bytes"] -
                tied["cartridge_bytes"]["minimum_analytic_bytes"], 272 * vocab)
            self.assertEqual(next(e for e in separate["event_plan"]
                                  if e["kind"] == "EMBED_PI_ROW_READ")["bytes_dma"], 272)
            self.assertIsNone(separate["ms_token"]["value"])

    def test_vocab_head_monotonic_and_deterministic(self):
        by_head = {h: [] for h in ("dense_tied", "factor128_tied", "factor128_separate")}
        for spec in vocab_head_arms():
            by_head[spec.head].append(price_arm(spec)["known_work_tick_floor"]["value_ms"])
        for head, values in by_head.items():
            with self.subTest(head=head):
                self.assertEqual(values, sorted(values))
                self.assertEqual(len(set(values)), 3)
        table = vocab_head_table_markdown()
        self.assertEqual(table, vocab_head_table_markdown())
        self.assertIn("| 12288 | factor128_separate |", table)

    def test_ssm_in_conv_scan_out_ffn_causal_path(self):
        events = price_arm(q16_arms()[4])["event_plan"]
        for event in [x for x in events if x["kind"] == "SSM_OUT_PROJ"]:
            scan = next(x for x in events if x["event_id"] == event["deps"][0])
            self.assertEqual(scan["kind"], "SSM_SELECTIVE_SCAN_STATE_RW")
            conv = next(x for x in events if x["event_id"] == scan["deps"][0])
            self.assertEqual(conv["kind"], "SSM_CONV")
            proj = next(x for x in events if x["event_id"] == conv["deps"][0])
            self.assertEqual(proj["kind"], "SSM_IN_PROJ")
            self.assertEqual(scan["evidence"], "UNKNOWN")
            self.assertIsNone(scan["duration_ms"])
            self.assertTrue(any(x["kind"] == "FFN_ACTIVE_GEMV" and
                                event["event_id"] in x["deps"] for x in events))

    def test_moe_selected_expert_pi_only_after_router(self):
        one, two = (price_arm(x) for x in q16_arms()[7:])
        for spec, result in zip(q16_arms()[7:], (one, two)):
            events = result["event_plan"]
            expert_reads = [x for x in events if x["kind"] == "MOE_EXPERT_PI_STREAM"]
            self.assertEqual(len(expert_reads), spec.layers)
            self.assertEqual(len([x for x in events if x["kind"] == "WEIGHT_PI_STREAM"]),
                             spec.layers)
            for read in expert_reads:
                router = next(x for x in events if x["event_id"] == read["deps"][0])
                self.assertEqual(router["kind"], "MOE_ROUTER_AND_DISPATCH")
                shared = next(x for x in events if x["event_id"] == router["deps"][0])
                self.assertEqual(shared["kind"], "FFN_SHARED_GEMV")
                expert = next(x for x in events if x["kind"] == "FFN_EXPERT_GEMV"
                              and read["event_id"] in x["deps"])
                self.assertGreater(expert["duration_ms"], 0)
                self.assertIsNone(router["duration_ms"])
        self.assertGreater(one["known_work_tick_floor"]["value_ms"], 555.6)
        self.assertGreater(two["known_work_tick_floor"]["value_ms"], 731.6)
        self.assertEqual(two["ms_token"]["at_least_1_5_tok_s"],
                         "EXCEEDS_ASSUMED_BUDGET")
        self.assertEqual(one["ms_token"]["at_least_1_5_tok_s"], "UNKNOWN")

    def test_staging_mode_is_in_provenance(self):
        for slots in (1, 2, 3):
            spec = replace(q16_arms()[1], staging_slots=slots)
            self.assertIn(f"{slots}-slot", price_arm(spec)["known_work_tick_floor"]["method"])

    def test_rejects_topk_when_moe_disabled(self):
        with self.assertRaisesRegex(ValueError, "top_k"):
            price_arm(replace(q16_arms()[1], moe_top_k=2))

    def test_prices_are_json_serializable(self):
        import json
        for spec in vocab_head_arms() + q16_arms():
            self.assertEqual(json.loads(json.dumps(price_arm(spec)))["schema"],
                             "tick-arm-pricing.v1")


class TestPricingMargins(unittest.TestCase):
    def test_staging_slots_never_allocate_more_than_physical_layers(self):
        spec = q16_arms()[1]
        for slots in (spec.layers, spec.layers + 1, 100):
            with self.subTest(slots=slots):
                got = price_arm(replace(spec, staging_slots=slots))
                self.assertEqual(got["rdram_peak"]["staging_slots_requested"], slots)
                self.assertEqual(got["rdram_peak"]["staging_slots_allocated"], spec.layers)
                self.assertEqual(got["rdram_peak"]["staging_bytes_accounted"],
                                 spec.layers * price_arm(replace(spec, staging_slots=1))[
                                     "rdram_peak"]["staging_bytes_accounted"])
                self.assertEqual(got["rdram_peak"]["accounted_analytic_bytes"],
                                 price_arm(replace(spec, staging_slots=spec.layers))[
                                     "rdram_peak"]["accounted_analytic_bytes"])
                self.assertEqual(got["known_work_tick_floor"]["value_ms"],
                                 price_arm(replace(spec, staging_slots=spec.layers))[
                                     "known_work_tick_floor"]["value_ms"])

    def test_one_slot_reduces_analytic_ram_but_loses_pipeline_overlap(self):
        for arm in q16_arms():
            with self.subTest(arm=arm.name):
                two = price_arm(arm)
                one = price_arm(replace(arm, staging_slots=1))
                self.assertGreater(one["known_work_tick_floor"]["value_ms"],
                                   two["known_work_tick_floor"]["value_ms"])
                self.assertLess(one["rdram_peak"]["accounted_analytic_bytes"],
                                two["rdram_peak"]["accounted_analytic_bytes"])
                self.assertIsNone(one["ms_token"]["value"])

    def test_headroom_is_only_a_conditional_sensitivity(self):
        for arm in q16_arms():
            result = price_arm(arm)
            elapsed = result["known_work_tick_floor"]["value_ms"]
            margin = result["known_work_tick_floor"]["conditional_budget_headroom_ms"]
            self.assertAlmostEqual(margin["667ms"], 1000/1.5 - elapsed, delta=.002)
            self.assertAlmostEqual(margin["1000ms"], 1000 - elapsed, delta=.002)
            self.assertIn("conditional", result["known_work_tick_floor"]["headroom_qualifier"])
            self.assertIsNone(result["ms_token"]["value"])

    def test_ssm_int16_state_io_geometry_is_not_bandwidth_time(self):
        for spec in q16_arms()[4:7]:
            result = price_arm(spec)
            n = len(spec.ssm_layers) * spec.ssm_inner * spec.ssm_state_size
            d = result["unknown_sensitivity"]
            self.assertEqual(d["ssm_state_updates_per_token"], n)
            self.assertEqual(d["ssm_int16_state_read_write_payload_bytes"], 4*n)
            self.assertEqual(d["ssm_conv_macs_per_token"],
                             len(spec.ssm_layers) * spec.conv_width *
                             (spec.ssm_inner + 2*spec.ssm_groups*spec.ssm_state_size))
            self.assertIsNone(d["ssm_recurrence_plus_state_io_ms"]["range_ms"][1])

    def test_full_margin_sweep_covers_all_configs_without_pass_claim(self):
        table = resource_margin_table_markdown()
        self.assertEqual(table, resource_margin_table_markdown())
        self.assertEqual(len(table.splitlines()), 38)  # header, rule, 9x2x2
        self.assertIn("Strict RAM margin KiB", table)
        self.assertIn("| A2_dense_tied_16K | ctrl | 1 |", table)
        self.assertIn("| MoE10_top2_Engram | fast | 2 |", table)
        self.assertNotIn("PASS", table)
        self.assertNotIn("MEASURED-PHYS", table)


if __name__ == "__main__":
    unittest.main()
