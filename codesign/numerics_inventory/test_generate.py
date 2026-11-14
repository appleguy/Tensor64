import unittest

from codesign.numerics_inventory.generate import generate


class G3NumericsInventoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = generate()

    def test_tick_graph_coverage_and_price_scope(self):
        summary = self.doc["runtime_scope"]["summary"]
        self.assertEqual(summary["modeled_tick_events"], 8975)
        self.assertFalse(summary["graph_complete"])
        self.assertEqual(summary["default_priced_events"], 21)
        self.assertEqual(summary["conditional_priced_events"], 3581)
        self.assertEqual(summary["conditional_sum_priced_cp0_ticks_not_wall_time"], 38240731)
        self.assertEqual(len(self.doc["per_token_operation_inventory"]), summary["operation_groups"])
        self.assertTrue(summary["omissions"])
        top = summary["top_10_conditional_priced_operations"]
        self.assertEqual((top[0]["op"], top[0]["count"], top[0]["priced_events"], top[0]["ticks"]),
                         ("pi_weight", 20, 20, 33196740))
        no_service = next(row for row in self.doc["per_token_operation_inventory"]
                          if row["cost"]["conditional-calibrated"]["no_service_event_count"] > 0)
        self.assertEqual(no_service["cost"]["conditional-calibrated"]["provenance"], "UNKNOWN")
        self.assertIsNone(no_service["cost"]["conditional-calibrated"]["cp0_ticks"])
        source_paths = {row["path"] for row in self.doc["sources"]["files"]}
        self.assertIn("codesign/numerics_v1/tick_inventory.py", source_paths)
        self.assertIn("codesign/numerics_v1/FLOAT32_CENSUS.md", source_paths)

    def test_float_candidates_and_counts_are_explicitly_scoped(self):
        rows = self.doc["float32_operations"]
        self.assertGreaterEqual(len(rows), 10)
        self.assertTrue(all(row["candidate_fixed_point"] for row in rows))
        self.assertTrue(all(row["primitive_float32_op_count_per_token"] is None for row in rows))
        self.assertTrue(all(row["tick_event_count_per_token"] >= 0 for row in rows))
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["input-row-decode"]["tick_event_operation_counts_per_token"], {"cpu": 1})
        self.assertEqual(by_id["swiglu"]["tick_event_count_per_token"], 40)
        self.assertEqual(by_id["swiglu"]["tick_event_operation_counts_per_token"], {"cpu": 40})
        self.assertEqual(by_id["input-row-decode"]["tick_event_count_per_token"], 1)

    def test_measured_mapping_and_domains(self):
        evidence = {e["id"]: e for e in self.doc["measured_evidence_map"]}
        self.assertEqual(len(evidence["cpu-stream"]["cases"]), 18)
        self.assertEqual(evidence["cache-invalidate"]["heldout_size_bytes"], 128)
        self.assertEqual(evidence["whole-numerics"]["heldout_elements"], [512, 768])
        rows = {r["id"]: r for r in self.doc["float32_operations"]}
        self.assertEqual(rows["q6-epilogue"]["refreshed_evidence"]["status"], "measured-window")
        self.assertIn("conversion", rows["q6-epilogue"]["refreshed_evidence"]["scope_and_next_probe"])
        self.assertTrue(all(r["refreshed_evidence"]["scope_and_next_probe"] for r in rows.values()))
        from codesign.tick_e2e.epilogue_cost import price
        for kw in ({"elements": 16384, "scale_source": "precomputed_q31"},
                   {"scale_source": "float"}, {"scale_source": "precomputed_q31", "residency": "cold"}):
            with self.assertRaises(ValueError):
                price(1259513, "fixed_q16_to_float", **kw)
        self.assertFalse(price(1259513, "fixed_q16", scale_source="precomputed_q31")["float_scale_conversion_included"])

    def test_generated_outputs_and_source_hashes(self):
        import hashlib
        import json
        from codesign.numerics_inventory.generate import ROOT, OUT, markdown, probes_markdown
        self.assertEqual((OUT / "inventory.json").read_text(), json.dumps(self.doc, indent=2, ensure_ascii=False) + "\n")
        self.assertEqual((OUT / "inventory.md").read_text(), markdown(self.doc))
        self.assertEqual((OUT / "console_probes.md").read_text(), probes_markdown(self.doc))
        for source in self.doc["sources"]["files"]:
            if source["path"].startswith("codesign/tick_e2e/"):
                self.assertEqual(source["sha256"], hashlib.sha256((ROOT / source["path"]).read_bytes()).hexdigest())

    def test_unknown_probe_and_no_rdp_claim(self):
        probes = {row["id"]: row for row in self.doc["unknown_probe_list"]}
        self.assertEqual(probes["rdp-compute"]["status"], "not-relevant-to-current-g3-path")
        self.assertEqual(probes["cpu-rsp-handoff"]["status"], "measured-partial-needs-domain-expansion")
        self.assertEqual(probes["cpu-load-branch-hazards"]["skill_probe"], "PROBES.md #3")
        self.assertEqual(probes["rsp-dmem-access"]["skill_probe"], "PROBES.md #5")
        self.assertEqual(probes["shared-rdram-contention"]["skill_probe"], "PROBES.md #7")
        self.assertEqual(probes["rdp-compute"]["skill_probe"], "PROBES.md #8")
        self.assertEqual(probes["questionable-rsp-opcodes"]["skill_probe"], "PROBES.md #9")
        self.assertTrue(any(row["topic"] == "RDP numeric execution" and row["status"].startswith("not-relevant")
                            for row in self.doc["topic_status"]))
        self.assertEqual(self.doc["runtime_scope"]["summary"]["top_10_conditional_priced_operations"][-1]["provenance"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
