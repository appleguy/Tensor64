"""Physical lever8 CPU/route overlay fails closed and never claims device prices."""
from __future__ import annotations
from pathlib import Path
import unittest

from .g3_recipe import compile_g3_reference
from .full_expansion import expand_all
from .service_catalog import price_graph
from .certify_trace import PROFILES,audit_coverage
from .physical_cpu_pricing import price_measured_cpu
from .route_ownership_evidence import analyze

SOURCE=Path("/Volumes/NVM/Tensor64-Private/working/"
            "b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json")


class PhysicalCpuEvidenceTest(unittest.TestCase):
    def test_real_six_captures_are_provenance_verified_and_conditional(self):
        if not SOURCE.is_file(): self.skipTest("physical source unavailable")
        g=expand_all(compile_g3_reference(),overlap=True)
        catalog=price_graph(g,**PROFILES)
        prices,note=price_measured_cpu(g,catalog.prices,SOURCE)
        # a04f3a41 prices the 160 ordered_softmax_quant events from the console
        # capture, so only checked_ordered_add is still an unpriced exact class.
        self.assertEqual(note["new_conditional_events"],160)
        self.assertFalse(note["certificate_valid"])
        self.assertIsNone(note["physical_cpu_exclusive_utilization_percent"])
        route=note["route_causality"]
        self.assertEqual(route["gap_count"],40)
        self.assertAlmostEqual(route["intervals_ms_by_sampled_cause"][
            "ring_ownership_sample_and_matching_retire"],65.267797,places=5)
        self.assertTrue(route["publication_age_is_not_wait"])
        self.assertTrue(route["no_variant_specific_rear_occupancy"])
        a=audit_coverage(g,catalog.prices,prices)
        self.assertGreater(a["remaining_unpriced"],0)
        self.assertEqual(len(a["graph_omissions"]),9)
        matched={x["operation"]:x for x in note["priced_groups"]}
        # a04f3a41 catalog-prices ordered_softmax_quant, leaving only the ordered
        # V-add class for the physical merge to conditionally price.
        self.assertEqual(set(matched),{"checked_ordered_add"})
        self.assertEqual({x["events_conditionally_priced"] for x in matched.values()},{160})
        ops={x["operation"] for x in note["withheld_groups"]}
        self.assertIn("rsp_submit",ops)
        self.assertIn("cache_invalidate",ops)
        self.assertIn("q6_to_float",ops)

    def test_route_fails_closed_on_missing_capture(self):
        if not SOURCE.is_file():self.skipTest("private raw capture unavailable")
        from .physical_cpu_pricing import verified_merge
        merged,_=verified_merge(SOURCE)
        raw=Path(merged["route"]["capture"]).parents[1]/"guest_usb.log"
        r=analyze(raw)
        self.assertEqual(r["route_publications"],2)
        self.assertLess(r["max_eligibility_observation_to_issue_ms"],0.03)
        self.assertEqual(r["certified"],False)


if __name__=="__main__":unittest.main()
