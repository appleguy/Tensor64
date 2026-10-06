from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.roofline import (
    RooflineError,
    build_candidate_roofline,
    main as roofline_main,
)
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


class CandidateRooflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        cls.bundle = write_timeloop_bundle(pack_path=PACK, output_dir=root / "mapping")
        cls.plans = [
            build_chakra_plan(cls.bundle, candidate["candidate_id"])
            for candidate in cls.bundle["candidates"]
        ]
        cls.rooflines = [build_candidate_roofline(plan) for plan in cls.plans]

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_mapping_candidates_get_exact_timing_free_work_vectors(self):
        self.assertEqual(len(self.rooflines), 5)
        self.assertEqual(
            [row["exact_work"]["rsp_command_count"] for row in self.rooflines],
            [192, 96, 48, 24, 8],
        )
        for plan, roofline in zip(self.plans, self.rooflines, strict=True):
            self.assertEqual(
                roofline["artifact_kind"], "tensor64_candidate_resource_roofline"
            )
            self.assertEqual(roofline["plan_id"], plan["plan_id"])
            self.assertEqual(
                roofline["lineage"]["candidate_id"],
                plan["lineage"]["candidate_id"],
            )
            self.assertFalse(roofline["scope"]["timing_included"])
            self.assertFalse(roofline["scope"]["physical_service_rates_included"])
            self.assertEqual(
                roofline["lower_bound_status"]["latency_floor"],
                "not_computed_without_independent_physical_service_rates",
            )
            self.assertFalse(
                roofline["lower_bound_status"]["simulator_prediction_used"]
            )
            self.assertFalse(roofline["lower_bound_status"]["ares_timing_used"])
            self.assertEqual(
                roofline["exact_work"]["cartridge_pi_bytes"],
                plan["accounting"]["pi_slab_bytes"],
            )
            self.assertEqual(
                roofline["exact_work"]["rsp_mac_count"],
                plan["accounting"]["rsp_mac_count"],
            )
            self.assertEqual(
                roofline["exact_work"]["sp_dma_bytes"]["total"],
                (
                    plan["accounting"]["sp_dma_weight_bytes"]
                    + plan["accounting"]["sp_dma_activation_bytes"]
                    + plan["accounting"]["sp_dma_group_dot_bytes"]
                ),
            )

    def test_mapping_choice_changes_command_and_sp_dma_work_not_semantic_macs(self):
        first = self.rooflines[0]
        last = self.rooflines[-1]
        self.assertEqual(first["exact_work"]["rsp_mac_count"], 393_216)
        self.assertEqual(last["exact_work"]["rsp_mac_count"], 393_216)
        self.assertEqual(first["exact_work"]["cartridge_pi_bytes"], 221_184)
        self.assertEqual(last["exact_work"]["cartridge_pi_bytes"], 221_184)
        self.assertEqual(
            first["exact_work"]["sp_dma_bytes"]["weight_to_dmem"], 196_608
        )
        self.assertEqual(
            last["exact_work"]["sp_dma_bytes"]["weight_to_dmem"], 196_608
        )
        self.assertEqual(
            first["exact_work"]["sp_dma_bytes"]["group_dot_to_rdram"], 24_576
        )
        self.assertEqual(
            last["exact_work"]["sp_dma_bytes"]["group_dot_to_rdram"], 24_576
        )
        self.assertEqual(
            first["exact_work"]["sp_dma_bytes"]["activation_to_dmem"], 24_576
        )
        self.assertEqual(
            last["exact_work"]["sp_dma_bytes"]["activation_to_dmem"], 1_024
        )
        self.assertGreater(
            first["exact_work"]["sp_dma_bytes"]["total"],
            last["exact_work"]["sp_dma_bytes"]["total"],
        )
        self.assertGreater(
            first["synchronization"]["maximum_dependency_chain_nodes"],
            last["synchronization"]["maximum_dependency_chain_nodes"],
        )

    def test_capacity_and_state_scope_are_explicit(self):
        roofline = self.rooflines[-1]
        self.assertEqual(roofline["capacity"]["rsp_dmem"]["capacity_bytes"], 4096)
        self.assertEqual(roofline["capacity"]["rsp_dmem"]["allocation_bytes"], 2624)
        self.assertEqual(
            roofline["capacity"]["persistent_model_state"]["status"],
            "not_modeled_at_semantic_op_plan_scope",
        )
        self.assertIsNone(roofline["capacity"]["persistent_model_state"]["bytes"])
        self.assertEqual(
            roofline["capacity"]["transient_model_peak"]["bytes"],
            self.plans[-1]["resources"]["rdram"]["projection_working_set_bytes"],
        )

    def test_token_totals_require_explicit_model_level_multiplier(self):
        plan = self.plans[-1]
        unnormalized = build_candidate_roofline(plan)
        self.assertEqual(
            unnormalized["token_normalized"]["status"],
            "not_available_without_explicit_model_level_invocations_per_token",
        )
        self.assertIsNone(unnormalized["token_normalized"]["exact_work"])

        normalized = build_candidate_roofline(plan, invocations_per_token=3)
        self.assertEqual(
            normalized["token_normalized"]["status"],
            "explicit_invocation_multiplier_applied",
        )
        self.assertEqual(normalized["token_normalized"]["invocations_per_token"], 3)
        self.assertEqual(
            normalized["token_normalized"]["exact_work"]["cartridge_pi_bytes"],
            3 * normalized["exact_work"]["cartridge_pi_bytes"],
        )
        self.assertEqual(
            normalized["token_normalized"]["exact_work"]["rsp_mac_count"],
            3 * normalized["exact_work"]["rsp_mac_count"],
        )
        with self.assertRaisesRegex(RooflineError, "invocations_per_token must be positive"):
            build_candidate_roofline(plan, invocations_per_token=0)

    def test_cpu_work_is_preserved_as_separate_explicit_byte_classes(self):
        cpu = self.rooflines[-1]["exact_work"]["cpu_explicit_bytes"]
        self.assertEqual(cpu["read"], 51_232)
        self.assertEqual(cpu["written"], 4_128)
        self.assertEqual(cpu["transfer_or_invalidate"], 24_576)
        events = self.rooflines[-1]["event_work"]["cpu"]
        self.assertEqual(events["CPU_ACTIVATION_QUANTIZATION"]["event_count"], 1)
        self.assertEqual(events["CPU_RSP_WAIT_AND_INVALIDATE"]["bytes"], 24_576)
        self.assertEqual(events["CPU_AFFINE_EPILOGUE"]["bytes_read"], 49_184)

    def test_cli_writes_machine_readable_roofline(self):
        plan = self.plans[-1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_path = root / "plan.json"
            output_path = root / "roofline.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                result = roofline_main(
                    [
                        "--plan",
                        str(plan_path),
                        "--output",
                        str(output_path),
                        "--invocations-per-token",
                        "2",
                    ]
                )
            artifact = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(
            artifact["token_normalized"]["exact_work"]["rsp_mac_count"],
            2 * artifact["exact_work"]["rsp_mac_count"],
        )


if __name__ == "__main__":
    unittest.main()
