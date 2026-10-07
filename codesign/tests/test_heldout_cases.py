from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.heldout_cases import (
    HeldoutCaseError,
    build_heldout_case_set,
    main as heldout_cases_main,
    match_plan_to_heldout_case,
)
from tensor64_codesign.ids import stable_id
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


class HeldoutCaseSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        bundle = write_timeloop_bundle(
            pack_path=PACK,
            output_dir=Path(cls.temporary.name) / "mapping",
        )
        cls.plans = [
            build_chakra_plan(bundle, candidate["candidate_id"])
            for candidate in bundle["candidates"]
        ]
        if len(cls.plans) != 5:
            raise AssertionError("fixture expected the canonical five mapping candidates")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_case_set_is_timing_free_and_preregistered(self):
        artifact = build_heldout_case_set(self.plans)
        self.assertEqual(
            artifact["artifact_kind"], "tensor64_heldout_composed_case_set"
        )
        self.assertEqual(artifact["case_count"], 5)
        self.assertFalse(
            artifact["selection_contract"]["contains_predicted_timing_values"]
        )
        self.assertFalse(
            artifact["selection_contract"]["contains_physical_heldout_observations"]
        )
        self.assertEqual(
            artifact["acceptance_metrics"]["gate_a_useful_codesign_predictor"][
                "spearman_rank_correlation_minimum"
            ],
            0.90,
        )
        encoded = json.dumps(artifact, sort_keys=True)
        self.assertNotIn('"prediction_id":', encoded)
        self.assertNotIn('"hardware_profile_id":', encoded)
        self.assertNotIn('"calibration_revision":', encoded)
        for case in artifact["cases"]:
            self.assertTrue(
                case["deferred_final_bindings"][
                    "require_schedule_structure_sha256_match"
                ]
            )
            self.assertTrue(
                case["correlation_contract"]["all_plan_nodes_required"]
            )

    def test_case_set_identity_is_order_independent(self):
        forward = build_heldout_case_set(self.plans)
        reverse = build_heldout_case_set(list(reversed(self.plans)))
        self.assertEqual(forward, reverse)

    def test_case_identity_survives_profile_and_calibration_rebind(self):
        rebound = copy.deepcopy(self.plans)
        hardware = stable_id("hardware_profile", "heldout-case-rebind-test")
        calibration = stable_id(
            "calibration_revision", "heldout-case-rebind-test"
        )
        for plan in rebound:
            plan["lineage"]["hardware_profile_id"] = hardware
            plan["lineage"]["calibration_revision"] = calibration
            for node in plan["nodes"]:
                node["attributes"]["tensor64.hardware_profile_id"] = hardware
                node["attributes"]["tensor64.calibration_revision"] = calibration
        original = build_heldout_case_set(self.plans)
        rebound_artifact = build_heldout_case_set(rebound)
        self.assertEqual(original, rebound_artifact)

    def test_rebound_plan_matches_same_preregistered_case(self):
        case_set = build_heldout_case_set(self.plans)
        rebound = copy.deepcopy(self.plans[0])
        hardware = stable_id("hardware_profile", "heldout-final-bind")
        calibration = stable_id("calibration_revision", "heldout-final-bind")
        rebound["lineage"]["hardware_profile_id"] = hardware
        rebound["lineage"]["calibration_revision"] = calibration
        for node in rebound["nodes"]:
            node["attributes"]["tensor64.hardware_profile_id"] = hardware
            node["attributes"]["tensor64.calibration_revision"] = calibration
        original = match_plan_to_heldout_case(case_set, self.plans[0])
        matched = match_plan_to_heldout_case(case_set, rebound)
        self.assertEqual(original["case_id"], matched["case_id"])
        self.assertEqual(
            original["schedule_structure"]["sha256"],
            matched["schedule_structure"]["sha256"],
        )

    def test_schedule_structure_change_fails_closed(self):
        case_set = build_heldout_case_set(self.plans)
        changed = copy.deepcopy(self.plans[0])
        target = next(
            node
            for node in changed["nodes"]
            if "tensor64.bytes" in node.get("attributes", {})
        )
        target["attributes"]["tensor64.bytes"] += 1
        with self.assertRaises(HeldoutCaseError):
            match_plan_to_heldout_case(case_set, changed)

    def test_wrong_case_count_fails_closed(self):
        with self.assertRaisesRegex(HeldoutCaseError, "exactly 5"):
            build_heldout_case_set(self.plans[:-1])

    def test_cli_writes_case_set(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_paths = []
            for index, plan in enumerate(self.plans):
                path = root / f"plan-{index}.json"
                path.write_text(json.dumps(plan), encoding="utf-8")
                plan_paths.append(path)
            output = root / "case-set.json"
            argv = []
            for path in plan_paths:
                argv.extend(["--plan", str(path)])
            argv.extend(["--output", str(output)])
            with redirect_stdout(io.StringIO()):
                result = heldout_cases_main(argv)
            artifact = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(artifact["case_count"], 5)


if __name__ == "__main__":
    unittest.main()
