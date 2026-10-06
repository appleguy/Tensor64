from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.synthetic_probe import (
    build_synthetic_probe_plan,
    main as synthetic_probe_main,
)


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "codesign/candidates/n64-native-v1"


class SyntheticProbePlanTests(unittest.TestCase):
    def _manifest(self, name: str) -> dict:
        return json.loads(
            (LIBRARY / name / "candidate.json").read_text(encoding="utf-8")
        )

    def test_candidate_probe_plans_reproduce_pi_and_matrix_ledgers(self):
        expected = {
            "f1": (13_861_392, 31_490_048),
            "f2": (14_489_296, 41_353_216),
            "f3": (12_767_952, 29_237_248),
        }
        for name, (pi_bytes, matrix_macs) in expected.items():
            plan = build_synthetic_probe_plan(self._manifest(name))
            accounting = plan["expected_accounting"]
            self.assertEqual(
                accounting["steady_state_cartridge_bytes_per_token"], pi_bytes
            )
            cross = accounting["matrix_cross_check"]
            self.assertEqual(cross["derived_matrix_macs_per_token"], matrix_macs)
            self.assertEqual(
                cross["status"], "matches_manifest_active_parameter_count"
            )
            self.assertFalse(plan["scope"]["timing_claims"])
            self.assertEqual(
                plan["scope"]["global_schedule"],
                "not_encoded_standalone_cases_only",
            )

    def test_f3_routed_expert_probe_moves_only_selected_payload(self):
        plan = build_synthetic_probe_plan(self._manifest("f3"))
        case = next(
            row
            for row in plan["weight_movement_cases"]
            if row["weight_set_id"] == "routed-expert-bank"
        )
        self.assertEqual(case["total_unique_bytes"], 9_666_560)
        self.assertEqual(case["cartridge_bytes_per_load"], 2_416_640)
        self.assertEqual(case["steady_state_loads_per_token"], 1)
        self.assertEqual(
            case["steady_state_cartridge_bytes_per_token"], 2_416_640
        )
        self.assertEqual(case["timed_boundary"], "pi_issue_to_observed_completion")

    def test_compute_cases_are_explicitly_staged_and_isolated(self):
        plan = build_synthetic_probe_plan(self._manifest("f1"))
        case = next(
            row
            for row in plan["operation_shape_cases"]
            if row["role"] == "mamba_input_projection"
        )
        self.assertEqual(case["matrix_macs_per_invocation"], 1_104 * 512)
        self.assertEqual(case["invocations_per_token"], 12)
        self.assertEqual(
            case["timed_boundary"],
            "compute_only_after_inputs_and_weights_staged",
        )
        self.assertEqual(
            case["synchronization"]["cross_case_overlap"],
            "disabled_for_isolation",
        )

    def test_state_cases_preserve_context_growth_without_inventing_traffic(self):
        plan = build_synthetic_probe_plan(self._manifest("f1"))
        kv = next(
            row
            for row in plan["state_capacity_cases"]
            if row["name"] == "kv-cache"
        )
        self.assertEqual(kv["bytes_per_position"], 3_168)
        self.assertEqual(kv["max_positions"], 512)
        self.assertEqual(kv["bytes_at_max_context"], 1_622_016)
        self.assertEqual(kv["timed_boundary"], "state_access_pattern_unresolved")

    def test_cli_writes_probe_spec(self):
        manifest = self._manifest("f2")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "candidate.json"
            output_path = root / "probe.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                result = synthetic_probe_main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output",
                        str(output_path),
                    ]
                )
            plan = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(plan["artifact_kind"], "tensor64_synthetic_probe_plan")


if __name__ == "__main__":
    unittest.main()
