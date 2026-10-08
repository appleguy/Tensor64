from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from build_n64_native_candidate_library import build_library
from tensor64_codesign.model_candidate import validate_model_candidate_manifest


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "codesign/candidates/n64-native-v1"


class N64NativeCandidateLibraryTests(unittest.TestCase):
    def test_checked_in_library_regenerates_byte_identically(self):
        with tempfile.TemporaryDirectory() as temporary:
            generated = Path(temporary) / "library"
            build_library(generated)
            # F1's Falcon transfer contract is independently hand-authored
            # and is intentionally not emitted by the candidate library builder.
            # All generator-owned files must still match byte-for-byte.
            separately_maintained = {Path("f1/transfer_spec.json")}
            checked_in = {
                path.relative_to(LIBRARY)
                for path in LIBRARY.rglob("*.json")
            }
            generated_files = sorted(
                path.relative_to(generated)
                for path in generated.rglob("*.json")
            )
            self.assertEqual(checked_in - set(generated_files), separately_maintained)
            expected_files = sorted(checked_in - separately_maintained)
            self.assertEqual(expected_files, generated_files)
            for relative in expected_files:
                self.assertEqual(
                    (LIBRARY / relative).read_bytes(),
                    (generated / relative).read_bytes(),
                    str(relative),
                )

    def test_f1_transfer_spec_is_separately_pinned(self):
        spec = json.loads((LIBRARY / "f1/transfer_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["artifact_kind"], "tensor64_f1_transfer_spec")
        self.assertEqual(spec["schema_version"], 1)
        self.assertEqual(spec["source"]["revision"], "e6389502a0b12cd8da894b395ba5bf7436873b16")
        self.assertEqual(len(spec["layer_map"]), 12)
        self.assertFalse(spec["quality_join_eligible"])

    def test_candidate_ledgers_match_architecture_study(self):
        index = json.loads((LIBRARY / "index.json").read_text(encoding="utf-8"))
        expected_pi = {
            "f1": 13_861_392,
            "f2": 14_489_296,
            "f3": 12_767_952,
        }
        expected_macs = {
            "f1": 31_490_048,
            "f2": 41_353_216,
            "f3": 29_237_248,
        }
        self.assertEqual(
            {row["name"] for row in index["candidates"]},
            {"f1", "f2", "f3"},
        )
        for row in index["candidates"]:
            self.assertEqual(
                row["steady_state_cartridge_bytes_per_token"],
                expected_pi[row["name"]],
            )
            self.assertEqual(
                row["reported_matrix_macs_per_token"],
                expected_macs[row["name"]],
            )
            self.assertEqual(row["resource_coverage"], "partial")
            self.assertTrue(row["synthetic_probe_plan"].endswith("synthetic_probe_plan.json"))
            probe = json.loads(
                (LIBRARY / row["synthetic_probe_plan"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                probe["expected_accounting"]["steady_state_cartridge_bytes_per_token"],
                expected_pi[row["name"]],
            )
            self.assertEqual(
                probe["expected_accounting"]["matrix_cross_check"][
                    "derived_matrix_macs_per_token"
                ],
                expected_macs[row["name"]],
            )
            manifest = json.loads(
                (LIBRARY / row["candidate_manifest"]).read_text(encoding="utf-8")
            )
            validate_model_candidate_manifest(manifest)
            self.assertEqual(
                manifest["derived_accounting"][
                    "steady_state_cartridge_bytes_per_token"
                ],
                expected_pi[row["name"]],
            )

    def test_f3_routes_subset_without_shrinking_unique_expert_bank(self):
        manifest = json.loads(
            (LIBRARY / "f3/candidate.json").read_text(encoding="utf-8")
        )
        routed = next(
            row
            for row in manifest["weight_sets"]
            if row["weight_set_id"] == "routed-expert-bank"
        )
        self.assertEqual(routed["total_bytes"], 9_666_560)
        self.assertEqual(
            routed["runtime_residency"]["cartridge_bytes"], 9_666_560
        )
        self.assertEqual(routed["cartridge_bytes_per_load"], 2_416_640)
        self.assertEqual(routed["load_policy"], "per_token")

    def test_row_lookup_tables_charge_only_one_embedding_row(self):
        expected = {"f1": 272, "f2": 208, "f3": 208}
        for name, row_bytes in expected.items():
            manifest = json.loads(
                (LIBRARY / name / "candidate.json").read_text(encoding="utf-8")
            )
            embedding = next(
                row
                for row in manifest["weight_sets"]
                if row["weight_set_id"] == "embedding-table"
            )
            self.assertGreater(
                embedding["runtime_residency"]["cartridge_bytes"], row_bytes
            )
            self.assertEqual(embedding["cartridge_bytes_per_load"], row_bytes)
            self.assertEqual(embedding["load_policy"], "per_invocation")

    def test_resource_rooflines_are_explicitly_partial(self):
        for name in ("f1", "f2", "f3"):
            roofline = json.loads(
                (LIBRARY / name / "resource_roofline.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(roofline["coverage"]["status"], "partial")
            self.assertTrue(roofline["coverage"]["shape_only_roles"])
            self.assertEqual(
                roofline["lower_bound_status"]["resource_vector"],
                "partial_unmapped_operations",
            )
            self.assertEqual(
                roofline["lower_bound_status"]["latency_floor"],
                "not_computed_without_independent_physical_service_rates",
            )


if __name__ == "__main__":
    unittest.main()
