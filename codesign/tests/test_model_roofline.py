from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.ids import stable_id
from tensor64_codesign.model_candidate import build_model_candidate_manifest
from tensor64_codesign.model_roofline import (
    ModelRooflineError,
    build_model_resource_roofline,
    main as model_roofline_main,
)
from tensor64_codesign.roofline import build_candidate_roofline
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


class ModelRooflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        bundle = write_timeloop_bundle(pack_path=PACK, output_dir=root / "mapping")
        candidate = bundle["candidates"][-1]
        cls.plan = build_chakra_plan(bundle, candidate["candidate_id"])
        cls.roofline = build_candidate_roofline(cls.plan)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _manifest(self, *, shape_only=False):
        plan = self.plan
        roofline = self.roofline
        spec = {
            "model_id": stable_id("model", "model-roofline-fixture"),
            "model_revision_id": plan["lineage"]["model_revision_id"],
            "name": "projection reuse fixture",
            "architecture": {
                "family": "shared_projection_fixture",
                "logical_layer_count": 3,
                "hidden_size": 512,
                "vocabulary_size": 8192,
                "context_length": 512,
                "block_groups": [
                    {
                        "name": "shared",
                        "logical_block_count": 3,
                        "unique_parameter_sets": 1,
                        "mixer": "recurrent",
                        "ffn_hidden_size": 768,
                    }
                ],
            },
            "numerics": {
                "weight_bits": 4,
                "activation_bits": 16,
                "accumulator_bits": 32,
                "weight_scale_policy": "group_affine",
                "weight_group_size": 64,
                "weight_format": "group_affine_u4",
                "activation_format": "q15_dynamic",
            },
            "weight_sets": [
                {
                    "weight_set_id": "projection",
                    "load_policy": "per_token",
                    "total_bytes": roofline["exact_work"]["cartridge_pi_bytes"],
                    "cartridge_bytes_per_load": roofline["exact_work"][
                        "cartridge_pi_bytes"
                    ],
                    "runtime_residency": {
                        "cartridge_bytes": roofline["exact_work"][
                            "cartridge_pi_bytes"
                        ],
                        "rdram_pinned_bytes": 0,
                        "rdram_reusable_bytes": 0,
                    },
                }
            ],
            "operations": [
                {
                    "role": "shared_projection",
                    "semantic_op_id": plan["lineage"]["semantic_op_id"],
                    "invocations_per_token": 3,
                    "plan_binding": (
                        {
                            "status": "shape_only",
                            "plan_id": None,
                            "roofline_id": None,
                        }
                        if shape_only
                        else {
                            "status": "mapped",
                            "plan_id": plan["plan_id"],
                            "roofline_id": roofline["roofline_id"],
                        }
                    ),
                    "shape": {"rows": 768, "columns": 512},
                    "weight_set_ids": ["projection"],
                }
            ],
            "memory": {
                "transient_peak_bytes": 100_000,
                "reserved_rdram_bytes": 64_000,
                "state_tensors": [
                    {
                        "name": "recurrent",
                        "kind": "recurrent",
                        "fixed_bytes": 32_768,
                        "bytes_per_position": 0,
                        "max_positions": 512,
                    }
                ],
            },
            "training": {
                "parameter_count": 2_000_000,
                "active_parameter_count_per_token": 2_000_000,
                "status": "prospective_untrained",
                "tokenizer_id": None,
            },
        }
        return build_model_candidate_manifest(spec)

    def test_complete_model_roofline_preserves_reload_and_reuse_views(self):
        manifest = self._manifest()
        artifact = build_model_resource_roofline(manifest, [self.roofline])
        self.assertEqual(artifact["coverage"]["status"], "complete")
        pi = artifact["resource_work_per_token"]["cartridge_pi_bytes"]
        per_call = self.roofline["exact_work"]["cartridge_pi_bytes"]
        self.assertEqual(pi["mapped_plan_reload_baseline"], 3 * per_call)
        self.assertEqual(pi["manifest_residency_adjusted"], per_call)
        self.assertEqual(pi["manifest_minus_reload_baseline"], -2 * per_call)
        self.assertEqual(
            artifact["resource_work_per_token"]["rsp_mac_count"],
            3 * self.roofline["exact_work"]["rsp_mac_count"],
        )
        self.assertEqual(
            artifact["resource_work_per_token"]["sp_dma_bytes"]["total"],
            3 * self.roofline["exact_work"]["sp_dma_bytes"]["total"],
        )
        self.assertEqual(
            artifact["memory"]["persistent_state_max_context_bytes"], 32_768
        )
        self.assertEqual(
            artifact["lower_bound_status"]["latency_floor"],
            "not_computed_without_independent_physical_service_rates",
        )

    def test_shape_only_candidate_is_partial_not_falsely_zero_cost(self):
        manifest = self._manifest(shape_only=True)
        artifact = build_model_resource_roofline(manifest, [])
        self.assertEqual(artifact["coverage"]["status"], "partial")
        self.assertEqual(
            artifact["coverage"]["shape_only_roles"], ["shared_projection"]
        )
        pi = artifact["resource_work_per_token"]["cartridge_pi_bytes"]
        self.assertEqual(pi["manifest_residency_adjusted"], 221_184)
        self.assertIsNone(pi["manifest_minus_reload_baseline"])
        self.assertEqual(
            artifact["resource_work_per_token"]["sp_dma_bytes"]["total"], 0
        )
        self.assertEqual(
            artifact["resource_work_per_token"]["cpu_explicit_bytes"]["read"], 0
        )
        self.assertEqual(
            artifact["synchronization_per_token"]["dependency_edges_total"], 0
        )
        self.assertEqual(
            artifact["lower_bound_status"]["resource_vector"],
            "partial_unmapped_operations",
        )

    def test_missing_or_mismatched_mapped_roofline_fails_closed(self):
        manifest = self._manifest()
        with self.assertRaisesRegex(ModelRooflineError, "missing roofline"):
            build_model_resource_roofline(manifest, [])

        bad = copy.deepcopy(self.roofline)
        bad["plan_id"] = stable_id("plan", "wrong-plan")
        with self.assertRaisesRegex(ModelRooflineError, "plan_id does not match"):
            build_model_resource_roofline(manifest, [bad])

    def test_semantic_or_model_revision_mismatch_fails_closed(self):
        manifest = self._manifest()
        bad = copy.deepcopy(self.roofline)
        bad["lineage"]["semantic_op_id"] = stable_id("semantic_op", "wrong")
        with self.assertRaisesRegex(ModelRooflineError, "semantic_op_id"):
            build_model_resource_roofline(manifest, [bad])

        bad = copy.deepcopy(self.roofline)
        bad["lineage"]["model_revision_id"] = stable_id("model_revision", "wrong")
        with self.assertRaisesRegex(ModelRooflineError, "model_revision_id"):
            build_model_resource_roofline(manifest, [bad])

    def test_unreferenced_roofline_is_rejected(self):
        manifest = self._manifest(shape_only=True)
        with self.assertRaisesRegex(ModelRooflineError, "not referenced"):
            build_model_resource_roofline(manifest, [self.roofline])

    def test_cli_writes_whole_model_roofline(self):
        manifest = self._manifest()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.json"
            roofline_path = root / "roofline.json"
            output_path = root / "model-roofline.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            roofline_path.write_text(json.dumps(self.roofline), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                result = model_roofline_main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--roofline",
                        str(roofline_path),
                        "--output",
                        str(output_path),
                    ]
                )
            artifact = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(artifact["coverage"]["status"], "complete")


if __name__ == "__main__":
    unittest.main()
