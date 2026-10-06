from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.ids import stable_id
from tensor64_codesign.model_candidate import (
    ModelCandidateError,
    build_model_candidate_manifest,
    expected_candidate_id,
    main as candidate_main,
    validate_model_candidate_manifest,
)


ROOT = Path(__file__).resolve().parents[2]


def candidate_spec() -> dict:
    model_id = stable_id("model", "n64-native-test-family")
    model_revision_id = stable_id("model_revision", model_id, "rev-a")
    return {
        "model_id": model_id,
        "model_revision_id": model_revision_id,
        "name": "N64 native hybrid fixture",
        "architecture": {
            "family": "recurrent_attention_hybrid",
            "logical_layer_count": 8,
            "hidden_size": 384,
            "vocabulary_size": 8192,
            "context_length": 512,
            "block_groups": [
                {
                    "name": "recurrent",
                    "logical_block_count": 6,
                    "unique_parameter_sets": 3,
                    "mixer": "selective_recurrence",
                    "ffn_hidden_size": 768,
                },
                {
                    "name": "attention",
                    "logical_block_count": 2,
                    "unique_parameter_sets": 2,
                    "mixer": "causal_attention",
                    "ffn_hidden_size": 768,
                },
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
                "weight_set_id": "recurrent-body",
                "load_policy": "per_token",
                "total_bytes": 900_000,
                "cartridge_bytes_per_load": 900_000,
                "runtime_residency": {
                    "cartridge_bytes": 900_000,
                    "rdram_pinned_bytes": 0,
                    "rdram_reusable_bytes": 0,
                },
            },
            {
                "weight_set_id": "attention-body",
                "load_policy": "per_invocation",
                "total_bytes": 200_000,
                "cartridge_bytes_per_load": 200_000,
                "runtime_residency": {
                    "cartridge_bytes": 200_000,
                    "rdram_pinned_bytes": 0,
                    "rdram_reusable_bytes": 0,
                },
            },
            {
                "weight_set_id": "embedding",
                "load_policy": "per_invocation",
                "total_bytes": 120_000,
                "cartridge_bytes_per_load": 272,
                "runtime_residency": {
                    "cartridge_bytes": 120_000,
                    "rdram_pinned_bytes": 0,
                    "rdram_reusable_bytes": 0,
                },
            },
            {
                "weight_set_id": "head",
                "load_policy": "sequence_resident",
                "total_bytes": 300_000,
                "cartridge_bytes_per_load": 300_000,
                "runtime_residency": {
                    "cartridge_bytes": 0,
                    "rdram_pinned_bytes": 300_000,
                    "rdram_reusable_bytes": 0,
                },
            },
            {
                "weight_set_id": "shared-small",
                "load_policy": "sequence_resident",
                "total_bytes": 64_000,
                "cartridge_bytes_per_load": 64_000,
                "runtime_residency": {
                    "cartridge_bytes": 0,
                    "rdram_pinned_bytes": 0,
                    "rdram_reusable_bytes": 64_000,
                },
            },
        ],
        "operations": [
            {
                "role": "recurrent_projection",
                "semantic_op_id": stable_id("semantic_op", model_revision_id, "recurrent"),
                "invocations_per_token": 6,
                "plan_binding": {
                    "status": "mapped",
                    "plan_id": stable_id("plan", "recurrent-fixture"),
                    "roofline_id": stable_id("roofline", "recurrent-fixture"),
                },
                "shape": {"rows": 768, "columns": 384},
                "weight_set_ids": ["recurrent-body", "shared-small"],
            },
            {
                "role": "attention_projection",
                "semantic_op_id": stable_id("semantic_op", model_revision_id, "attention"),
                "invocations_per_token": 2,
                "plan_binding": {
                    "status": "shape_only",
                    "plan_id": None,
                    "roofline_id": None,
                },
                "shape": {"rows": 384, "columns": 384},
                "weight_set_ids": ["attention-body", "shared-small"],
            },
            {
                "role": "embedding_lookup",
                "semantic_op_id": stable_id("semantic_op", model_revision_id, "embedding"),
                "invocations_per_token": 1,
                "plan_binding": {
                    "status": "shape_only",
                    "plan_id": None,
                    "roofline_id": None,
                },
                "shape": {"rows": 1, "columns": 384},
                "weight_set_ids": ["embedding"],
            },
            {
                "role": "output_head",
                "semantic_op_id": stable_id("semantic_op", model_revision_id, "head"),
                "invocations_per_token": 1,
                "plan_binding": {
                    "status": "shape_only",
                    "plan_id": None,
                    "roofline_id": None,
                },
                "shape": {"rows": 8192, "columns": 384},
                "weight_set_ids": ["head"],
            },
        ],
        "memory": {
            "transient_peak_bytes": 200_000,
            "reserved_rdram_bytes": 64_000,
            "state_tensors": [
                {
                    "name": "recurrent-state",
                    "kind": "recurrent",
                    "fixed_bytes": 24_576,
                    "bytes_per_position": 0,
                    "max_positions": 512,
                },
                {
                    "name": "kv-cache",
                    "kind": "kv_cache",
                    "fixed_bytes": 0,
                    "bytes_per_position": 2_048,
                    "max_positions": 512,
                },
            ],
        },
        "training": {
            "parameter_count": 4_000_000,
            "active_parameter_count_per_token": 3_200_000,
            "status": "prospective_untrained",
            "tokenizer_id": "byte-bpe-8192",
        },
    }


class ModelCandidateManifestTests(unittest.TestCase):
    def test_builder_derives_candidate_identity_and_token_accounting(self):
        manifest = build_model_candidate_manifest(candidate_spec())
        self.assertEqual(
            manifest["artifact_kind"], "tensor64_model_candidate_manifest"
        )
        self.assertEqual(manifest["candidate_id"], expected_candidate_id(manifest))
        accounting = manifest["derived_accounting"]
        self.assertEqual(accounting["logical_layer_count"], 8)
        self.assertEqual(accounting["unique_block_parameter_sets"], 5)
        self.assertEqual(accounting["operation_invocations_per_token"], 10)
        self.assertEqual(accounting["unique_weight_bytes"], 1_584_000)
        self.assertEqual(accounting["cartridge_resident_weight_bytes"], 1_220_000)
        self.assertEqual(
            accounting["steady_state_cartridge_bytes_per_token"], 1_300_272
        )
        self.assertEqual(accounting["sequence_load_cartridge_bytes"], 364_000)
        self.assertEqual(accounting["rdram_pinned_weight_bytes"], 300_000)
        self.assertEqual(accounting["rdram_reusable_weight_bytes"], 64_000)
        self.assertEqual(accounting["persistent_state_fixed_bytes"], 24_576)
        self.assertEqual(
            accounting["persistent_state_max_context_bytes"], 1_073_152
        )
        self.assertEqual(
            accounting["max_context_resident_plus_transient_bytes"], 1_701_152
        )

    def test_human_and_training_metadata_do_not_change_hardware_candidate_id(self):
        first = build_model_candidate_manifest(candidate_spec())
        changed = candidate_spec()
        changed["name"] = "renamed for a paper"
        changed["training"]["status"] = "tiny_sweep_complete"
        changed["training"]["active_parameter_count_per_token"] = 3_300_000
        second = build_model_candidate_manifest(changed)
        self.assertEqual(first["candidate_id"], second["candidate_id"])

    def test_plan_binding_does_not_change_model_candidate_id(self):
        first = build_model_candidate_manifest(candidate_spec())
        changed = candidate_spec()
        changed["operations"][1]["plan_binding"] = {
            "status": "mapped",
            "plan_id": stable_id("plan", "attention-later-mapping"),
            "roofline_id": stable_id("roofline", "attention-later-mapping"),
        }
        second = build_model_candidate_manifest(changed)
        self.assertEqual(first["candidate_id"], second["candidate_id"])

    def test_hardware_facing_change_changes_candidate_id(self):
        first = build_model_candidate_manifest(candidate_spec())
        changed = candidate_spec()
        changed["weight_sets"][0]["load_policy"] = "per_invocation"
        second = build_model_candidate_manifest(changed)
        self.assertNotEqual(first["candidate_id"], second["candidate_id"])
        self.assertGreater(
            second["derived_accounting"]["steady_state_cartridge_bytes_per_token"],
            first["derived_accounting"]["steady_state_cartridge_bytes_per_token"],
        )

    def test_rejects_inconsistent_weight_storage_and_unknown_reference(self):
        bad = candidate_spec()
        bad["weight_sets"][0]["runtime_residency"]["cartridge_bytes"] -= 1
        with self.assertRaisesRegex(ModelCandidateError, "do not sum"):
            build_model_candidate_manifest(bad)

        bad = candidate_spec()
        bad["operations"][0]["weight_set_ids"].append("missing")
        with self.assertRaisesRegex(ModelCandidateError, "unknown weight sets"):
            build_model_candidate_manifest(bad)

    def test_rejects_invalid_block_or_state_geometry(self):
        bad = candidate_spec()
        bad["architecture"]["block_groups"][0]["logical_block_count"] = 5
        with self.assertRaisesRegex(ModelCandidateError, "logical total"):
            build_model_candidate_manifest(bad)

        bad = candidate_spec()
        bad["memory"]["state_tensors"][1]["max_positions"] = 1024
        with self.assertRaisesRegex(ModelCandidateError, "exceeds context_length"):
            build_model_candidate_manifest(bad)

    def test_rejects_shape_only_binding_with_hidden_plan_identity(self):
        bad = candidate_spec()
        binding = bad["operations"][1]["plan_binding"]
        binding["plan_id"] = stable_id("plan", "should-not-be-hidden")
        with self.assertRaisesRegex(ModelCandidateError, "must use null"):
            build_model_candidate_manifest(bad)

    def test_validator_rejects_tampered_accounting_and_identity(self):
        manifest = build_model_candidate_manifest(candidate_spec())
        tampered = copy.deepcopy(manifest)
        tampered["derived_accounting"]["steady_state_cartridge_bytes_per_token"] += 1
        with self.assertRaisesRegex(ModelCandidateError, "does not reproduce"):
            validate_model_candidate_manifest(tampered)

        tampered = copy.deepcopy(manifest)
        tampered["architecture"]["hidden_size"] += 1
        with self.assertRaisesRegex(ModelCandidateError, "candidate_id is not deterministic"):
            validate_model_candidate_manifest(tampered)

    def test_json_schema_accepts_built_manifest_when_jsonschema_available(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is optional")
        manifest = build_model_candidate_manifest(candidate_spec())
        schema = json.loads(
            (ROOT / "codesign/schemas/model_candidate_manifest.schema.json").read_text(
                encoding="utf-8"
            )
        )
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.validate(manifest, schema)

    def test_cli_finalizes_spec(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec_path = root / "spec.json"
            output_path = root / "candidate.json"
            spec_path.write_text(json.dumps(candidate_spec()), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                result = candidate_main(
                    [
                        "--spec",
                        str(spec_path),
                        "--output",
                        str(output_path),
                    ]
                )
            manifest = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        validate_model_candidate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
