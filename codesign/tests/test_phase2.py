from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tensor64_codesign.manifests import load_json
from tensor64_codesign.timeloop_adapter import (
    DEFAULT_PROFILE,
    TimeloopAdapterError,
    write_timeloop_bundle,
)


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


class TimeloopProjectionAdapterTests(unittest.TestCase):
    def test_generates_v4_inputs_and_multiple_resource_legal_mappings(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "mapping"
            manifest = write_timeloop_bundle(pack_path=PACK, output_dir=output)

            self.assertEqual(manifest["artifact_kind"], "tensor64_timeloop_v4_projection_export")
            self.assertEqual(manifest["timeloop_schema_version"], 0.4)
            self.assertEqual(manifest["contract"]["mac_count"], 393_216)
            self.assertEqual(manifest["contract"]["scalar_multiply_plus_accumulate_count"], 786_432)
            self.assertEqual(manifest["contract"]["weight_code_bytes"], 196_608)
            self.assertEqual(manifest["contract"]["weight_metadata_bytes"], 24_576)
            self.assertEqual(manifest["contract"]["deployed_parameter_bytes"], 221_184)
            self.assertEqual(manifest["contract"]["group_dot_bytes"], 24_576)

            candidates = manifest["candidates"]
            self.assertEqual(
                [item["mapping"]["command_rows"] for item in candidates],
                [32, 64, 128, 256, 768],
            )
            self.assertEqual(len({item["mapping_id"] for item in candidates}), 5)
            self.assertEqual(len({item["candidate_id"] for item in candidates}), 5)
            self.assertEqual(
                {path.name for path in (output / "candidates").iterdir() if path.is_dir()},
                {item["candidate_id"] for item in candidates},
            )
            self.assertEqual(candidates[0]["accounting"]["rsp_command_count"], 192)
            self.assertEqual(candidates[-1]["accounting"]["rsp_command_count"], 8)
            self.assertEqual(candidates[0]["accounting"]["sp_dma_to_dmem_activation_bytes"], 24_576)
            self.assertEqual(candidates[-1]["accounting"]["sp_dma_to_dmem_activation_bytes"], 1_024)
            self.assertEqual(manifest["hardware"]["rsp_dmem_allocation_bytes"], 2_624)
            self.assertEqual(manifest["hardware"]["rsp_dmem_capacity_bytes"], 4_096)
            self.assertEqual(manifest["hardware"]["rdram_projection_working_set_bytes"], 249_888)
            self.assertEqual(manifest["hardware"]["profile_kind"], "physical")
            self.assertFalse(manifest["validation"]["physical_timing_predicted"])
            self.assertFalse(manifest["validation"]["timeloop_search_executed"])
            self.assertFalse(manifest["validation"]["rsp_imem_kernel_fit_verified"])

            problem = json.loads((output / "problem.yaml").read_text(encoding="utf-8"))
            self.assertEqual(problem["problem"]["shape"]["dimensions"], ["O", "G", "P", "L"])
            self.assertEqual(problem["problem"]["instance"], {"O": 768, "G": 8, "P": 16, "L": 4})
            architecture = (output / "architecture.yaml").read_text(encoding="utf-8")
            self.assertTrue(architecture.startswith("# Timeloop v4"))
            self.assertIn("- !Component", architecture)
            self.assertTrue((output / "mapper.yaml").is_file())
            self.assertTrue((output / "mapspace.yaml").is_file())
            self.assertTrue((output / "projection.onnx").is_file())
            self.assertTrue((output / "layout_overlay.json").is_file())

    def test_ids_do_not_depend_on_output_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = write_timeloop_bundle(
                pack_path=PACK, output_dir=Path(temporary) / "first"
            )
            second = write_timeloop_bundle(
                pack_path=PACK, output_dir=Path(temporary) / "second"
            )
        self.assertEqual(
            [item["mapping_id"] for item in first["candidates"]],
            [item["mapping_id"] for item in second["candidates"]],
        )
        self.assertEqual(
            [item["candidate_id"] for item in first["candidates"]],
            [item["candidate_id"] for item in second["candidates"]],
        )

    def test_regeneration_removes_only_stale_adapter_candidate_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "mapping"
            first = write_timeloop_bundle(pack_path=PACK, output_dir=output)
            note = output / "candidates" / "user-note.txt"
            note.write_text("preserve this file", encoding="utf-8")
            changed_kernel = root / "rsp_gemv_i4v.S"
            source = (ROOT / "benchmarks/n64/rsp/rsp_gemv_i4v.S").read_text(encoding="utf-8")
            changed_kernel.write_text(source + "\n# test-only source revision\n", encoding="utf-8")
            second = write_timeloop_bundle(
                pack_path=PACK,
                output_dir=output,
                kernel_source_path=changed_kernel,
            )

            first_ids = {item["candidate_id"] for item in first["candidates"]}
            second_ids = {item["candidate_id"] for item in second["candidates"]}
            directories = {
                path.name
                for path in (output / "candidates").iterdir()
                if path.is_dir()
            }
            self.assertNotEqual(first_ids, second_ids)
            self.assertEqual(directories, second_ids)
            self.assertEqual(note.read_text(encoding="utf-8"), "preserve this file")

    def test_malformed_previous_manifest_does_not_delete_unlisted_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "mapping"
            first = write_timeloop_bundle(pack_path=PACK, output_dir=output)
            old_id = first["candidates"][0]["candidate_id"]
            manifest_path = output / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "artifact_kind": "tensor64_timeloop_v4_projection_export",
                        "candidates": {"unexpected": "shape"},
                    }
                ),
                encoding="utf-8",
            )
            changed_kernel = root / "rsp_gemv_i4v.S"
            source = (ROOT / "benchmarks/n64/rsp/rsp_gemv_i4v.S").read_text(
                encoding="utf-8"
            )
            changed_kernel.write_text(source + "\n# new test-only revision\n", encoding="utf-8")

            second = write_timeloop_bundle(
                pack_path=PACK,
                output_dir=output,
                kernel_source_path=changed_kernel,
            )

            self.assertNotEqual(
                {item["candidate_id"] for item in first["candidates"]},
                {item["candidate_id"] for item in second["candidates"]},
            )
            self.assertTrue((output / "candidates" / old_id).is_dir())

    def test_rejects_dmem_capacity_below_kernel_reservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = load_json(DEFAULT_PROFILE)
            for resource in profile["resources"]:
                if resource["id"] == "rsp_dmem":
                    resource["constraints"]["capacity_bytes"] = 2_623
            profile_path = Path(temporary) / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(TimeloopAdapterError, "DMEM has only"):
                write_timeloop_bundle(
                    pack_path=PACK,
                    output_dir=Path(temporary) / "mapping",
                    resource_manifest_path=profile_path,
                )


if __name__ == "__main__":
    unittest.main()
