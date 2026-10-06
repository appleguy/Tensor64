from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from tensor64_codesign.manifests import load_json
from tensor64_codesign.timeloop_adapter import (
    DEFAULT_PROFILE,
    TimeloopAdapterError,
    _parse_timeloop_stats,
    _timeloop_search_id,
    inspect_rsp_elf,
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
            spaces = {
                item["name"]: item
                for item in problem["problem"]["shape"]["data_spaces"]
            }
            self.assertEqual(spaces["WeightWordsU16"]["projection"], [[["O"]], [["G"]], [["P"]]])
            self.assertEqual(spaces["ActivationQ16"]["projection"], [[["G"]], [["P"]], [["L"]]])
            for name in ("GroupDotLo16", "GroupDotHi16"):
                self.assertEqual(spaces[name]["projection"], [[["O"]], [["G"]]])
                self.assertTrue(spaces[name]["read_write"])
            architecture = (output / "architecture.yaml").read_text(encoding="utf-8")
            self.assertTrue(architecture.startswith("# Timeloop v4"))
            self.assertIn("- !Component", architecture)
            self.assertIn("global_cycle_seconds: 1e-9", architecture)
            self.assertIn("technology: -1", architecture)
            mapper = json.loads((output / "mapper.yaml").read_text(encoding="utf-8"))
            self.assertEqual(mapper["mapper"]["optimization_metrics"], ["last_level_accesses"])
            mapspace = json.loads((output / "mapspace.yaml").read_text(encoding="utf-8"))
            self.assertEqual(mapspace["mapspace"]["template"], "ruby")
            self.assertTrue((output / "mapper.yaml").is_file())
            self.assertTrue((output / "mapspace.yaml").is_file())
            self.assertTrue((output / "projection.onnx").is_file())
            self.assertTrue((output / "layout_overlay.json").is_file())

            for candidate in candidates:
                constraints = json.loads(
                    (
                        output
                        / "candidates"
                        / candidate["candidate_id"]
                        / "constraints.yaml"
                    ).read_text(encoding="utf-8")
                )["constraints"]["targets"]
                targets = {item["target"]: item for item in constraints}
                self.assertNotIn("rsp_command", targets)
                factors = {}
                for target in ("rsp_lanes", "rsp_dmem", "rdram"):
                    factors[target] = {
                        name: int(value)
                        for factor in targets[target]["factors"]
                        for name, value in [factor.split("=", 1)]
                    }
                self.assertEqual(
                    {
                        rank: factors["rsp_lanes"][rank]
                        * factors["rsp_dmem"][rank]
                        * factors["rdram"][rank]
                        for rank in ("O", "G", "P", "L")
                    },
                    {"O": 768, "G": 8, "P": 16, "L": 4},
                )
                self.assertIn("outside Timeloop", candidate["timeloop_mapping_scope"])

    def test_parses_timeloop_stats_without_promoting_analytical_cycles_to_physical(self):
        stats = """Level 0
=== rsp_intmac ===
Computes (total)        : 393216
Level 2
=== rsp_dmem ===
        Effective size                  : 1024
    WeightWordsU16:
        Utilized capacity               : 512
    ActivationQ16:
        Utilized capacity               : 64
    GroupDotLo16:
        Utilized capacity               : 32
    GroupDotHi16:
        Utilized capacity               : 32
Level 3
=== rdram ===
    WeightWordsU16:
        Partition size                  : 98304
    ActivationQ16:
        Partition size                  : 512
    GroupDotLo16:
        Partition size                  : 6144
    GroupDotHi16:
        Partition size                  : 6144
Networks
Summary Stats
Cycles: 49152
"""
        parsed = _parse_timeloop_stats(stats)
        self.assertEqual(parsed["computes"], 393_216)
        self.assertEqual(parsed["analytical_cycles"], 49_152)
        self.assertEqual(
            parsed["rdram_unique_words_16bit"],
            {
                "WeightWordsU16": 98_304,
                "ActivationQ16": 512,
                "GroupDotLo16": 6_144,
                "GroupDotHi16": 6_144,
            },
        )
        self.assertEqual(parsed["rsp_dmem_utilized_words"], 640)
        self.assertEqual(parsed["rsp_dmem_effective_words"], 1_024)

    def test_measures_linked_rsp_imem_and_dmem_from_elf_sections(self):
        with tempfile.TemporaryDirectory() as temporary:
            names = b"\0.text\0.data\0.bss\0.shstrtab\0"
            section_offset = 52
            section_entry_size = 40
            section_count = 5
            names_offset = section_offset + section_entry_size * section_count
            header = (
                b"\x7fELF"
                + bytes([1, 2, 1])
                + bytes(9)
                + struct.pack(
                    ">HHIIIIIHHHHHH",
                    2,
                    8,
                    1,
                    0,
                    0,
                    section_offset,
                    0,
                    52,
                    0,
                    0,
                    section_entry_size,
                    section_count,
                    4,
                )
            )
            section_headers = [
                (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                (1, 1, 6, 0xA4001000, 0, 0xC78, 0, 0, 8, 0),
                (7, 1, 3, 0xA4000000, 0, 0xC60, 0, 0, 16, 0),
                (13, 8, 3, 0xA4000C60, 0, 0, 0, 0, 1, 0),
                (18, 3, 0, 0, names_offset, len(names), 0, 0, 1, 0),
            ]
            elf = Path(temporary) / "rsp_gemv_i4v.elf"
            elf.write_bytes(
                header
                + b"".join(struct.pack(">IIIIIIIIII", *section) for section in section_headers)
                + names
            )

            measured = inspect_rsp_elf(elf)
            self.assertEqual(measured["rsp_imem_linked_bytes"], 0xC78)
            self.assertEqual(measured["rsp_dmem_linked_bytes"], 0xC60)
            self.assertRegex(measured["rsp_elf_sha256"], r"^[0-9a-f]{64}$")

            with tempfile.TemporaryDirectory() as bundle_dir:
                manifest = write_timeloop_bundle(
                    pack_path=PACK,
                    output_dir=Path(bundle_dir) / "mapping",
                    rsp_elf_path=elf,
                )
            self.assertEqual(manifest["kernel"]["rsp_dmem_allocation_bytes"], 0xC60)
            self.assertEqual(manifest["hardware"]["rsp_imem_linked_bytes"], 0xC78)
            self.assertEqual(manifest["hardware"]["rsp_dmem_linked_bytes"], 0xC60)
            self.assertTrue(manifest["validation"]["rsp_imem_kernel_fit_verified"])
            self.assertTrue(manifest["validation"]["rsp_linked_elf_resources_verified"])

    def test_bundle_regeneration_retains_matching_timeloop_search_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "mapping"
            first = write_timeloop_bundle(pack_path=PACK, output_dir=output)
            input_names = ("problem.yaml", "architecture.yaml", "mapper.yaml", "mapspace.yaml")
            input_hashes = {
                name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                for name in input_names
            }
            first_candidate = first["candidates"][0]
            constraints_hash = hashlib.sha256(
                (
                    output
                    / "candidates"
                    / first_candidate["candidate_id"]
                    / "constraints.yaml"
                ).read_bytes()
            ).hexdigest()
            previous = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            previous["timeloop_search_runs"] = [
                {
                    "status": "completed",
                    "search_id": _timeloop_search_id(previous, input_hashes, constraints_hash),
                    "candidate_ids_supported": [item["candidate_id"] for item in first["candidates"]],
                }
            ]
            (output / "manifest.json").write_text(json.dumps(previous), encoding="utf-8")

            regenerated = write_timeloop_bundle(pack_path=PACK, output_dir=output)
            self.assertTrue(regenerated["validation"]["timeloop_search_executed"])
            self.assertEqual(len(regenerated["timeloop_search_runs"]), 1)
            self.assertIn("search verified", regenerated["phase2_status"])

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
