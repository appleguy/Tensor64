from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tensor64_codesign.chakra_plan import (
    ChakraPlanError,
    build_chakra_plan,
    validate_chakra_plan,
    write_chakra_plans,
    write_chakra_protobuf,
)
from tensor64_codesign.chakra_proto.et_def_pb2 import GlobalMetadata, Node
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


def _read_delimited(stream):
    first = stream.read(1)
    if not first:
        return None
    size = first[0] & 0x7F
    shift = 7
    while first[0] & 0x80:
        byte = stream.read(1)
        if not byte:
            raise AssertionError("truncated Chakra record length")
        first = byte
        size |= (first[0] & 0x7F) << shift
        shift += 7
        if shift > 35:
            raise AssertionError("invalid Chakra record length")
    payload = stream.read(size)
    if len(payload) != size:
        raise AssertionError("truncated Chakra protobuf record")
    return payload


def _attrs(message):
    result = {}
    for item in message.attr:
        selected = item.WhichOneof("value")
        value = getattr(item, selected)
        if selected.endswith("_list"):
            value = list(value.values)
        result[item.name] = value
    return result


class ChakraProjectionPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.mapping_dir = cls.root / "mapping"
        cls.manifest = write_timeloop_bundle(pack_path=PACK, output_dir=cls.mapping_dir)
        cls.full_slab_candidate = next(
            item for item in cls.manifest["candidates"] if item["mapping"]["command_rows"] == 768
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_full_slab_plan_has_complete_dag_accounting_and_no_timing(self):
        plan = build_chakra_plan(self.manifest, self.full_slab_candidate["candidate_id"])
        validate_chakra_plan(plan)
        accounting = plan["accounting"]
        self.assertEqual(accounting["pi_slab_bytes"], 221_184)
        self.assertEqual(accounting["sp_dma_weight_bytes"], 196_608)
        self.assertEqual(accounting["sp_dma_activation_bytes"], 1_024)
        self.assertEqual(accounting["sp_dma_group_dot_bytes"], 24_576)
        self.assertEqual(accounting["rsp_command_count"], 8)
        self.assertEqual(accounting["rsp_resident_chunk_count"], 192)
        self.assertEqual(accounting["rsp_mac_count"], 393_216)
        scratch = plan["resources"]["rsp_dmem"]["kernel_scratch_buffers"]
        self.assertEqual(scratch["resident_rows_per_weight_chunk"], self.manifest["kernel"]["rows_per_weight_chunk"])
        self.assertEqual(scratch["weight"]["bytes_each"], self.manifest["kernel"]["weight_buffer_bytes_each"])
        self.assertEqual(scratch["activation"]["bytes_each"], self.manifest["kernel"]["activation_buffer_bytes_each"])
        self.assertEqual(scratch["group_dot_output"]["bytes_each"], self.manifest["kernel"]["output_buffer_bytes_each"])
        self.assertFalse(plan["mapping_status"]["timeloop_search_executed"])
        self.assertFalse(plan["mapping_status"]["physical_timing_predicted"])
        self.assertEqual(plan["timing"]["status"], "not_present")
        self.assertTrue(all("duration_micros" not in node for node in plan["nodes"]))

    def test_manifest_kernel_geometry_is_validated_before_plan_materialization(self):
        changed_manifest = copy.deepcopy(self.manifest)
        changed_manifest["kernel"]["weight_buffer_bytes_each"] += 1
        with self.assertRaisesRegex(ChakraPlanError, "buffer geometry"):
            build_chakra_plan(changed_manifest, self.full_slab_candidate["candidate_id"])

    def test_linked_elf_footprint_is_charged_to_plan_resources(self):
        linked_manifest = copy.deepcopy(self.manifest)
        source_bytes = linked_manifest["kernel"]["rsp_dmem_allocation_bytes"]
        linked_dmem_bytes = 3_168
        linked_imem_bytes = 3_192
        linked_manifest["kernel"].update({
            "rsp_dmem_source_allocation_bytes": source_bytes,
            "rsp_dmem_linked_bytes": linked_dmem_bytes,
            "rsp_imem_linked_bytes": linked_imem_bytes,
            "rsp_dmem_allocation_bytes": max(source_bytes, linked_dmem_bytes),
        })
        linked_manifest["hardware"].update({
            "rsp_dmem_linked_bytes": linked_dmem_bytes,
            "rsp_imem_linked_bytes": linked_imem_bytes,
            "rsp_dmem_allocation_bytes": max(source_bytes, linked_dmem_bytes),
        })
        for candidate in linked_manifest["candidates"]:
            candidate["accounting"]["rsp_dmem_buffer_allocation_bytes"] = max(
                source_bytes, linked_dmem_bytes
            )

        baseline = build_chakra_plan(
            self.manifest, self.full_slab_candidate["candidate_id"]
        )
        linked = build_chakra_plan(
            linked_manifest, self.full_slab_candidate["candidate_id"]
        )
        self.assertEqual(
            linked["resources"]["rsp_dmem"]["kernel_allocation_bytes"],
            linked_dmem_bytes,
        )
        self.assertEqual(
            linked["resources"]["rsp_dmem"]["slack_bytes"],
            linked_manifest["hardware"]["rsp_dmem_capacity_bytes"] - linked_dmem_bytes,
        )
        self.assertEqual(
            [node["plan_node_id"] for node in linked["nodes"]],
            [node["plan_node_id"] for node in baseline["nodes"]],
        )

        oversized_manifest = copy.deepcopy(linked_manifest)
        oversized_bytes = oversized_manifest["hardware"]["rsp_dmem_capacity_bytes"] + 1
        oversized_manifest["kernel"]["rsp_dmem_linked_bytes"] = oversized_bytes
        oversized_manifest["kernel"]["rsp_dmem_allocation_bytes"] = oversized_bytes
        oversized_manifest["hardware"]["rsp_dmem_linked_bytes"] = oversized_bytes
        oversized_manifest["hardware"]["rsp_dmem_allocation_bytes"] = oversized_bytes
        with self.assertRaisesRegex(ChakraPlanError, "linked RSP DMEM sections"):
            build_chakra_plan(
                oversized_manifest, self.full_slab_candidate["candidate_id"]
            )

    def test_prefetch_and_buffer_reuse_dependencies_match_rsp_kernel(self):
        plan = build_chakra_plan(self.manifest, self.full_slab_candidate["candidate_id"])
        by_key = {node["logical_key"]: node for node in plan["nodes"]}
        weight0 = by_key["command/g0/r0/weight-dma/0"]
        weight1 = by_key["command/g0/r0/weight-dma/1"]
        compute0 = by_key["command/g0/r0/rsp-compute/0"]
        output0 = by_key["command/g0/r0/output-dma/0"]
        compute1 = by_key["command/g0/r0/rsp-compute/1"]

        self.assertIn(weight0["plan_node_id"], weight1["ctrl_deps"])
        self.assertNotIn(compute0["plan_node_id"], weight1["data_deps"] + weight1["ctrl_deps"])
        self.assertNotIn(weight1["plan_node_id"], compute0["data_deps"] + compute0["ctrl_deps"])
        self.assertIn(compute0["plan_node_id"], output0["data_deps"])
        self.assertIn(weight1["plan_node_id"], output0["ctrl_deps"])
        self.assertIn(output0["plan_node_id"], compute1["ctrl_deps"])
        self.assertEqual(weight0["attributes"]["tensor64.buffer_id"], "rsp_dmem.weight0")
        self.assertEqual(weight1["attributes"]["tensor64.buffer_id"], "rsp_dmem.weight1")
        self.assertEqual(output0["attributes"]["tensor64.buffer_id"], "rsp_dmem.output0")

    def test_chakra_protobuf_round_trip_uses_standard_messages_and_zero_timing(self):
        plan = build_chakra_plan(self.manifest, self.full_slab_candidate["candidate_id"])
        with tempfile.TemporaryDirectory() as temporary:
            protobuf_path = Path(temporary) / "plan.chakra.et"
            write_chakra_protobuf(plan, protobuf_path)
            with protobuf_path.open("rb") as stream:
                metadata_payload = _read_delimited(stream)
                self.assertIsNotNone(metadata_payload)
                metadata = GlobalMetadata.FromString(metadata_payload)
                node_payloads = []
                while (payload := _read_delimited(stream)) is not None:
                    node_payloads.append(payload)

        self.assertEqual(metadata.version, "1.0.0")
        metadata_attrs = _attrs(metadata)
        self.assertEqual(metadata_attrs["tensor64.artifact_kind"], "EXECUTION_PLAN")
        self.assertEqual(metadata_attrs["tensor64.plan_id"], plan["plan_id"])
        self.assertEqual(len(node_payloads), len(plan["nodes"]))
        nodes = [Node.FromString(payload) for payload in node_payloads]
        self.assertEqual([node.id for node in nodes], list(range(1, len(nodes) + 1)))
        for protobuf_node, json_node in zip(nodes, plan["nodes"], strict=True):
            self.assertEqual(protobuf_node.start_time_micros, 0)
            self.assertEqual(protobuf_node.duration_micros, 0)
            self.assertEqual(_attrs(protobuf_node)["tensor64.plan_node_id"], json_node["plan_node_id"])

    def test_default_writer_emits_all_candidates_with_readable_dumps(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "plans"
            bundle = write_chakra_plans(mapping_bundle_dir=self.mapping_dir, output_dir=output_dir)
            self.assertEqual(len(bundle["plans"]), len(self.manifest["candidates"]))
            self.assertEqual(bundle["timing_status"], "not_present")
            for entry in bundle["plans"]:
                candidate_dir = output_dir / entry["candidate_id"]
                plan = json.loads((candidate_dir / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(plan["plan_id"], entry["plan_id"])
                self.assertTrue((candidate_dir / "plan.chakra.et").is_file())
                readable = (candidate_dir / "plan.txt").read_text(encoding="utf-8")
                self.assertIn("timing: absent", readable)
                self.assertIn("RSP_GEMV_CHUNK", readable)

    def test_validator_rejects_cycles_and_timing_values(self):
        plan = build_chakra_plan(self.manifest, self.full_slab_candidate["candidate_id"])
        plan["nodes"][0]["data_deps"].append(plan["nodes"][-1]["plan_node_id"])
        with self.assertRaisesRegex(ChakraPlanError, "cycle"):
            validate_chakra_plan(plan)

        plan = build_chakra_plan(self.manifest, self.full_slab_candidate["candidate_id"])
        plan["nodes"][0]["duration_micros"] = 1
        with self.assertRaisesRegex(ChakraPlanError, "timing values"):
            validate_chakra_plan(plan)

        plan = build_chakra_plan(self.manifest, self.full_slab_candidate["candidate_id"])
        plan["nodes"][1]["plan_node_id"] = "plan_node_corrupted"
        with self.assertRaisesRegex(ChakraPlanError, "not deterministic"):
            validate_chakra_plan(plan)


if __name__ == "__main__":
    unittest.main()
