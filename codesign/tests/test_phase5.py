from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.calibration import EVENT_FEATURES, build_cost_calibration
from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.ids import stable_id
from tensor64_codesign.perfetto import (
    PerfettoError,
    build_perfetto_trace,
    main as perfetto_main,
)
from tensor64_codesign.scheduler import predict_plan
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"
PHYSICAL_HZ = 46_875_000


class PerfettoExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        bundle = write_timeloop_bundle(pack_path=PACK, output_dir=root / "mapping")
        candidate = next(
            item for item in bundle["candidates"]
            if item["mapping"]["command_rows"] == 768
        )
        cls.plan = build_chakra_plan(bundle, candidate["candidate_id"])
        # Unit-only calibration fixture. These values are not N64 measurements.
        cls.plan["lineage"]["profile_binding_status"] = "runtime_captured"
        fit_records = []
        event_index = 0
        for event_kind, (feature_kind, duration_semantics) in EVENT_FEATURES.items():
            node = next(item for item in cls.plan["nodes"] if item["event_kind"] == event_kind)
            attrs = node["attributes"]
            if feature_kind == "bytes":
                target = attrs["tensor64.bytes"]
            elif feature_kind == "bytes_rw":
                target = attrs.get("tensor64.bytes_read", 0) + attrs.get("tensor64.bytes_written", 0)
            else:
                target = attrs["tensor64.mac_count"]
            for feature in (max(1, target // 2), max(1, target), max(1, target * 2)):
                event_index += 1
                duration = 500 + feature
                raw = {
                    "event_kind": event_kind,
                    "feature_kind": feature_kind,
                    "duration_semantics": duration_semantics,
                    "work_boundary": attrs["tensor64.work_boundary"],
                }
                if event_kind.startswith("SP_DMA_"):
                    raw["rdram_mod_16"] = str(attrs["tensor64.rdram_mod_16"])
                    raw["rsp_dmem_mod_16"] = str(attrs["tensor64.rsp_dmem_mod_16"])
                if event_kind == "RSP_GEMV_CHUNK":
                    raw["kernel_id"] = cls.plan["lineage"]["kernel_id"]
                fit_records.append({
                    "tag": "T64BENCH/COST_PRIMITIVE",
                    "source_kind": "physical",
                    "clock_domain": "physical_console_cp0_count",
                    "ticks_per_second": PHYSICAL_HZ,
                    "run_id": stable_id("run", "phase5-fixture", event_index),
                    "event_index": 0,
                    "hardware_profile_id": cls.plan["lineage"]["hardware_profile_id"],
                    "calibration_revision": cls.plan["lineage"]["calibration_revision"],
                    "hardware_profile_dimensions": {"profile_binding_status": "runtime_captured"},
                    "capture_provenance": {"capture_state": "complete"},
                    "raw_fields": raw,
                    "measurements": {
                        "cost_feature_value": feature,
                        "cost_duration_lower_ticks": duration - 1,
                        "cost_duration_upper_ticks": duration + 1,
                    },
                })
        calibration = build_cost_calibration(plan=cls.plan, records=fit_records)
        cls.prediction = predict_plan(cls.plan, calibration)
        cls.node_index = {node["plan_node_id"]: node for node in cls.plan["nodes"]}
        target_node = next(
            node for node in cls.plan["nodes"]
            if node["data_deps"] or node["ctrl_deps"]
        )
        source_node_id = (target_node["data_deps"] or target_node["ctrl_deps"])[0]
        cls.source_node = cls.node_index[source_node_id]
        cls.target_node = target_node

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _measurement(self, node, *, run_id, source_kind="physical", start=46_875, end=93_750):
        lineage = self.plan["lineage"]
        profile_id = lineage["hardware_profile_id"]
        revision = lineage["calibration_revision"]
        clock_domain = "physical_console_cp0_count"
        hz = PHYSICAL_HZ
        if source_kind == "ares":
            profile_id = stable_id("hardware_profile", "ares-fixture")
            revision = stable_id("calibration_revision", "ares-fixture")
            clock_domain = "ares_guest_cp0_count"
            hz = 93_750_000
        ids = {
            key: lineage[key]
            for key in (
                "model_revision_id", "semantic_op_id", "layout_id", "candidate_id",
                "mapping_id", "kernel_id",
            )
        }
        return {
            "schema_version": 1,
            "record_type": "tensor64.measurement",
            "tag": "T64BENCH/COST_PRIMITIVE",
            "source_kind": source_kind,
            "clock_domain": clock_domain,
            "ticks_per_second": hz,
            "run_id": run_id,
            "event_index": 0,
            "hardware_profile_id": profile_id,
            "calibration_revision": revision,
            "hardware_profile_dimensions": {
                "profile_binding_status": "runtime_captured" if source_kind == "physical" else "emulator"
            },
            "capture_provenance": {"capture_state": "complete"},
            "raw_fields": {
                **ids,
                "event_kind": node["event_kind"],
                "plan_node_id": node["plan_node_id"],
                "raw_start_counter": str(start + 100_000),
                "raw_end_counter": str(end + 100_000),
            },
            "measurements": {
                "trace_start_ticks": start,
                "trace_end_ticks": end,
                "trace_uncertainty_ticks": 2,
            },
            **ids,
            "plan_node_id": node["plan_node_id"],
        }

    def test_prediction_and_physical_observation_export_with_id_flows(self):
        physical_run = stable_id("run", "phase5-physical")
        ares_run = stable_id("run", "phase5-ares")
        records = [
            self._measurement(self.source_node, run_id=physical_run),
            self._measurement(self.target_node, run_id=physical_run, start=140_625, end=187_500),
            self._measurement(self.source_node, run_id=ares_run, source_kind="ares"),
            self._measurement(self.target_node, run_id=ares_run, source_kind="ares", start=281_250, end=375_000),
            {
                "record_type": "tensor64.measurement",
                "tag": "LAYER_ARCHETYPE",
                "source_kind": "physical",
                "raw_fields": {},
                "measurements": {},
            },
        ]
        events, summary = build_perfetto_trace(self.plan, self.prediction, records)
        prediction_slices = [
            event for event in events
            if event.get("ph") == "X" and event.get("cat") == "tensor64.prediction"
        ]
        physical_slices = [
            event for event in events
            if event.get("ph") == "X" and event.get("cat") == "tensor64.physical"
        ]
        ares_slices = [
            event for event in events
            if event.get("ph") == "X" and event.get("cat") == "tensor64.ares"
        ]
        flows = [event for event in events if event.get("ph") == "s"]
        self.assertEqual(len(prediction_slices), len(self.plan["nodes"]))
        self.assertEqual(len(physical_slices), 2)
        self.assertEqual(len(ares_slices), 2)
        self.assertEqual(summary["records_without_plan_node_id"], 1)
        self.assertFalse(summary["clock_matching_used"])
        self.assertTrue(any(
            event["args"].get("tensor64.plan_node_id") == self.source_node["plan_node_id"]
            and event["args"].get("tensor64.provenance") == "PHYSICAL_MEASUREMENT"
            and event["args"].get("tensor64.raw_start_counter") == 146_875
            for event in physical_slices
        ))
        self.assertTrue(all(
            event["args"]["tensor64.provenance"] == "EMULATOR_OBSERVATION"
            for event in ares_slices
        ))
        prediction_edge_count = sum(
            len(node["data_deps"]) + len(node["ctrl_deps"])
            for node in self.plan["nodes"]
        )
        self.assertEqual(summary["dependency_flow_pairs"], prediction_edge_count + 2)
        self.assertGreaterEqual(len(flows), prediction_edge_count)
        self.assertTrue(any(event.get("ph") == "C" for event in events))

    def test_plan_node_id_requires_explicit_event_interval_and_raw_counters(self):
        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-incomplete"),
        )
        del record["measurements"]["trace_end_ticks"]
        with self.assertRaisesRegex(PerfettoError, "trace_end_ticks"):
            build_perfetto_trace(self.plan, self.prediction, [record])

        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-no-raw-counter"),
        )
        del record["raw_fields"]["raw_end_counter"]
        with self.assertRaisesRegex(PerfettoError, "preserve raw_start_counter"):
            build_perfetto_trace(self.plan, self.prediction, [record])

    def test_unknown_plan_node_or_wrong_event_kind_is_rejected(self):
        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-wrong-node"),
        )
        record["plan_node_id"] = stable_id("plan_node", "not-in-this-plan")
        record["raw_fields"]["plan_node_id"] = record["plan_node_id"]
        with self.assertRaisesRegex(PerfettoError, "outside this plan"):
            build_perfetto_trace(self.plan, self.prediction, [record])

        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-wrong-event"),
        )
        record["raw_fields"]["event_kind"] = "Q16_MATVEC"
        with self.assertRaisesRegex(PerfettoError, "event_kind does not match"):
            build_perfetto_trace(self.plan, self.prediction, [record])

        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-conflicting-node"),
        )
        record["raw_fields"]["plan_node_id"] = self.target_node["plan_node_id"]
        with self.assertRaisesRegex(PerfettoError, "plan_node_id values disagree"):
            build_perfetto_trace(self.plan, self.prediction, [record])

        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-wrong-resource"),
        )
        record["raw_fields"]["resource_id"] = (
            "cpu" if self.source_node["resource_id"] != "cpu" else "rsp"
        )
        with self.assertRaisesRegex(PerfettoError, "resource_id does not match"):
            build_perfetto_trace(self.plan, self.prediction, [record])

    def test_physical_hardware_profile_must_match_prediction(self):
        record = self._measurement(
            self.source_node,
            run_id=stable_id("run", "phase5-other-profile"),
        )
        record["hardware_profile_id"] = stable_id("hardware_profile", "other-console")
        with self.assertRaisesRegex(PerfettoError, "does not match hardware_profile_id"):
            build_perfetto_trace(self.plan, self.prediction, [record])

    def test_cli_writes_perfetto_openable_json_event_array(self):
        run_id = stable_id("run", "phase5-cli")
        records = [
            self._measurement(self.source_node, run_id=run_id),
            self._measurement(self.target_node, run_id=run_id, start=140_625, end=187_500),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_path = root / "plan.json"
            prediction_path = root / "prediction.json"
            records_path = root / "measurements.jsonl"
            output_path = root / "trace.perfetto.json"
            plan_path.write_text(json.dumps(self.plan), encoding="utf-8")
            prediction_path.write_text(json.dumps(self.prediction), encoding="utf-8")
            records_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                result = perfetto_main([
                    "--plan", str(plan_path),
                    "--prediction", str(prediction_path),
                    "--records", str(records_path),
                    "--output", str(output_path),
                ])
            trace = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertIsInstance(trace, list)
        self.assertTrue(any(event.get("ph") == "X" for event in trace))
        self.assertTrue(any(event.get("ph") == "s" for event in trace))


if __name__ == "__main__":
    unittest.main()
