from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.calibration import EVENT_FEATURES, build_cost_calibration
from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.heldout_cases import build_heldout_case_set
from tensor64_codesign.heldout_validation import (
    HeldoutValidationError,
    build_heldout_freeze,
    build_heldout_validation,
    main as heldout_main,
)
from tensor64_codesign.ids import stable_id
from tensor64_codesign.scheduler import predict_plan
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"
PHYSICAL_HZ = 46_875_000


class HeldoutValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        bundle = write_timeloop_bundle(pack_path=PACK, output_dir=root / "mapping")
        candidate = next(
            item
            for item in bundle["candidates"]
            if item["mapping"]["command_rows"] == 768
        )
        cls.plan = build_chakra_plan(bundle, candidate["candidate_id"])
        cls.plan["lineage"]["profile_binding_status"] = "runtime_captured"

        cls.fit_records = []
        event_index = 0
        for event_kind, (feature_kind, duration_semantics) in EVENT_FEATURES.items():
            node = next(
                item for item in cls.plan["nodes"] if item["event_kind"] == event_kind
            )
            attrs = node["attributes"]
            if feature_kind == "bytes":
                target = attrs["tensor64.bytes"]
            elif feature_kind == "bytes_rw":
                target = attrs.get("tensor64.bytes_read", 0) + attrs.get(
                    "tensor64.bytes_written", 0
                )
            else:
                target = attrs["tensor64.mac_count"]
            features = sorted({max(1, target // 2), max(1, target), max(1, target * 2)})
            while len(features) < 2:
                features.append(features[-1] + 1)
            for feature in features:
                event_index += 1
                duration = 500 + feature
                raw = {
                    "event_kind": event_kind,
                    "feature_kind": feature_kind,
                    "duration_semantics": duration_semantics,
                    "work_boundary": attrs["tensor64.work_boundary"],
                }
                if event_kind == "RSP_GEMV_CHUNK":
                    raw["kernel_id"] = cls.plan["lineage"]["kernel_id"]
                cls.fit_records.append(
                    {
                        "schema_version": 1,
                        "record_type": "tensor64.measurement",
                        "tag": "T64BENCH/COST_PRIMITIVE",
                        "source_kind": "physical",
                        "clock_domain": "physical_console_cp0_count",
                        "ticks_per_second": PHYSICAL_HZ,
                        "run_id": stable_id(
                            "run", "heldout-fit-fixture", event_kind, event_index
                        ),
                        "event_index": 0,
                        "hardware_profile_id": cls.plan["lineage"][
                            "hardware_profile_id"
                        ],
                        "calibration_revision": cls.plan["lineage"][
                            "calibration_revision"
                        ],
                        "hardware_profile_dimensions": {
                            "profile_binding_status": "runtime_captured"
                        },
                        "capture_provenance": {"capture_state": "complete"},
                        "raw_fields": raw,
                        "measurements": {
                            "cost_feature_value": feature,
                            "cost_duration_lower_ticks": duration - 1,
                            "cost_duration_upper_ticks": duration + 1,
                        },
                    }
                )

        cls.calibration = build_cost_calibration(
            plan=cls.plan, records=cls.fit_records
        )
        cls.prediction = predict_plan(cls.plan, cls.calibration)
        cls.case_set = build_heldout_case_set(
            [cls.plan], expected_case_count=1
        )
        cls.freeze = build_heldout_freeze(
            case_set=cls.case_set,
            plan=cls.plan,
            prediction=cls.prediction,
            calibration=cls.calibration,
            calibration_records=cls.fit_records,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _heldout_records(self, *, run_id=None, uncertainty=2):
        if run_id is None:
            run_id = stable_id("run", "heldout-physical-fixture")
        lineage = self.plan["lineage"]
        records = []
        for event_index, predicted in enumerate(self.prediction["nodes"]):
            node = next(
                item
                for item in self.plan["nodes"]
                if item["plan_node_id"] == predicted["plan_node_id"]
            )
            start = predicted["start_ticks"]["estimate"] + 10_000
            end = predicted["end_ticks"]["estimate"] + 10_000
            ids = {
                key: lineage[key]
                for key in (
                    "model_revision_id",
                    "semantic_op_id",
                    "layout_id",
                    "candidate_id",
                    "mapping_id",
                    "kernel_id",
                )
            }
            records.append(
                {
                    "schema_version": 1,
                    "record_type": "tensor64.measurement",
                    "tag": "T64BENCH/HELDOUT_COMPOSED",
                    "source_kind": "physical",
                    "clock_domain": "physical_console_cp0_count",
                    "ticks_per_second": PHYSICAL_HZ,
                    "run_id": run_id,
                    "event_index": event_index,
                    "hardware_profile_id": lineage["hardware_profile_id"],
                    "calibration_revision": lineage["calibration_revision"],
                    "hardware_profile_dimensions": {
                        "profile_binding_status": "runtime_captured"
                    },
                    "capture_provenance": {"capture_state": "complete"},
                    "raw_fields": {
                        **ids,
                        "event_kind": node["event_kind"],
                        "resource_id": node["resource_id"],
                        "plan_node_id": node["plan_node_id"],
                        "raw_start_counter": str(start + 100_000),
                        "raw_end_counter": str(end + 100_000),
                    },
                    "measurements": {
                        "trace_start_ticks": start,
                        "trace_end_ticks": end,
                        "trace_uncertainty_ticks": uncertainty,
                    },
                    **ids,
                    "plan_node_id": node["plan_node_id"],
                }
            )
        return records

    def test_exact_replayed_schedule_produces_zero_wall_residual(self):
        artifact = build_heldout_validation(
            case_set=self.case_set,
            plan=self.plan,
            prediction=self.prediction,
            calibration=self.calibration,
            calibration_records=self.fit_records,
            heldout_freeze=self.freeze,
            heldout_records=self._heldout_records(),
        )
        self.assertEqual(
            artifact["artifact_kind"], "tensor64_heldout_physical_validation"
        )
        self.assertTrue(
            artifact["heldout_contract"][
                "physical_run_ids_disjoint_from_calibration_input"
            ]
        )
        self.assertTrue(
            artifact["heldout_contract"][
                "pre_observation_prediction_freeze_verified"
            ]
        )
        self.assertEqual(artifact["heldout_freeze_id"], self.freeze["freeze_id"])
        self.assertEqual(artifact["case_set_id"], self.case_set["case_set_id"])
        self.assertEqual(artifact["case_id"], self.freeze["case_id"])
        self.assertTrue(
            artifact["heldout_contract"]["preregistered_case_set_verified"]
        )
        self.assertTrue(
            artifact["heldout_contract"][
                "schedule_structure_matches_preregistered_case"
            ]
        )
        self.assertEqual(artifact["summary"]["physical_run_count"], 1)
        self.assertEqual(
            artifact["validations"][0][
                "wall_residual_ticks_observed_minus_prediction"
            ],
            0,
        )
        self.assertEqual(
            artifact["validations"][0]["fit_leakage_check"]["status"], "disjoint"
        )
        self.assertEqual(
            artifact["validations"][0]["domain_status"][
                "primitive_feature_domain"
            ],
            "in_domain_by_prediction_construction",
        )

    def test_calibration_run_reuse_is_rejected_as_leakage(self):
        leaked_run_id = self.fit_records[0]["run_id"]
        with self.assertRaisesRegex(HeldoutValidationError, "leakage"):
            build_heldout_validation(
                case_set=self.case_set,
                plan=self.plan,
                prediction=self.prediction,
                calibration=self.calibration,
                calibration_records=self.fit_records,
                heldout_freeze=self.freeze,
                heldout_records=self._heldout_records(run_id=leaked_run_id),
            )

    def test_incomplete_physical_schedule_is_rejected(self):
        rows = self._heldout_records()
        rows.pop()
        with self.assertRaisesRegex(HeldoutValidationError, "does not cover every plan node"):
            build_heldout_validation(
                case_set=self.case_set,
                plan=self.plan,
                prediction=self.prediction,
                calibration=self.calibration,
                calibration_records=self.fit_records,
                heldout_freeze=self.freeze,
                heldout_records=rows,
            )

    def test_changed_freeze_is_rejected_before_physical_scoring(self):
        freeze = copy.deepcopy(self.freeze)
        freeze["prediction_chain_fingerprints"]["prediction_sha256"] = "0" * 64
        with self.assertRaisesRegex(HeldoutValidationError, "held-out freeze"):
            build_heldout_validation(
                case_set=self.case_set,
                plan=self.plan,
                prediction=self.prediction,
                calibration=self.calibration,
                calibration_records=self.fit_records,
                heldout_freeze=freeze,
                heldout_records=self._heldout_records(),
            )

    def test_changed_case_set_after_freeze_is_rejected(self):
        changed = copy.deepcopy(self.case_set)
        changed["cases"] = []
        changed["case_count"] = 0
        with self.assertRaises(HeldoutValidationError):
            build_heldout_validation(
                case_set=changed,
                plan=self.plan,
                prediction=self.prediction,
                calibration=self.calibration,
                calibration_records=self.fit_records,
                heldout_freeze=self.freeze,
                heldout_records=self._heldout_records(),
            )

    def test_nonreproducible_prediction_is_rejected(self):
        prediction = copy.deepcopy(self.prediction)
        prediction["wall_time_ticks"]["estimate"] += 1
        with self.assertRaisesRegex(
            HeldoutValidationError, "prediction artifact does not reproduce"
        ):
            build_heldout_validation(
                case_set=self.case_set,
                plan=self.plan,
                prediction=prediction,
                calibration=self.calibration,
                calibration_records=self.fit_records,
                heldout_freeze=self.freeze,
                heldout_records=self._heldout_records(),
            )

    def test_slower_terminal_reports_outside_prediction_upper(self):
        rows = self._heldout_records(uncertainty=0)
        terminal = self.plan["terminal_node_id"]
        target = next(row for row in rows if row["plan_node_id"] == terminal)
        extra = self.prediction["wall_time_ticks"]["upper"] + 10_000
        target["measurements"]["trace_end_ticks"] += extra
        target["raw_fields"]["raw_end_counter"] = str(
            int(target["raw_fields"]["raw_end_counter"]) + extra
        )
        artifact = build_heldout_validation(
            case_set=self.case_set,
            plan=self.plan,
            prediction=self.prediction,
            calibration=self.calibration,
            calibration_records=self.fit_records,
            heldout_freeze=self.freeze,
            heldout_records=rows,
        )
        self.assertIn(
            "slower_than_prediction_upper",
            artifact["validations"][0]["wall_interval_relation"],
        )
        self.assertGreater(
            artifact["validations"][0]["wall_absolute_percentage_error"], 0
        )

    def test_cli_writes_reproducible_validation_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case_set_path = root / "case-set.json"
            plan_path = root / "plan.json"
            prediction_path = root / "prediction.json"
            calibration_path = root / "calibration.json"
            freeze_path = root / "heldout-freeze.json"
            fit_path = root / "fit.jsonl"
            heldout_path = root / "heldout.jsonl"
            output_path = root / "validation.json"
            case_set_path.write_text(json.dumps(self.case_set), encoding="utf-8")
            plan_path.write_text(json.dumps(self.plan), encoding="utf-8")
            prediction_path.write_text(json.dumps(self.prediction), encoding="utf-8")
            calibration_path.write_text(json.dumps(self.calibration), encoding="utf-8")
            freeze_path.write_text(json.dumps(self.freeze), encoding="utf-8")
            fit_path.write_text(
                "".join(json.dumps(row) + "\n" for row in self.fit_records),
                encoding="utf-8",
            )
            heldout_path.write_text(
                "".join(json.dumps(row) + "\n" for row in self._heldout_records()),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                result = heldout_main(
                    [
                        "--case-set",
                        str(case_set_path),
                        "--plan",
                        str(plan_path),
                        "--prediction",
                        str(prediction_path),
                        "--calibration",
                        str(calibration_path),
                        "--fit-records",
                        str(fit_path),
                        "--freeze",
                        str(freeze_path),
                        "--heldout-records",
                        str(heldout_path),
                        "--output",
                        str(output_path),
                    ]
                )
            artifact = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result, 0)
        self.assertEqual(artifact["summary"]["physical_run_count"], 1)


if __name__ == "__main__":
    unittest.main()
