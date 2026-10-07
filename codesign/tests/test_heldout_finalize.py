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
from tensor64_codesign.heldout_finalize import (
    HeldoutFinalizeError,
    build_heldout_freeze_set,
    main as heldout_finalize_main,
)
from tensor64_codesign.ids import stable_id
from tensor64_codesign.scheduler import predict_plan
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"
PHYSICAL_HZ = 46_875_000


class HeldoutFinalizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        bundle = write_timeloop_bundle(pack_path=PACK, output_dir=root / "mapping")
        cls.plans = [
            build_chakra_plan(bundle, candidate["candidate_id"])
            for candidate in bundle["candidates"]
        ]
        if len(cls.plans) != 5:
            raise AssertionError("fixture expected the canonical five mapping candidates")
        for plan in cls.plans:
            plan["lineage"]["profile_binding_status"] = "runtime_captured"

        base = cls.plans[0]
        cls.fit_records = []
        event_index = 0
        for event_kind, (feature_kind, duration_semantics) in EVENT_FEATURES.items():
            node = next(
                item for item in base["nodes"] if item["event_kind"] == event_kind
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
            for feature in sorted({max(1, target // 2), target, target * 2}):
                event_index += 1
                raw = {
                    "event_kind": event_kind,
                    "feature_kind": feature_kind,
                    "duration_semantics": duration_semantics,
                    "work_boundary": attrs["tensor64.work_boundary"],
                }
                if event_kind == "RSP_GEMV_CHUNK":
                    raw["kernel_id"] = base["lineage"]["kernel_id"]
                cls.fit_records.append(
                    {
                        "schema_version": 1,
                        "record_type": "tensor64.measurement",
                        "tag": "T64BENCH/COST_PRIMITIVE",
                        "source_kind": "physical",
                        "clock_domain": "physical_console_cp0_count",
                        "ticks_per_second": PHYSICAL_HZ,
                        "run_id": stable_id(
                            "run",
                            "heldout-finalize-fixture",
                            event_kind,
                            event_index,
                        ),
                        "event_index": 0,
                        "hardware_profile_id": base["lineage"]["hardware_profile_id"],
                        "calibration_revision": base["lineage"][
                            "calibration_revision"
                        ],
                        "hardware_profile_dimensions": {
                            "profile_binding_status": "runtime_captured"
                        },
                        "capture_provenance": {"capture_state": "complete"},
                        "raw_fields": raw,
                        "measurements": {
                            "cost_feature_value": feature,
                            "cost_duration_lower_ticks": 499 + feature,
                            "cost_duration_upper_ticks": 501 + feature,
                        },
                    }
                )

        cls.calibration = build_cost_calibration(
            plan=base, records=cls.fit_records
        )
        cls.predictions = [
            predict_plan(plan, cls.calibration) for plan in cls.plans
        ]
        cls.case_set = build_heldout_case_set(cls.plans)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_complete_five_case_set_finalizes_atomically(self):
        artifact = build_heldout_freeze_set(
            case_set=self.case_set,
            plans=self.plans,
            predictions=self.predictions,
            calibration=self.calibration,
            calibration_records=self.fit_records,
        )
        self.assertEqual(
            artifact["artifact_kind"],
            "tensor64_heldout_prediction_freeze_set",
        )
        self.assertEqual(artifact["case_count"], 5)
        self.assertEqual(artifact["freeze_count"], 5)
        self.assertEqual(
            artifact["status"], "finalized_pre_observation_ready_for_u12"
        )
        self.assertEqual(
            {freeze["case_id"] for freeze in artifact["freezes"]},
            {case["case_id"] for case in self.case_set["cases"]},
        )
        self.assertEqual(
            len({freeze["freeze_id"] for freeze in artifact["freezes"]}), 5
        )
        self.assertTrue(
            artifact["finalization_contract"][
                "all_preregistered_cases_present_exactly_once"
            ]
        )
        self.assertFalse(
            artifact["finalization_contract"]["contains_heldout_observations"]
        )

    def test_input_order_does_not_change_freeze_set(self):
        forward = build_heldout_freeze_set(
            case_set=self.case_set,
            plans=self.plans,
            predictions=self.predictions,
            calibration=self.calibration,
            calibration_records=self.fit_records,
        )
        reverse = build_heldout_freeze_set(
            case_set=self.case_set,
            plans=list(reversed(self.plans)),
            predictions=list(reversed(self.predictions)),
            calibration=self.calibration,
            calibration_records=self.fit_records,
        )
        self.assertEqual(forward, reverse)

    def test_missing_case_fails_closed(self):
        with self.assertRaisesRegex(HeldoutFinalizeError, "exactly 5 final plans"):
            build_heldout_freeze_set(
                case_set=self.case_set,
                plans=self.plans[:-1],
                predictions=self.predictions,
                calibration=self.calibration,
                calibration_records=self.fit_records,
            )

    def test_duplicate_plan_fails_closed(self):
        plans = list(self.plans)
        plans[-1] = plans[0]
        with self.assertRaisesRegex(HeldoutFinalizeError, "duplicate final plan_id"):
            build_heldout_freeze_set(
                case_set=self.case_set,
                plans=plans,
                predictions=self.predictions,
                calibration=self.calibration,
                calibration_records=self.fit_records,
            )

    def test_duplicate_prediction_fails_closed(self):
        predictions = list(self.predictions)
        predictions[-1] = predictions[0]
        with self.assertRaises(HeldoutFinalizeError):
            build_heldout_freeze_set(
                case_set=self.case_set,
                plans=self.plans,
                predictions=predictions,
                calibration=self.calibration,
                calibration_records=self.fit_records,
            )

    def test_structural_plan_change_fails_closed(self):
        plans = copy.deepcopy(self.plans)
        target = next(
            node
            for node in plans[0]["nodes"]
            if "tensor64.bytes" in node.get("attributes", {})
        )
        target["attributes"]["tensor64.bytes"] += 1
        with self.assertRaises(HeldoutFinalizeError):
            build_heldout_freeze_set(
                case_set=self.case_set,
                plans=plans,
                predictions=self.predictions,
                calibration=self.calibration,
                calibration_records=self.fit_records,
            )

    def test_cli_publishes_one_complete_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case_set_path = root / "case-set.json"
            calibration_path = root / "calibration.json"
            fit_path = root / "fit.jsonl"
            output_path = root / "freeze-set.json"
            case_set_path.write_text(
                json.dumps(self.case_set), encoding="utf-8"
            )
            calibration_path.write_text(
                json.dumps(self.calibration), encoding="utf-8"
            )
            fit_path.write_text(
                "".join(json.dumps(row) + "\n" for row in self.fit_records),
                encoding="utf-8",
            )
            plan_paths = []
            prediction_paths = []
            for index, (plan, prediction) in enumerate(
                zip(self.plans, self.predictions, strict=True)
            ):
                plan_path = root / f"plan-{index}.json"
                prediction_path = root / f"prediction-{index}.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                prediction_path.write_text(
                    json.dumps(prediction), encoding="utf-8"
                )
                plan_paths.append(plan_path)
                prediction_paths.append(prediction_path)

            argv = ["--case-set", str(case_set_path)]
            for path in plan_paths:
                argv.extend(["--plan", str(path)])
            for path in prediction_paths:
                argv.extend(["--prediction", str(path)])
            argv.extend(
                [
                    "--calibration",
                    str(calibration_path),
                    "--fit-records",
                    str(fit_path),
                    "--output",
                    str(output_path),
                ]
            )
            with redirect_stdout(io.StringIO()):
                result = heldout_finalize_main(argv)
            artifact = json.loads(output_path.read_text(encoding="utf-8"))
            temporary_files = list(root.glob(".freeze-set.json.*.tmp"))

        self.assertEqual(result, 0)
        self.assertEqual(artifact["freeze_count"], 5)
        self.assertEqual(temporary_files, [])


if __name__ == "__main__":
    unittest.main()
