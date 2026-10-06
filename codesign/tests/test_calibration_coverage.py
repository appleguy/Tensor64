from __future__ import annotations

import unittest
from unittest.mock import patch

from tensor64_codesign.calibration import (
    CalibrationError,
    _fit_affine_model,
    observation_from_measurement,
)
from tensor64_codesign.calibration_coverage import calibration_coverage
from tensor64_codesign.ids import stable_id


class CalibrationCoverageTests(unittest.TestCase):
    def plan(self):
        profile = "t64:hardware_profile:v1:" + "1" * 24
        revision = "t64:calibration_revision:v1:" + "2" * 24
        def node(index, kind, attrs):
            return {
                "plan_node_id": f"t64:plan_node:v1:{index:024x}",
                "event_kind": kind,
                "attributes": attrs,
            }
        return {
            "plan_id": "t64:plan:v1:" + "3" * 24,
            "lineage": {
                "hardware_profile_id": profile,
                "calibration_revision": revision,
            },
            "nodes": [
                node(1, "PI_SLAB_FETCH", {"tensor64.bytes": 221184}),
                node(2, "SP_DMA_WEIGHT_TO_DMEM", {"tensor64.bytes": 1024}),
                node(3, "RSP_GEMV_CHUNK", {"tensor64.mac_count": 2048}),
                node(4, "CPU_AFFINE_EPILOGUE", {
                    "tensor64.bytes_read": 50000,
                    "tensor64.bytes_written": 2256,
                }),
            ],
        }

    def models(self):
        return {
            "PI_SLAB_FETCH": {
                "feature_kind": "bytes",
                "validated_feature_range": {"minimum": 1024, "maximum": 2048},
            },
            "SP_DMA_WEIGHT_TO_DMEM": {
                "feature_kind": "bytes",
                "validated_feature_range": {"minimum": 256, "maximum": 512},
            },
            "RSP_GEMV_CHUNK": {
                "feature_kind": "macs",
                "validated_feature_range": {"minimum": 2048, "maximum": 4096},
            },
            "CPU_AFFINE_EPILOGUE": {
                "feature_kind": "bytes_rw",
                "validated_feature_range": {"minimum": 392, "maximum": 776},
            },
        }

    def calibration(self):
        return {
            "hardware_profile_id": "t64:hardware_profile:v1:" + "1" * 24,
            "calibration_revision": "t64:calibration_revision:v1:" + "2" * 24,
            "status": "calibrated",
        }

    def test_reports_every_out_of_range_node_and_event_extent(self):
        with patch(
            "tensor64_codesign.calibration_coverage.validate_cost_calibration",
            return_value=self.models(),
        ):
            report = calibration_coverage(self.plan(), self.calibration())
        self.assertEqual(report["summary"]["plan_node_count"], 4)
        self.assertEqual(report["summary"]["in_range_node_count"], 1)
        self.assertEqual(report["summary"]["out_of_range_node_count"], 3)
        self.assertFalse(report["summary"]["fully_covered"])
        pi = report["event_coverage"]["PI_SLAB_FETCH"]
        self.assertEqual(pi["required_feature_range"], {"minimum": 221184, "maximum": 221184})
        self.assertEqual(pi["additional_upper_coverage_needed"], 219136)
        weight = report["event_coverage"]["SP_DMA_WEIGHT_TO_DMEM"]
        self.assertEqual(weight["additional_upper_coverage_needed"], 512)
        affine = report["event_coverage"]["CPU_AFFINE_EPILOGUE"]
        self.assertEqual(affine["required_feature_range"]["maximum"], 52256)

    def test_fully_covered_when_ranges_contain_plan_features(self):
        models = self.models()
        models["PI_SLAB_FETCH"]["validated_feature_range"]["maximum"] = 262144
        models["SP_DMA_WEIGHT_TO_DMEM"]["validated_feature_range"]["maximum"] = 1024
        models["CPU_AFFINE_EPILOGUE"]["validated_feature_range"]["maximum"] = 60000
        with patch(
            "tensor64_codesign.calibration_coverage.validate_cost_calibration",
            return_value=models,
        ):
            report = calibration_coverage(self.plan(), self.calibration())
        self.assertTrue(report["summary"]["fully_covered"])
        self.assertEqual(report["summary"]["out_of_range_node_count"], 0)


class CalibrationSemanticsTests(unittest.TestCase):
    def test_physical_chunk_sequence_observation_keeps_its_semantics(self):
        record = {
            "tag": "T64BENCH/COST_PRIMITIVE",
            "source_kind": "physical",
            "clock_domain": "physical_console_cp0_count",
            "run_id": stable_id("run", "chunked-pi"),
            "event_index": 0,
            "hardware_profile_id": stable_id("hardware_profile", "chunked-pi"),
            "calibration_revision": stable_id("calibration_revision", "chunked-pi"),
            "hardware_profile_dimensions": {
                "profile_binding_status": "runtime_captured"
            },
            "capture_provenance": {"capture_state": "complete"},
            "raw_fields": {
                "event_kind": "PI_SLAB_FETCH",
                "feature_kind": "bytes",
                "duration_semantics": (
                    "pi_chunk_sequence_issue_to_observed_completion"
                ),
            },
            "measurements": {
                "cost_feature_value": 221184,
                "cost_duration_lower_ticks": 1000,
                "cost_duration_upper_ticks": 1004,
            },
        }
        observation = observation_from_measurement(record)
        self.assertEqual(
            observation["duration_semantics"],
            "pi_chunk_sequence_issue_to_observed_completion",
        )

    def observations(self, semantics):
        observations = []
        for index, (feature, ticks) in enumerate(
            ((1024, 110), (2048, 120), (16384, 260))
        ):
            item = {
                "sample_id": f"sample-{index}",
                "feature_value": feature,
                "duration_lower_ticks": ticks,
                "duration_upper_ticks": ticks,
            }
            if semantics is not None:
                item["duration_semantics"] = semantics
            observations.append(item)
        return observations

    def test_chunked_pi_fit_carries_its_duration_semantics(self):
        model = _fit_affine_model(
            "PI_SLAB_FETCH",
            self.observations(
                "pi_chunk_sequence_issue_to_observed_completion"
            ),
        )
        self.assertEqual(
            model["duration_semantics"],
            "pi_chunk_sequence_issue_to_observed_completion",
        )

    def test_pi_fit_rejects_mixed_single_and_chunk_sequence_samples(self):
        observations = self.observations(None)
        observations.extend(self.observations(
            "pi_chunk_sequence_issue_to_observed_completion"
        ))
        with self.assertRaisesRegex(CalibrationError, "incompatible duration semantics"):
            _fit_affine_model("PI_SLAB_FETCH", observations)


if __name__ == "__main__":
    unittest.main()
