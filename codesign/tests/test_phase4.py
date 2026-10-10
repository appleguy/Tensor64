from __future__ import annotations

import copy
from fractions import Fraction
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tensor64_codesign.calibration import (
    CalibrationError,
    EVENT_FEATURES,
    build_cost_calibration,
    _fit_affine_model,
    _fit_transfer_surface,
    main as calibration_main,
    summarize_contention_evidence,
    observation_from_measurement,
    validate_cost_calibration,
)
from tensor64_codesign.chakra_plan import build_chakra_plan
from tensor64_codesign.ids import stable_id
from tensor64_codesign.scheduler import (
    SchedulerError,
    _contention_calibration_status,
    _event_duration_bounds,
    _schedule_once,
    _schedule_with_contention_slowdown,
    compare_predictions,
    predict_plan,
)
from tensor64_codesign.timeloop_adapter import write_timeloop_bundle


ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "data/falcon-h1-tiny-90m-g64.t64f"


def _node(node_id, order, event, resource, duration_ignored, *, deps=(), group=None):
    attributes = {}
    if group:
        attributes["tensor64.contention_group"] = group
    return {
        "plan_node_id": node_id,
        "chakra_node_id": order,
        "event_kind": event,
        "resource_id": resource,
        "data_deps": list(deps),
        "ctrl_deps": [],
        "attributes": attributes,
    }


class CalibrationFitPolicyTests(unittest.TestCase):
    @staticmethod
    def _observation(event_kind, feature, ticks, index):
        feature_kind, _ = EVENT_FEATURES[event_kind]
        return {
            "sample_id": stable_id("run", "fit-policy", event_kind, index),
            "event_kind": event_kind,
            "feature_kind": feature_kind,
            "feature_value": feature,
            "duration_lower_ticks": ticks,
            "duration_upper_ticks": ticks,
        }

    def test_negative_zero_feature_intercept_is_allowed_inside_positive_measured_domain(self):
        rows = []
        for index, (feature, ticks) in enumerate((
            (392, 625), (392, 782), (392, 767),
            (776, 1421), (776, 1383), (776, 1374),
            (52256, 205122), (52256, 202475), (52256, 202699),
        )):
            rows.append(self._observation("CPU_AFFINE_EPILOGUE", feature, ticks, index))
        model = _fit_affine_model("CPU_AFFINE_EPILOGUE", rows)
        self.assertEqual(
            model["fit_method"],
            "nonnegative_least_squares_affine_with_max_interval_residual",
        )
        intercept = Fraction(
            model["intercept_ticks"]["numerator"],
            model["intercept_ticks"]["denominator"],
        )
        slope = Fraction(
            model["slope_ticks_per_unit"]["numerator"],
            model["slope_ticks_per_unit"]["denominator"],
        )
        self.assertLess(intercept, 0)
        self.assertGreater(intercept + slope * 392, 0)
        self.assertEqual(model["validated_feature_range"], {"minimum": 392, "maximum": 52256})

    def test_negative_size_slope_projects_to_constant_setup_dominated_model(self):
        rows = []
        for index, (feature, ticks) in enumerate((
            (128, 608), (128, 895), (128, 857),
            (512, 751), (512, 791), (512, 799),
        )):
            rows.append(self._observation("SP_DMA_GROUP_DOT_TO_RDRAM", feature, ticks, index))
        model = _fit_affine_model("SP_DMA_GROUP_DOT_TO_RDRAM", rows)
        self.assertEqual(
            model["fit_method"],
            "nonnegative_least_squares_constant_with_max_interval_residual",
        )
        self.assertEqual(model["slope_ticks_per_unit"], {"numerator": 0, "denominator": 1})
        self.assertGreater(model["intercept_ticks"]["numerator"], 0)
        self.assertGreaterEqual(model["uncertainty_ticks"], 1)

    def test_transfer_surface_projects_noisy_dma_points_to_monotone_cost(self):
        rows = []
        for index, (feature, ticks) in enumerate((
            (128, 890), (128, 900), (128, 920),
            (512, 810), (512, 820), (512, 840),
        )):
            rows.append(
                self._observation("SP_DMA_GROUP_DOT_TO_RDRAM", feature, ticks, index)
            )
        model = _fit_transfer_surface("SP_DMA_GROUP_DOT_TO_RDRAM", rows)
        self.assertEqual(model["model_kind"], "piecewise_monotone_transfer_surface_v1")
        first, second = model["points"]
        self.assertEqual(first["feature_value"], 128)
        self.assertEqual(second["feature_value"], 512)
        self.assertEqual(
            second["raw_estimate_ticks"], {"numerator": 820, "denominator": 1}
        )
        self.assertEqual(
            second["estimate_ticks"], {"numerator": 900, "denominator": 1}
        )
        self.assertGreaterEqual(second["lower_ticks"], first["lower_ticks"])
        self.assertGreaterEqual(second["upper_ticks"], first["upper_ticks"])

    def test_transfer_surface_interpolates_inside_support_and_refuses_extrapolation(self):
        rows = []
        for index, (feature, ticks) in enumerate((
            (100, 100), (100, 100),
            (300, 300), (300, 300),
        )):
            rows.append(self._observation("PI_SLAB_FETCH", feature, ticks, index))
        model = _fit_transfer_surface("PI_SLAB_FETCH", rows)
        node = {
            "event_kind": "PI_SLAB_FETCH",
            "plan_node_id": "pi",
            "attributes": {"tensor64.bytes": 200},
        }
        self.assertEqual(_event_duration_bounds(node, model), (200, 200, 200))
        node["attributes"]["tensor64.bytes"] = 50
        with self.assertRaisesRegex(SchedulerError, "outside the physical calibration range"):
            _event_duration_bounds(node, model)

    def test_dimensioned_pi_transfer_surface_selects_exact_destination_alignment(self):
        rows = []
        index = 0
        for alignment, base in ((0, 100), (8, 160)):
            for feature, delta in ((128, 0), (512, 100)):
                for sample in range(3):
                    row = self._observation(
                        "PI_SLAB_FETCH", feature, base + delta + sample, index
                    )
                    row["transfer_dimensions"] = {"rdram_mod_16": alignment}
                    rows.append(row)
                    index += 1
        model = _fit_transfer_surface("PI_SLAB_FETCH", rows)
        self.assertEqual(model["dimension_keys"], ["rdram_mod_16"])
        self.assertEqual(len(model["surfaces"]), 2)
        node = {
            "event_kind": "PI_SLAB_FETCH",
            "plan_node_id": "pi",
            "attributes": {
                "tensor64.bytes": 128,
                "tensor64.rdram_mod_16": 0,
            },
        }
        zero_bounds = _event_duration_bounds(node, model)
        node["attributes"]["tensor64.rdram_mod_16"] = 8
        eight_bounds = _event_duration_bounds(node, model)
        self.assertLess(zero_bounds[1], eight_bounds[1])
        del node["attributes"]["tensor64.rdram_mod_16"]
        with self.assertRaisesRegex(SchedulerError, "lacks calibrated transfer dimension"):
            _event_duration_bounds(node, model)

    def test_dimensioned_sp_transfer_surface_selects_exact_alignment_class(self):
        rows = []
        index = 0
        for alignment, base in ((0, 100), (8, 180)):
            for feature, delta in ((128, 0), (512, 100)):
                for sample in range(3):
                    row = self._observation(
                        "SP_DMA_WEIGHT_TO_DMEM", feature, base + delta + sample, index
                    )
                    row["transfer_dimensions"] = {
                        "rdram_mod_16": alignment,
                        "rsp_dmem_mod_16": 0,
                    }
                    rows.append(row)
                    index += 1
        model = _fit_transfer_surface("SP_DMA_WEIGHT_TO_DMEM", rows)
        self.assertEqual(
            model["dimension_keys"], ["rdram_mod_16", "rsp_dmem_mod_16"]
        )
        self.assertEqual(len(model["surfaces"]), 2)
        node = {
            "event_kind": "SP_DMA_WEIGHT_TO_DMEM",
            "plan_node_id": "sp",
            "attributes": {
                "tensor64.bytes": 128,
                "tensor64.rdram_mod_16": 0,
                "tensor64.rsp_dmem_mod_16": 0,
            },
        }
        zero_bounds = _event_duration_bounds(node, model)
        node["attributes"]["tensor64.rdram_mod_16"] = 8
        eight_bounds = _event_duration_bounds(node, model)
        self.assertLess(zero_bounds[1], eight_bounds[1])
        del node["attributes"]["tensor64.rdram_mod_16"]
        with self.assertRaisesRegex(SchedulerError, "lacks calibrated transfer dimension"):
            _event_duration_bounds(node, model)

    def test_transfer_surface_rejects_mixed_dimensioned_evidence(self):
        rows = [
            self._observation("SP_DMA_WEIGHT_TO_DMEM", 128, 100, 0),
            self._observation("SP_DMA_WEIGHT_TO_DMEM", 128, 101, 1),
            self._observation("SP_DMA_WEIGHT_TO_DMEM", 512, 200, 2),
        ]
        rows[0]["transfer_dimensions"] = {
            "rdram_mod_16": 0, "rsp_dmem_mod_16": 0
        }
        with self.assertRaisesRegex(
            CalibrationError, "mixes dimensioned and dimensionless"
        ):
            _fit_transfer_surface("SP_DMA_WEIGHT_TO_DMEM", rows)

    def test_mixed_work_boundaries_cannot_be_fit_as_one_primitive(self):
        rows = []
        for index, (feature, ticks, boundary) in enumerate((
            (64, 1500, "pending_rsp_wait_plus_invalidate"),
            (64, 1510, "pending_rsp_wait_plus_invalidate"),
            (128, 2200, "pending_rsp_wait_plus_invalidate"),
            (24576, 6600, "drained_rsp_wait_plus_invalidate"),
        )):
            row = self._observation(
                "CPU_RSP_WAIT_AND_INVALIDATE", feature, ticks, index
            )
            row["work_boundary"] = boundary
            rows.append(row)
        with self.assertRaisesRegex(CalibrationError, "incompatible work boundaries"):
            _fit_affine_model("CPU_RSP_WAIT_AND_INVALIDATE", rows)


class SchedulerTests(unittest.TestCase):
    def test_scheduler_overlaps_weight_prefetch_with_rsp_and_honors_buffer_edges(self):
        nodes = [
            _node("weight0", 1, "SP_DMA_WEIGHT_TO_DMEM", "sp_dma", 2, group="shared_rdram"),
            _node("weight1", 2, "SP_DMA_WEIGHT_TO_DMEM", "sp_dma", 3, deps=("weight0",), group="shared_rdram"),
            _node("compute0", 3, "RSP_GEMV_CHUNK", "rsp", 10, deps=("weight0",)),
            _node("output0", 4, "SP_DMA_GROUP_DOT_TO_RDRAM", "sp_dma", 1, deps=("weight1", "compute0"), group="shared_rdram"),
        ]
        plan = {"nodes": nodes, "terminal_node_id": "output0"}
        schedule = _schedule_once(plan, {
            "weight0": 2,
            "weight1": 3,
            "compute0": 10,
            "output0": 1,
        })
        times = schedule["nodes"]
        self.assertEqual(times["weight1"]["start_ticks"], 2)
        self.assertEqual(times["compute0"]["start_ticks"], 2)
        self.assertEqual(times["weight1"]["end_ticks"], 5)
        self.assertEqual(times["compute0"]["end_ticks"], 12)
        self.assertEqual(times["output0"]["start_ticks"], 12)
        self.assertEqual(schedule["makespan_ticks"], 13)
        self.assertEqual(schedule["critical_path"], ["weight0", "compute0", "output0"])

    def test_shared_rdram_is_a_resource_constraint_not_an_additive_penalty(self):
        nodes = [
            _node("pi", 1, "PI_SLAB_FETCH", "pi_dma", 7, group="shared_rdram"),
            _node("cpu", 2, "CPU_ACTIVATION_QUANTIZATION", "cpu", 5, group="shared_rdram"),
            _node("rsp", 3, "RSP_GEMV_CHUNK", "rsp", 8),
        ]
        schedule = _schedule_once({"nodes": nodes}, {"pi": 7, "cpu": 5, "rsp": 8})
        times = schedule["nodes"]
        self.assertEqual(times["pi"]["start_ticks"], 0)
        self.assertEqual(times["cpu"]["start_ticks"], 7)
        self.assertEqual(times["rsp"]["start_ticks"], 0)
        self.assertEqual(schedule["makespan_ticks"], 12)
        self.assertEqual(schedule["contention_busy_ticks"]["shared_rdram"], 12)

    def test_pairwise_contention_allows_only_physically_supported_overlap(self):
        nodes = [
            _node("pi", 1, "PI_SLAB_FETCH", "pi_dma", 10, group="shared_rdram"),
            _node("sp", 2, "SP_DMA_WEIGHT_TO_DMEM", "sp_dma", 8, group="shared_rdram"),
            _node("cpu", 3, "CPU_ACTIVATION_QUANTIZATION", "cpu", 5, group="shared_rdram"),
        ]
        pairs = {
            "cpu|pi_dma": {
                "resources": ["cpu", "pi_dma"],
                "policy": "conservative_serialize_unmeasured",
            },
            "cpu|sp_dma": {
                "resources": ["cpu", "sp_dma"],
                "policy": "physical_serialize",
            },
            "pi_dma|sp_dma": {
                "resources": ["pi_dma", "sp_dma"],
                "policy": "physical_concurrent_slowdown",
            },
        }
        schedule = _schedule_once(
            {"nodes": nodes},
            {"pi": 10, "sp": 8, "cpu": 5},
            contention_pairs=pairs,
        )
        times = schedule["nodes"]
        self.assertEqual(times["pi"]["start_ticks"], 0)
        self.assertEqual(times["sp"]["start_ticks"], 0)
        self.assertEqual(times["cpu"]["start_ticks"], 10)
        self.assertEqual(schedule["makespan_ticks"], 15)
        self.assertEqual(schedule["contention_busy_ticks"]["shared_rdram"], 15)
        self.assertEqual(times["cpu"]["start_causes"], ["pi"])

    def test_contention_validation_status_is_derived_from_pairs(self):
        complete = {
            "cpu|pi_dma": {
                "evidence_status": "physical_measured",
                "policy": "physical_serialize",
            },
            "cpu|sp_dma": {
                "evidence_status": "physical_measured",
                "policy": "physical_serialize",
            },
            "pi_dma|sp_dma": {
                "evidence_status": "physical_measured",
                "policy": "physical_concurrent_slowdown",
            },
        }
        self.assertEqual(_contention_calibration_status(complete), "physical_validated")
        partial = copy.deepcopy(complete)
        partial["cpu|pi_dma"] = {
            "evidence_status": "unmeasured",
            "policy": "conservative_serialize_unmeasured",
        }
        self.assertEqual(
            _contention_calibration_status(partial), "partial_physical_pairwise"
        )
        unmeasured = copy.deepcopy(partial)
        unmeasured["cpu|sp_dma"] = copy.deepcopy(partial["cpu|pi_dma"])
        unmeasured["pi_dma|sp_dma"] = copy.deepcopy(partial["cpu|pi_dma"])
        self.assertEqual(
            _contention_calibration_status(unmeasured),
            "no_physical_pairwise_evidence",
        )

    def test_contention_slowdown_applies_only_to_actual_overlap_participants(self):
        pairs = {
            "pi_dma|sp_dma": {
                "resources": ["pi_dma", "sp_dma"],
                "policy": "physical_concurrent_slowdown",
                "duration_multiplier_estimate": {
                    "pi_dma": {"numerator": 101, "denominator": 100},
                    "sp_dma": {"numerator": 102, "denominator": 100},
                },
                "duration_multiplier_upper": {
                    "pi_dma": {"numerator": 103, "denominator": 100},
                    "sp_dma": {"numerator": 104, "denominator": 100},
                },
            }
        }
        overlapping = {
            "nodes": [
                _node("pi", 1, "PI_SLAB_FETCH", "pi_dma", 110, group="shared_rdram"),
                _node("sp", 2, "SP_DMA_WEIGHT_TO_DMEM", "sp_dma", 100, group="shared_rdram"),
            ]
        }
        schedule = _schedule_with_contention_slowdown(
            overlapping, {"pi": 110, "sp": 100}, pairs,
            multiplier_field="duration_multiplier_estimate",
        )
        self.assertEqual(schedule["nodes"]["pi"]["duration_ticks"], 112)
        self.assertEqual(schedule["nodes"]["sp"]["duration_ticks"], 102)
        self.assertEqual(
            schedule["contention_slowdown_plan_node_ids"], ["pi", "sp"]
        )

        serialized = {
            "nodes": [
                _node("pi", 1, "PI_SLAB_FETCH", "pi_dma", 110, group="shared_rdram"),
                _node(
                    "sp", 2, "SP_DMA_WEIGHT_TO_DMEM", "sp_dma", 100,
                    deps=("pi",), group="shared_rdram"
                ),
            ]
        }
        schedule = _schedule_with_contention_slowdown(
            serialized, {"pi": 110, "sp": 100}, pairs,
            multiplier_field="duration_multiplier_estimate",
        )
        self.assertEqual(schedule["nodes"]["pi"]["duration_ticks"], 110)
        self.assertEqual(schedule["nodes"]["sp"]["duration_ticks"], 100)
        self.assertEqual(schedule["contention_slowdown_plan_node_ids"], [])

    def test_only_complete_profile_bound_physical_direct_primitives_are_fit_inputs(self):
        record = {
            "tag": "T64BENCH/COST_PRIMITIVE",
            "source_kind": "physical",
            "clock_domain": "physical_console_cp0_count",
            "run_id": stable_id("run", "fit-test"),
            "event_index": 0,
            "hardware_profile_id": stable_id("hardware_profile", "physical-test"),
            "calibration_revision": stable_id("calibration_revision", "physical-test"),
            "hardware_profile_dimensions": {"profile_binding_status": "runtime_captured"},
            "capture_provenance": {"capture_state": "complete"},
            "raw_fields": {
                "event_kind": "RSP_GEMV_CHUNK",
                "feature_kind": "macs",
                "duration_semantics": "rsp_submit_to_observed_drain",
                "work_boundary": "gemv_command_including_internal_sp_dma",
                "kernel_id": stable_id("kernel", "rsp_i4_test"),
            },
            "measurements": {
                "cost_feature_value": 2048,
                "cost_duration_lower_ticks": 1000,
                "cost_duration_upper_ticks": 1002,
            },
            "model_revision_id": stable_id("model_revision", "fit-test"),
            "layout_id": stable_id("layout", "fit-test"),
            "candidate_id": stable_id("candidate", "fit-test"),
            "mapping_id": stable_id("mapping", "fit-test"),
            "plan_node_id": stable_id("plan_node", "fit-test"),
        }
        observation = observation_from_measurement(record)
        self.assertEqual(observation["event_kind"], "RSP_GEMV_CHUNK")
        self.assertEqual(observation["kernel_id"], record["raw_fields"]["kernel_id"])
        self.assertEqual(
            observation["work_boundary"],
            "gemv_command_including_internal_sp_dma",
        )

        pi_record = copy.deepcopy(record)
        pi_record["raw_fields"] = {
            "event_kind": "PI_SLAB_FETCH",
            "feature_kind": "bytes",
            "duration_semantics": "pi_chunk_sequence_issue_to_observed_completion",
            "work_boundary": "pi_dma_to_rdram",
            "rdram_mod_16": "8",
            "source_mod_8": "6",
            "source_mod_64k": "65504",
        }
        pi_observation = observation_from_measurement(pi_record)
        self.assertEqual(
            pi_observation["transfer_dimensions"], {"rdram_mod_16": 8}
        )
        for field in (
            "model_revision_id", "layout_id", "candidate_id", "mapping_id", "plan_node_id"
        ):
            self.assertEqual(observation[field], record[field])

        for field, value, reason in (
            ("source_kind", "ares", "Ares"),
            ("capture_provenance", {"capture_state": "partial"}, "partial"),
            ("hardware_profile_dimensions", {"profile_binding_status": "template_requires_runtime_capture"}, "runtime capture"),
        ):
            invalid = copy.deepcopy(record)
            invalid[field] = value
            with self.subTest(reason=reason), self.assertRaisesRegex(CalibrationError, reason):
                observation_from_measurement(invalid)

        aggregate = copy.deepcopy(record)
        aggregate["tag"] = "LAYER_ARCHETYPE"
        with self.assertRaisesRegex(CalibrationError, "direct COST_PRIMITIVE"):
            observation_from_measurement(aggregate)

        other_kernel = copy.deepcopy(record)
        other_kernel["raw_fields"]["kernel_id"] = stable_id("kernel", "q16_matvec")
        self.assertNotEqual(
            observation_from_measurement(other_kernel)["kernel_id"],
            observation["kernel_id"],
            "a different RSP kernel must remain distinguishable for later plan binding",
        )

    def test_physical_prediction_round_trip_keeps_plan_timing_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = write_timeloop_bundle(pack_path=PACK, output_dir=Path(temporary) / "mapping")
            candidate = next(item for item in bundle["candidates"] if item["mapping"]["command_rows"] == 768)
            plan = build_chakra_plan(bundle, candidate["candidate_id"])
        self.assertEqual(
            plan["lineage"]["profile_binding_status"],
            bundle["hardware"]["profile_status"],
        )
        group_ids = {
            group["id"]: set(group["resources"])
            for group in plan["resources"]["contention_groups"]
        }
        self.assertEqual(
            bundle["hardware"]["rdram_contention_group_id"],
            "rdram_service",
        )
        for node in plan["nodes"]:
            group_id = node["attributes"].get("tensor64.contention_group")
            if group_id is not None:
                self.assertIn(group_id, group_ids)
                self.assertIn(node["resource_id"], group_ids[group_id])
            if node["resource_id"] == "pi_dma":
                self.assertEqual(node["attributes"]["tensor64.rdram_mod_16"], 0)
            if node["resource_id"] == "sp_dma":
                self.assertEqual(node["attributes"]["tensor64.rdram_mod_16"], 0)
                self.assertEqual(node["attributes"]["tensor64.rsp_dmem_mod_16"], 0)
        # This unit fixture models a separately captured physical profile;
        # checked-in templates intentionally remain unbound.
        plan["lineage"]["profile_binding_status"] = "runtime_captured"

        records = []
        index = 0
        for event_kind, (feature_kind, duration_semantics) in EVENT_FEATURES.items():
            nodes = [node for node in plan["nodes"] if node["event_kind"] == event_kind]
            node = nodes[0]
            attrs = node["attributes"]
            if feature_kind == "bytes":
                target = attrs["tensor64.bytes"]
            elif feature_kind == "bytes_rw":
                target = attrs.get("tensor64.bytes_read", 0) + attrs.get("tensor64.bytes_written", 0)
            else:
                target = attrs["tensor64.mac_count"]
            for feature in (target // 2, target, target * 2):
                index += 1
                duration = 200 + feature // 16
                run_id = stable_id("run", "scheduler-test", event_kind, index)
                raw = {
                    "event_kind": event_kind,
                    "feature_kind": feature_kind,
                    "duration_semantics": duration_semantics,
                    "work_boundary": attrs["tensor64.work_boundary"],
                }
                if event_kind == "RSP_GEMV_CHUNK":
                    raw["kernel_id"] = plan["lineage"]["kernel_id"]
                records.append({
                    "tag": "T64BENCH/COST_PRIMITIVE",
                    "source_kind": "physical",
                    "clock_domain": "physical_console_cp0_count",
                    "ticks_per_second": 46_875_000,
                    "run_id": run_id,
                    "event_index": 0,
                    "hardware_profile_id": plan["lineage"]["hardware_profile_id"],
                    "calibration_revision": plan["lineage"]["calibration_revision"],
                    "hardware_profile_dimensions": {"profile_binding_status": "runtime_captured"},
                    "capture_provenance": {"capture_state": "complete"},
                    "raw_fields": raw,
                    "measurements": {
                        "cost_feature_value": feature,
                        "cost_duration_lower_ticks": duration - 2,
                        "cost_duration_upper_ticks": duration + 2,
                    },
                })

        unbound_plan = copy.deepcopy(plan)
        unbound_plan["lineage"]["profile_binding_status"] = "template_requires_runtime_capture"
        with self.assertRaisesRegex(CalibrationError, "not bound to a runtime capture"):
            build_cost_calibration(plan=unbound_plan, records=records[:1])

        missing_boundary_plan = copy.deepcopy(plan)
        rsp_node = next(
            node for node in missing_boundary_plan["nodes"]
            if node["event_kind"] == "RSP_GEMV_CHUNK"
        )
        del rsp_node["attributes"]["tensor64.work_boundary"]
        with self.assertRaisesRegex(CalibrationError, "missing an explicit work boundary"):
            build_cost_calibration(plan=missing_boundary_plan, records=records)

        composite_rsp_records = copy.deepcopy(records)
        composite_count = 0
        for record in composite_rsp_records:
            if record["raw_fields"]["event_kind"] == "RSP_GEMV_CHUNK":
                record["raw_fields"]["work_boundary"] = (
                    "gemv_command_including_internal_sp_dma"
                )
                composite_count += 1
        composite_calibration = build_cost_calibration(
            plan=plan, records=composite_rsp_records
        )
        self.assertEqual(composite_calibration["status"], "incomplete")
        self.assertIn("RSP_GEMV_CHUNK", composite_calibration["missing_models"])
        self.assertEqual(
            composite_calibration["excluded_evidence"][
                "incompatible_work_boundary_counts"
            ]["RSP_GEMV_CHUNK"],
            composite_count,
        )

        calibration = build_cost_calibration(plan=plan, records=records)
        self.assertEqual(calibration["status"], "calibrated")
        validate_cost_calibration(calibration, plan=plan)

        boundary_mismatch = copy.deepcopy(calibration)
        rsp_observations = [
            item for item in boundary_mismatch["observations"]
            if item["event_kind"] == "RSP_GEMV_CHUNK"
        ]
        for item in rsp_observations:
            item["work_boundary"] = "gemv_command_including_internal_sp_dma"
        boundary_mismatch["models"]["RSP_GEMV_CHUNK"] = _fit_affine_model(
            "RSP_GEMV_CHUNK", rsp_observations
        )
        with self.assertRaisesRegex(CalibrationError, "work boundary does not match"):
            validate_cost_calibration(boundary_mismatch, plan=plan)

        prediction = predict_plan(plan, calibration)
        self.assertEqual(prediction["prediction_status"], "provisional_physical_cost_prediction")
        self.assertEqual(prediction["source_kind"], "physical_calibration")
        self.assertEqual(
            prediction["schedule_model"]["contention_calibration_status"],
            "no_physical_pairwise_evidence",
        )
        self.assertNotIn("duration_micros", plan["nodes"][0])
        self.assertEqual(len(prediction["nodes"]), len(plan["nodes"]))
        self.assertLess(prediction["wall_time_ticks"]["lower"], prediction["wall_time_ticks"]["upper"])

        tampered = copy.deepcopy(calibration)
        tampered["observations"][0]["run_id"] = stable_id("run", "different-run")
        with self.assertRaisesRegex(CalibrationError, "sample ID does not match"):
            validate_cost_calibration(tampered, plan=plan)

        close = copy.deepcopy(prediction)
        comparison = compare_predictions(prediction, close)
        self.assertEqual(
            comparison["status"], "unresolved_contention_model_not_calibrated"
        )

        physically_validated = copy.deepcopy(prediction)
        physically_validated["schedule_model"]["contention_calibration_status"] = "physical_validated"
        comparison = compare_predictions(physically_validated, physically_validated)
        self.assertEqual(comparison["status"], "unresolved_intervals_overlap")

    def test_validation_requires_exact_accounting_for_excluded_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = write_timeloop_bundle(pack_path=PACK, output_dir=Path(temporary) / "mapping")
            candidate = next(
                item for item in bundle["candidates"]
                if item["mapping"]["command_rows"] == 768
            )
            plan = build_chakra_plan(bundle, candidate["candidate_id"])
        plan["lineage"]["profile_binding_status"] = "runtime_captured"

        records = []
        index = 0
        for event_kind, (feature_kind, duration_semantics) in EVENT_FEATURES.items():
            node = next(
                node for node in plan["nodes"] if node["event_kind"] == event_kind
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
            for feature in (target // 2, target, target * 2):
                index += 1
                duration = 200 + feature // 16
                run_id = stable_id("run", "exclusion-test", event_kind, index)
                raw = {
                    "event_kind": event_kind,
                    "feature_kind": feature_kind,
                    "duration_semantics": duration_semantics,
                    "work_boundary": attrs["tensor64.work_boundary"],
                }
                if event_kind == "RSP_GEMV_CHUNK":
                    raw["kernel_id"] = plan["lineage"]["kernel_id"]
                records.append({
                    "tag": "T64BENCH/COST_PRIMITIVE",
                    "source_kind": "physical",
                    "clock_domain": "physical_console_cp0_count",
                    "ticks_per_second": 46_875_000,
                    "run_id": run_id,
                    "event_index": 0,
                    "hardware_profile_id": plan["lineage"]["hardware_profile_id"],
                    "calibration_revision": plan["lineage"]["calibration_revision"],
                    "hardware_profile_dimensions": {"profile_binding_status": "runtime_captured"},
                    "capture_provenance": {"capture_state": "complete"},
                    "raw_fields": raw,
                    "measurements": {
                        "cost_feature_value": feature,
                        "cost_duration_lower_ticks": duration - 2,
                        "cost_duration_upper_ticks": duration + 2,
                    },
                })

        excluded_record = copy.deepcopy(
            next(
                record for record in records
                if record["raw_fields"]["event_kind"] == "RSP_GEMV_CHUNK"
            )
        )
        excluded_record["run_id"] = stable_id("run", "exclusion-test", "excluded", 0)
        excluded_record["raw_fields"]["work_boundary"] = (
            "gemv_command_including_internal_sp_dma"
        )
        records.append(excluded_record)

        calibration = build_cost_calibration(plan=plan, records=records)
        self.assertEqual(calibration["status"], "calibrated")
        self.assertEqual(
            calibration["excluded_evidence"]["incompatible_work_boundary_counts"],
            {"RSP_GEMV_CHUNK": 1},
        )
        validated = validate_cost_calibration(calibration, plan=plan)
        self.assertEqual(set(validated), set(EVENT_FEATURES))
        prediction = predict_plan(plan, calibration)
        self.assertEqual(
            prediction["prediction_status"], "provisional_physical_cost_prediction"
        )

        tampered = copy.deepcopy(calibration)
        tampered["excluded_evidence"]["incompatible_work_boundary_counts"][
            "RSP_GEMV_CHUNK"
        ] = 42
        tampered["excluded_evidence"]["record_count"] = 42
        with self.assertRaisesRegex(
            CalibrationError, "excluded observation accounting mismatch"
        ):
            validate_cost_calibration(tampered, plan=plan)

        wrong_total = copy.deepcopy(calibration)
        wrong_total["excluded_evidence"]["record_count"] += 1
        with self.assertRaisesRegex(
            CalibrationError, "excluded_evidence record_count"
        ):
            validate_cost_calibration(wrong_total, plan=plan)

        malformed_count = copy.deepcopy(calibration)
        malformed_count["excluded_evidence"]["incompatible_work_boundary_counts"][
            "RSP_GEMV_CHUNK"
        ] = True
        with self.assertRaisesRegex(
            CalibrationError, "excluded_evidence incompatible_work_boundary_counts"
        ):
            validate_cost_calibration(malformed_count, plan=plan)

        missing_accounting = copy.deepcopy(calibration)
        missing_accounting.pop("excluded_evidence")
        with self.assertRaisesRegex(
            CalibrationError, "excluded_evidence must be an object"
        ):
            validate_cost_calibration(missing_accounting, plan=plan)

        policy_tampered = copy.deepcopy(calibration)
        policy_tampered["excluded_evidence"]["fit_policy"] = "include_composite_rows"
        with self.assertRaisesRegex(CalibrationError, "invalid fit policy"):
            validate_cost_calibration(policy_tampered, plan=plan)

        dropped = copy.deepcopy(calibration)
        dropped["excluded_evidence"]["incompatible_work_boundary_counts"] = {}
        dropped["excluded_evidence"]["record_count"] = 0
        with self.assertRaisesRegex(
            CalibrationError, "excluded observation accounting mismatch"
        ):
            validate_cost_calibration(dropped, plan=plan)

        stripped = copy.deepcopy(calibration)
        stripped["observations"] = [
            item for item in stripped["observations"]
            if item.get("work_boundary") != "gemv_command_including_internal_sp_dma"
        ]
        with self.assertRaisesRegex(
            CalibrationError, "excluded observation accounting mismatch"
        ):
            validate_cost_calibration(stripped, plan=plan)

        unaccounted = copy.deepcopy(calibration)
        stray = observation_from_measurement(excluded_record)
        stray["run_id"] = stable_id("run", "exclusion-test", "unaccounted", 1)
        stray["sample_id"] = stable_id(
            "run", "cost_primitive", stray["run_id"], stray["event_index"],
            stray["event_kind"],
        )
        stray["work_boundary"] = next(
            node for node in plan["nodes"] if node["event_kind"] == "RSP_GEMV_CHUNK"
        )["attributes"]["tensor64.work_boundary"]
        unaccounted["observations"].append(stray)
        with self.assertRaisesRegex(
            CalibrationError, "unused or omitted primitive observations"
        ):
            validate_cost_calibration(unaccounted, plan=plan)

    def test_prediction_refuses_incomplete_or_mismatched_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = write_timeloop_bundle(pack_path=PACK, output_dir=Path(temporary) / "mapping")
            candidate = bundle["candidates"][0]
            plan = build_chakra_plan(bundle, candidate["candidate_id"])
        incomplete = {
            "artifact_kind": "tensor64_physical_cost_calibration",
            "schema_version": 1,
            "status": "incomplete",
        }
        with self.assertRaisesRegex(SchedulerError, "calibration is incomplete"):
            predict_plan(plan, incomplete)

    def test_pairwise_contention_models_expose_estimate_and_upper_slowdown(self):
        def record(tag, mode, measurements, *, level):
            return {
                "tag": tag,
                "source_kind": "physical",
                "capture_provenance": {"capture_state": "complete"},
                "raw_fields": {"mode": mode, "level": str(level)},
                "measurements": measurements,
            }

        records = []
        for level, (pi_iso, sp_iso, wall, sp_drain) in enumerate((
            (100, 40, 101, 42),
            (200, 80, 202, 88),
        )):
            records.extend((
                record("PI_SP_CONTENTION", "pi_only", {
                    "pi_issue_to_observed_completion_ticks": pi_iso
                }, level=level),
                record("PI_SP_CONTENTION", "sp_dma_only", {
                    "sp_observed_ticks": sp_iso
                }, level=level),
                record("PI_SP_CONTENTION", "pi_plus_sp_dma", {
                    "wall_ticks": wall,
                    "overlap_start_to_sp_drain_ticks": sp_drain,
                    "pi_exposed_wait_after_sp_drain_ticks": wall - sp_drain,
                }, level=level),
            ))
        pair = summarize_contention_evidence(records)["scheduler_pair_models"][
            "pairs"
        ]["pi_dma|sp_dma"]
        self.assertEqual(pair["policy"], "physical_concurrent_slowdown")
        self.assertEqual(
            pair["duration_multiplier_estimate"]["pi_dma"],
            {"numerator": 101, "denominator": 100},
        )
        self.assertEqual(
            pair["duration_multiplier_estimate"]["sp_dma"],
            {"numerator": 43, "denominator": 40},
        )
        self.assertEqual(
            pair["duration_multiplier_upper"]["pi_dma"],
            {"numerator": 101, "denominator": 100},
        )
        self.assertEqual(
            pair["duration_multiplier_upper"]["sp_dma"],
            {"numerator": 11, "denominator": 10},
        )

    def test_cpu_pi_contention_can_calibrate_concurrent_slowdown(self):
        def record(mode, measurements, *, level):
            return {
                "tag": "CPU_PI_CONTENTION",
                "source_kind": "physical",
                "capture_provenance": {"capture_state": "complete"},
                "raw_fields": {"mode": mode, "level": str(level)},
                "measurements": measurements,
            }

        records = []
        for level, (cpu_iso, pi_iso, cpu_mix, pi_mix, wall) in enumerate((
            (40, 100, 44, 102, 104),
            (42, 200, 46, 204, 205),
        )):
            records.extend((
                record("cpu_only", {"cpu_compute_observed_ticks": cpu_iso}, level=level),
                record("pi_only", {
                    "pi_issue_to_observed_completion_ticks": pi_iso
                }, level=level),
                record("cpu_plus_pi", {
                    "cpu_compute_observed_ticks": cpu_mix,
                    "pi_issue_to_observed_completion_ticks": pi_mix,
                    "wall_ticks": wall,
                }, level=level),
            ))

        summary = summarize_contention_evidence(records)
        self.assertEqual(len(summary["cpu_pi_levels"]), 2)
        pair = summary["scheduler_pair_models"]["pairs"]["cpu|pi_dma"]
        self.assertEqual(pair["evidence_status"], "physical_measured")
        self.assertEqual(pair["policy"], "physical_concurrent_slowdown")
        self.assertEqual(
            pair["duration_multiplier_estimate"]["cpu"],
            {"numerator": 461, "denominator": 420},
        )
        self.assertEqual(
            pair["duration_multiplier_upper"]["cpu"],
            {"numerator": 11, "denominator": 10},
        )
        self.assertEqual(
            pair["duration_multiplier_estimate"]["pi_dma"],
            {"numerator": 51, "denominator": 50},
        )
        self.assertEqual(
            pair["duration_multiplier_upper"]["pi_dma"],
            {"numerator": 51, "denominator": 50},
        )
        self.assertEqual(
            summary["scheduler_pair_models"]["status"],
            "partial_physical_pairwise",
        )

    def test_cpu_pi_partial_overlap_stays_conservatively_serialized(self):
        def record(mode, measurements):
            return {
                "tag": "CPU_PI_CONTENTION",
                "source_kind": "physical",
                "capture_provenance": {"capture_state": "complete"},
                "raw_fields": {"mode": mode, "level": "0"},
                "measurements": measurements,
            }

        summary = summarize_contention_evidence([
            record("cpu_only", {"cpu_compute_observed_ticks": 100}),
            record("pi_only", {"pi_issue_to_observed_completion_ticks": 100}),
            record("cpu_plus_pi", {
                "cpu_compute_observed_ticks": 110,
                "pi_issue_to_observed_completion_ticks": 110,
                "wall_ticks": 170,
            }),
        ])
        pair = summary["scheduler_pair_models"]["pairs"]["cpu|pi_dma"]
        self.assertEqual(pair["evidence_status"], "physical_measured")
        self.assertEqual(
            pair["policy"], "conservative_serialize_partial_overlap_unmodeled"
        )
        self.assertNotIn("duration_multiplier_estimate", pair)

    def test_cpu_pi_serialize_when_overlap_is_near_zero(self):
        def record(mode, measurements):
            return {
                "tag": "CPU_PI_CONTENTION",
                "source_kind": "physical",
                "capture_provenance": {"capture_state": "complete"},
                "raw_fields": {"mode": mode, "level": "0"},
                "measurements": measurements,
            }

        summary = summarize_contention_evidence([
            record("cpu_only", {"cpu_compute_observed_ticks": 1000}),
            record("pi_only", {"pi_issue_to_observed_completion_ticks": 2000}),
            record("cpu_plus_pi", {
                "cpu_compute_observed_ticks": 1000,
                "pi_issue_to_observed_completion_ticks": 2000,
                "wall_ticks": 2980,  # overlap = 1000 + 2000 - 2980 = 20 ticks <= 5% of 1000
            }),
        ])
        pair = summary["scheduler_pair_models"]["pairs"]["cpu|pi_dma"]
        self.assertEqual(pair["evidence_status"], "physical_measured")
        self.assertEqual(pair["policy"], "physical_serialize")
        self.assertEqual(pair["max_overlap_fraction_of_shorter"], {"numerator": 1, "denominator": 50})

    def test_contention_summary_pairs_complete_physical_levels_without_applying_policy(self):
        def record(tag, mode, measurements, *, level=1):
            return {
                "tag": tag,
                "source_kind": "physical",
                "capture_provenance": {"capture_state": "complete"},
                "raw_fields": {"mode": mode, "level": str(level)},
                "measurements": measurements,
            }

        records = [
            record("RDRAM_CONTENTION", "cpu_only", {"cpu_rdram_observed_ticks": 100}),
            record("RDRAM_CONTENTION", "sp_dma_only", {"sp_observed_ticks": 80}),
            record("RDRAM_CONTENTION", "cpu_plus_sp_dma", {
                "cpu_rdram_observed_ticks": 125, "wall_ticks": 140
            }),
            record("PI_SP_CONTENTION", "pi_only", {
                "pi_issue_to_observed_completion_ticks": 90
            }),
            record("PI_SP_CONTENTION", "sp_dma_only", {"sp_observed_ticks": 70}),
            record("PI_SP_CONTENTION", "pi_plus_sp_dma", {
                "wall_ticks": 110,
                "overlap_start_to_sp_drain_ticks": 75,
                "pi_exposed_wait_after_sp_drain_ticks": 35,
            }),
            {
                "tag": "CPU_RSP_OVERLAP",
                "source_kind": "physical",
                "capture_provenance": {"capture_state": "complete"},
                "raw_fields": {"sample": "0"},
                "measurements": {
                    "cpu_compute_isolated_ticks": 100,
                    "rsp_compute_isolated_ticks": 60,
                    "cpu_compute_during_rsp_ticks": 120,
                    "rsp_exposed_tail_after_cpu_ticks": 20,
                    "wall_ticks": 140,
                },
            },
        ]
        summary = summarize_contention_evidence(records)
        self.assertEqual(summary["status"], "measured")
        self.assertFalse(summary["scheduler_policy_applied"])
        rdram = summary["rdram_cpu_sp_levels"][0]
        self.assertEqual(rdram["cpu_slowdown_ratio"], {"numerator": 5, "denominator": 4})
        self.assertEqual(
            rdram["combined_isolated_work_over_mixed_wall_ratio"],
            {"numerator": 9, "denominator": 7},
        )
        pi_sp = summary["pi_sp_levels"][0]
        self.assertEqual(
            pi_sp["combined_isolated_work_over_mixed_wall_ratio"],
            {"numerator": 16, "denominator": 11},
        )
        self.assertEqual(pi_sp["mixed_pi_tail_ticks_median"], 35)
        cpu_rsp = summary["cpu_rsp"]
        self.assertEqual(cpu_rsp["sample_count"], 1)
        self.assertEqual(
            cpu_rsp["cpu_slowdown_ratio"],
            {"numerator": 6, "denominator": 5},
        )
        self.assertEqual(
            cpu_rsp["combined_isolated_work_over_mixed_wall_ratio"],
            {"numerator": 8, "denominator": 7},
        )
        pair_models = summary["scheduler_pair_models"]
        self.assertEqual(pair_models["status"], "partial_physical_pairwise")
        self.assertEqual(
            pair_models["pairs"]["cpu|sp_dma"]["policy"],
            "conservative_serialize_partial_overlap_unmodeled",
        )
        self.assertEqual(
            pair_models["pairs"]["cpu|sp_dma"][
                "max_overlap_fraction_of_shorter"
            ],
            {"numerator": 1, "denominator": 2},
        )
        self.assertEqual(
            pair_models["pairs"]["pi_dma|sp_dma"]["policy"],
            "conservative_serialize_partial_overlap_unmodeled",
        )
        self.assertEqual(
            pair_models["pairs"]["cpu|pi_dma"]["policy"],
            "conservative_serialize_unmeasured",
        )
        self.assertNotIn(
            "duration_multiplier_estimate",
            pair_models["pairs"]["pi_dma|sp_dma"],
            "partial-overlap synthetic evidence must not invent slowdown multipliers",
        )
        self.assertEqual(cpu_rsp["rsp_tail_ticks_median"], 20)

    def test_calibration_cli_reports_aggregate_evidence_without_fitting_it(self):
        profile_id = stable_id("hardware_profile", "physical-test")
        revision_id = stable_id("calibration_revision", "physical-test")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_path = root / "plan.json"
            records_path = root / "records.jsonl"
            records_path_2 = root / "records-2.jsonl"
            output_path = root / "calibration.json"
            plan_path.write_text(json.dumps({
                "lineage": {
                    "hardware_profile_id": profile_id,
                    "profile_binding_status": "runtime_captured",
                    "calibration_revision": revision_id,
                }
            }), encoding="utf-8")
            records_path.write_text(
                json.dumps({"tag": "LAYER_ARCHETYPE", "source_kind": "physical"}) + "\n",
                encoding="utf-8",
            )
            records_path_2.write_text(
                json.dumps({"tag": "LAYER_ARCHETYPE", "source_kind": "physical"}) + "\n",
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                self.assertEqual(calibration_main([
                    "--plan", str(plan_path),
                    "--records", str(records_path),
                    "--records", str(records_path_2),
                    "--output", str(output_path),
                ]), 0)
            artifact = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(artifact["status"], "incomplete")
        self.assertEqual(artifact["profile_binding_status"], "not_established")
        self.assertEqual(artifact["observations"], [])
        self.assertEqual(artifact["excluded_evidence"]["tag_counts"], {"LAYER_ARCHETYPE": 2})

    def test_normalize_and_fit_contention_pipeline(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "normalize_u08_contention",
            ROOT / "scripts/normalize_u08_contention.py",
        )
        norm_mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(norm_mod)

        capture_dir = (
            ROOT / "benchmarks/n64/results/physical-sc64/20261009-223727--0700-u08-contention"
        )
        if not capture_dir.is_dir():
            self.skipTest("Historical U08 capture directory not found")

        with tempfile.TemporaryDirectory() as tempdir:
            temp_root = Path(tempdir)
            norm_out = temp_root / "test-normalized.jsonl"
            policy_out = temp_root / "test-policy.json"

            artifact = norm_mod.normalize_and_fit_contention(
                capture_dir,
                normalized_output=norm_out,
                policy_output=policy_out,
            )

            self.assertEqual(artifact["total_records"], 83)
            self.assertEqual(artifact["summary"]["rdram_levels_count"], 3)
            self.assertEqual(artifact["summary"]["pi_sp_levels_count"], 2)
            pairs = artifact["scheduler_pair_models"]["pairs"]
            self.assertEqual(pairs["pi_dma|sp_dma"]["policy"], "physical_concurrent_slowdown")
            self.assertEqual(pairs["cpu|sp_dma"]["policy"], "physical_serialize")
            self.assertTrue(norm_out.is_file())
            self.assertTrue(policy_out.is_file())


if __name__ == "__main__":
    unittest.main()
