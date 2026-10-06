from __future__ import annotations

import copy
import unittest

from tensor64_codesign.scoped_union import (
    ScopedUnionError,
    validate_rev4_scoped_union,
)


PROFILE = "t64:hardware_profile:v1:" + "a" * 24
CALIBRATION = "t64:calibration_revision:v1:" + "b" * 24

SCOPE_EVENTS = {
    "pi_small": {"PI_SLAB_FETCH": 54},
    "pi_large": {"PI_SLAB_FETCH": 24},
    "sp_in": {
        "SP_DMA_ACTIVATION_TO_DMEM": 42,
        "SP_DMA_WEIGHT_TO_DMEM": 42,
    },
    "sp_out": {"SP_DMA_GROUP_DOT_TO_RDRAM": 42},
    "cpu_rsp": {
        "CPU_ACTIVATION_QUANTIZATION": 9,
        "RSP_GEMV_CHUNK": 15,
        "CPU_RSP_WAIT_AND_INVALIDATE": 18,
        "CPU_AFFINE_EPILOGUE": 9,
    },
}


def _feature(event: str) -> tuple[str, str, str]:
    return {
        "PI_SLAB_FETCH": ("bytes", "pi_issue_to_observed_completion", "pi_dma_to_rdram"),
        "CPU_ACTIVATION_QUANTIZATION": ("bytes_rw", "cpu_elapsed", "cpu_quantize_and_group_sum"),
        "SP_DMA_ACTIVATION_TO_DMEM": ("bytes", "sp_dma_issue_to_completion", "sp_dma_transfer"),
        "SP_DMA_WEIGHT_TO_DMEM": ("bytes", "sp_dma_issue_to_completion", "sp_dma_transfer"),
        "RSP_GEMV_CHUNK": ("macs", "rsp_submit_to_observed_drain", "gemv_command_including_internal_sp_dma"),
        "SP_DMA_GROUP_DOT_TO_RDRAM": ("bytes", "sp_dma_issue_to_completion", "sp_dma_transfer"),
        "CPU_RSP_WAIT_AND_INVALIDATE": ("bytes", "cpu_elapsed", "drained_rsp_wait_plus_invalidate"),
        "CPU_AFFINE_EPILOGUE": ("bytes_rw", "cpu_elapsed", "cpu_affine_epilogue"),
    }[event]


def _record(scope: str, event: str, index: int) -> dict:
    feature_kind, semantics, boundary = _feature(event)
    record = {
        "tag": "T64BENCH/COST_PRIMITIVE",
        "source_kind": "physical",
        "clock_domain": "physical_console_cp0_count",
        "run_id": f"t64:run:v1:{SCOPE_ORDER.index(scope) + 1:024x}",
        "event_index": index,
        "hardware_profile_id": PROFILE,
        "calibration_revision": CALIBRATION,
        "capture_provenance": {"capture_state": "complete"},
        "hardware_profile_dimensions": {"profile_binding_status": "runtime_captured"},
        "measurements": {
            "cost_feature_value": index + 1,
            "cost_duration_lower_ticks": 100 + index,
            "cost_duration_upper_ticks": 100 + index,
        },
        "raw_fields": {
            "event_kind": event,
            "feature_kind": feature_kind,
            "duration_semantics": semantics,
            "work_boundary": boundary,
        },
    }
    if event == "RSP_GEMV_CHUNK":
        record["raw_fields"]["kernel_id"] = "t64:kernel:v1:" + "c" * 24
    if event in {
        "PI_SLAB_FETCH",
        "SP_DMA_ACTIVATION_TO_DMEM",
        "SP_DMA_WEIGHT_TO_DMEM",
        "SP_DMA_GROUP_DOT_TO_RDRAM",
    }:
        record["raw_fields"]["rdram_mod_16"] = "0"
        if event != "PI_SLAB_FETCH":
            record["raw_fields"]["rsp_dmem_mod_16"] = "0"
    return record


SCOPE_ORDER = tuple(SCOPE_EVENTS)


def _valid_scopes() -> dict[str, list[dict]]:
    scopes = {}
    for scope, events in SCOPE_EVENTS.items():
        rows = []
        index = 0
        for event, count in events.items():
            for _ in range(count):
                rows.append(_record(scope, event, index))
                index += 1
        scopes[scope] = rows
    return scopes


class Rev4ScopedUnionTests(unittest.TestCase):
    def test_accepts_exact_five_scope_union(self):
        result = validate_rev4_scoped_union(_valid_scopes())
        self.assertEqual(len(result["records"]), 255)
        self.assertEqual(result["manifest"]["hardware_profile_id"], PROFILE)
        self.assertEqual(result["manifest"]["calibration_revision"], CALIBRATION)
        self.assertEqual(len(result["manifest"]["run_ids"]), 5)
        self.assertEqual(
            result["manifest"]["event_counts"]["PI_SLAB_FETCH"],
            78,
        )

    def test_rejects_missing_scope(self):
        scopes = _valid_scopes()
        del scopes["sp_out"]
        with self.assertRaisesRegex(ScopedUnionError, "exactly these scopes"):
            validate_rev4_scoped_union(scopes)

    def test_rejects_wrong_scope_event_count(self):
        scopes = _valid_scopes()
        scopes["pi_small"].pop()
        with self.assertRaisesRegex(ScopedUnionError, "pi_small event counts"):
            validate_rev4_scoped_union(scopes)

    def test_rejects_duplicate_stable_sample(self):
        scopes = _valid_scopes()
        scopes["pi_small"][-1] = copy.deepcopy(scopes["pi_small"][0])
        with self.assertRaisesRegex(ScopedUnionError, "duplicate stable sample"):
            validate_rev4_scoped_union(scopes)

    def test_rejects_mixed_hardware_profiles(self):
        scopes = _valid_scopes()
        scopes["cpu_rsp"][0]["hardware_profile_id"] = (
            "t64:hardware_profile:v1:" + "d" * 24
        )
        with self.assertRaisesRegex(ScopedUnionError, "one hardware profile"):
            validate_rev4_scoped_union(scopes)

    def test_rejects_reused_run_id_across_scopes(self):
        scopes = _valid_scopes()
        reused = scopes["pi_small"][0]["run_id"]
        for row in scopes["pi_large"]:
            row["run_id"] = reused
        with self.assertRaisesRegex(ScopedUnionError, "five distinct run IDs"):
            validate_rev4_scoped_union(scopes)


if __name__ == "__main__":
    unittest.main()
