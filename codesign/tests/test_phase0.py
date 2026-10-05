from __future__ import annotations

from pathlib import Path
import unittest

from tensor64_codesign.ids import stable_id
from tensor64_codesign.manifests import (
    ManifestError,
    load_json,
    validate_layout_overlay,
    validate_resource_manifest,
)
from tensor64_codesign.telemetry import (
    normalize_positional_record,
    normalize_telemetry_line,
    pi_service_rate_decimal_mb_s,
)


ROOT = Path(__file__).resolve().parents[2]


class StableIdTests(unittest.TestCase):
    def test_deterministic_and_dict_order_independent(self):
        a = stable_id("semantic_op", "falcon", {"layer": 0, "role": "gate"})
        b = stable_id("semantic_op", "falcon", {"role": "gate", "layer": 0})
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("t64:semantic_op:v1:"))
        self.assertEqual(len(a.rsplit(":", 1)[1]), 24)

    def test_profile_ids_match_checked_in_templates(self):
        self.assertEqual(
            stable_id("hardware_profile", "physical", "boot-safe-template", 1),
            "t64:hardware_profile:v1:18bb8b30603c40b4e9f6c99a",
        )
        self.assertEqual(
            stable_id("hardware_profile", "emulator", "ares-v148.7", "smoke-2026-10-04"),
            "t64:hardware_profile:v1:3593b56dd55d383e15dacde1",
        )


class ManifestTests(unittest.TestCase):
    def test_physical_and_ares_profiles_validate_and_are_distinct(self):
        physical = load_json(ROOT / "codesign/configs/hardware/physical-safe-template.json")
        ares = load_json(ROOT / "codesign/configs/hardware/ares-v148-template.json")
        validate_resource_manifest(physical)
        validate_resource_manifest(ares)
        self.assertEqual(physical["hardware_profile"]["profile_kind"], "physical")
        self.assertEqual(ares["hardware_profile"]["profile_kind"], "emulator")
        self.assertNotEqual(
            physical["hardware_profile"]["hardware_profile_id"],
            ares["hardware_profile"]["hardware_profile_id"],
        )
        self.assertNotEqual(
            physical["hardware_profile"]["calibration_revision"],
            ares["hardware_profile"]["calibration_revision"],
        )

    def test_layout_overlay_exact_byte_accounting(self):
        overlay = {
            "schema_version": 1,
            "model_id": stable_id("model", "Falcon-H1-Tiny-90M-Instruct"),
            "model_revision": stable_id("model_revision", "e6389502"),
            "bindings": [{
                "layout_id": stable_id("layout", "layer0.gate_proj", "T64FHM01"),
                "semantic_op_id": stable_id("semantic_op", "layer0.gate_proj"),
                "tensor_id": stable_id("tensor", "layer0.gate_proj.weight"),
                "pack": {"format": "T64FHM01", "sha256": "0" * 64},
                "byte_range": {"offset": 11379456, "length": 221184},
                "quantization": {
                    "representation": "group64_int4_affine_bf16",
                    "group_size": 64,
                },
                "packing": {
                    "slab_rows": 768,
                    "slab_count": 1,
                    "slab_bytes": 221184,
                    "code_bytes_per_slab": 196608,
                    "order": "group-major rows-in-lanes",
                },
            }],
        }
        validate_layout_overlay(overlay)
        overlay["bindings"][0]["byte_range"]["length"] -= 1
        with self.assertRaisesRegex(ManifestError, "slab_count"):
            validate_layout_overlay(overlay)


class TelemetryTests(unittest.TestCase):
    def test_smol_step_keeps_exposed_wait_separate(self):
        rec = normalize_telemetry_line(
            "T64BENCH,SMOL_STEP,n=10,total_ticks=138810628,"
            "dma_ticks=28127668,rsp_ticks=32170003,epilogue_ticks=47864710,"
            "rom_bytes=47999008",
            source_kind="ares",
        )
        self.assertEqual(rec.clock_domain, "ares_guest_cp0_count")
        self.assertEqual(rec.values["wall_ticks"], 138810628)
        self.assertEqual(rec.values["pi_bytes_issued"], 47999008)
        self.assertEqual(rec.values["pi_exposed_wait_ticks"], 28127668)
        self.assertNotIn("pi_issue_to_observed_completion_ticks", rec.values)
        with self.assertRaisesRegex(ValueError, "exposed wait"):
            pi_service_rate_decimal_mb_s(rec, ticks_per_second=46_875_000)

    def test_stage5_brackets_are_not_exposed_wait(self):
        rec = normalize_telemetry_line(
            "LAYER_ARCHETYPE,name=gated_ffn_i4,streamed_bytes=589824,"
            "pi_lower_ticks=1000,pi_upper_ticks=1200,rsp_ticks=700,"
            "cpu_epilogue_ticks=300,wall_ticks=1800",
            source_kind="physical",
        )
        self.assertEqual(rec.clock_domain, "physical_console_cp0_count")
        self.assertEqual(
            rec.values["pi_issue_to_observed_completion_lower_ticks"], 1000
        )
        self.assertEqual(
            rec.values["pi_issue_to_observed_completion_upper_ticks"], 1200
        )
        self.assertNotIn("pi_exposed_wait_ticks", rec.values)
        self.assertEqual(rec.values["wall_ticks"], 1800)

    def test_controlled_pi_positional_record_uses_issue_completion(self):
        header = (
            "PI_FIELDS,pattern,traffic,block_bytes,sample,target_bytes,actual_bytes,"
            "requests,sum_issue_to_observed_done_ticks,wall_ticks,exposed_ticks,"
            "rsp_submit_to_drain_ticks,pi_service_rate_valid,"
            "pi_service_rate_MB_s_milli,wall_rate_MB_s_milli,observed_min,"
            "observed_median,observed_p95,observed_max,final_min,final_median,"
            "final_p95,final_max,checksum_fnv1a32"
        )
        row = (
            "PI_BLOCK,sequential,idle_vi,4096,0,1048576,1048576,256,"
            "2000000,2200000,150000,0,1,24576,22341,7000,7500,8000,9000,"
            "7100,7600,8100,9100,deadbeef"
        )
        rec = normalize_positional_record(
            row, field_header_line=header, source_kind="physical"
        )
        self.assertEqual(rec.values["pi_bytes_issued"], 1048576)
        self.assertEqual(
            rec.values["pi_issue_to_observed_completion_ticks"], 2000000
        )
        self.assertEqual(rec.values["pi_exposed_wait_ticks"], 150000)
        self.assertEqual(rec.values["wall_ticks"], 2200000)
        expected = 1048576 / (2000000 / 46_875_000) / 1_000_000
        self.assertAlmostEqual(
            pi_service_rate_decimal_mb_s(rec, ticks_per_second=46_875_000),
            expected,
        )

    def test_controlled_pi_marks_overlap_service_rate_invalid(self):
        header = (
            "PI_DECODE_FIELDS,order,traffic,slab_count,bytes,"
            "sum_issue_to_observed_done_ticks,wall_ticks,exposed_ticks,"
            "rsp_submit_to_drain_ticks,pi_service_rate_valid,"
            "pi_service_rate_MB_s_milli,wall_rate_MB_s_milli,observed_min,"
            "observed_median,observed_p95,observed_max,final_min,final_median,"
            "final_p95,final_max,checksum_fnv1a32"
        )
        row = (
            "PI_DECODE_SLABS,falcon_layer_then_head_order,rsp,10,1000000,"
            "3000000,2800000,100000,2700000,0,0,16741,100,110,120,130,"
            "150,160,170,180,12345678"
        )
        rec = normalize_positional_record(
            row, field_header_line=header, source_kind="physical"
        )
        with self.assertRaisesRegex(ValueError, "explicitly marks"):
            pi_service_rate_decimal_mb_s(rec, ticks_per_second=46_875_000)


if __name__ == "__main__":
    unittest.main()
