from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tensor64_codesign.ids import stable_id
from tensor64_codesign.evidence import ingest_capture_bundle, ingest_telemetry_text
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
    pi_service_rate_interval_decimal_mb_s,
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

    def test_physical_frontier_rate_uses_explicit_service_bounds(self):
        rec = normalize_telemetry_line(
            "PI_FRONTIER,lat=5,pwd=12,pgs=15,rls=2,bytes=1400800,"
            "service_min_ticks=8633723,service_max_ticks=8633784",
            source_kind="physical",
        )
        slow, fast = pi_service_rate_interval_decimal_mb_s(
            rec, ticks_per_second=46_875_000
        )
        self.assertLess(slow, fast)
        self.assertAlmostEqual(slow, 7.605, places=2)
        self.assertNotIn("pi_exposed_wait_ticks", rec.values)

    def test_fine_profile_and_ring_counters_keep_distinct_meanings(self):
        fine_pi = normalize_telemetry_line(
            "T64BENCH,FINE_PI,n=1,wait=55,dma_raw=100",
            source_kind="physical",
        )
        self.assertEqual(fine_pi.values["pi_exposed_wait_ticks"], 55)
        self.assertEqual(fine_pi.values["pi_dma_init_to_irq_sum_ticks"], 100)
        self.assertNotIn("wall_ticks", fine_pi.values)
        self.assertNotIn("pi_issue_to_observed_completion_ticks", fine_pi.values)
        with self.assertRaisesRegex(ValueError, "exposed wait"):
            pi_service_rate_decimal_mb_s(fine_pi, ticks_per_second=46_875_000)

        roofline = normalize_telemetry_line(
            "T64BENCH,PI_ROOFLINE_STEP,n=1,desc_issued=3,bytes_issued=192,"
            "desc_completed=2,bytes_completed=128,desc_consumed=1,"
            "bytes_consumed=64,desc_discarded=1,bytes_discarded=64,resets=1,"
            "idle_ticks=7,dma_ticks=300",
            source_kind="physical",
        )
        self.assertEqual(roofline.values["pi_bytes_issued"], 192)
        self.assertEqual(roofline.values["pi_bytes_completed"], 128)
        self.assertEqual(roofline.values["pi_bytes_consumed"], 64)
        self.assertEqual(roofline.values["pi_bytes_discarded"], 64)
        self.assertEqual(roofline.values["pi_ring_resets"], 1)
        self.assertEqual(
            roofline.values["pi_no_dma_active_gap_before_issue_ticks"], 7
        )
        self.assertEqual(roofline.values["pi_dma_init_to_irq_sum_ticks"], 300)
        with self.assertRaisesRegex(ValueError, "no PI issue-to-observed"):
            pi_service_rate_decimal_mb_s(roofline, ticks_per_second=46_875_000)

    def test_cpu_rsp_overlap_positional_record_is_normalized(self):
        rec = normalize_telemetry_line(
            "CPU_RSP_OVERLAP,2,423439,70960,496477,70994,567523",
            source_kind="physical",
        )
        self.assertEqual(rec.raw_fields["sample"], "2")
        self.assertEqual(rec.values["cpu_compute_isolated_ticks"], 423439)
        self.assertEqual(rec.values["rsp_compute_isolated_ticks"], 70960)
        self.assertEqual(rec.values["cpu_compute_during_rsp_ticks"], 496477)
        self.assertEqual(
            rec.values["rsp_exposed_tail_after_cpu_ticks"], 70994
        )
        self.assertEqual(rec.values["wall_ticks"], 567523)

    def test_rsp_sync_baseline_is_normalized(self):
        rec = normalize_telemetry_line(
            "RSP_SYNC_BASELINE,mode=empty_wait,sample=3,sync_ticks=41",
            source_kind="physical",
        )
        self.assertEqual(rec.values["rsp_sync_observed_ticks"], 41)
        self.assertNotIn("rsp_submit_to_observed_drain_ticks", rec.values)

    def test_cost_primitive_trace_interval_and_stable_lineage_are_preserved(self):
        ids = {
            "model_revision_id": stable_id("model_revision", "phase5"),
            "semantic_op_id": stable_id("semantic_op", "phase5"),
            "layout_id": stable_id("layout", "phase5"),
            "candidate_id": stable_id("candidate", "phase5"),
            "mapping_id": stable_id("mapping", "phase5"),
            "kernel_id": stable_id("kernel", "phase5"),
            "plan_node_id": stable_id("plan_node", "phase5"),
        }
        fields = ",".join(f"{key}={value}" for key, value in ids.items())
        row = (
            "T64BENCH,COST_PRIMITIVE,event_kind=CPU_AFFINE_EPILOGUE,"
            "feature_kind=bytes_rw,duration_semantics=cpu_elapsed,"
            "feature_value=64,duration_lower_ticks=99,duration_upper_ticks=101,"
            "trace_start_ticks=200,trace_end_ticks=300,"
            "raw_start_counter=1200,raw_end_counter=1301," + fields
        )
        normalized = normalize_telemetry_line(row, source_kind="physical")
        self.assertEqual(normalized.values["trace_start_ticks"], 200)
        self.assertEqual(normalized.values["trace_end_ticks"], 300)
        self.assertEqual(normalized.raw_fields["raw_start_counter"], "1200")

        profile = load_json(ROOT / "codesign/configs/hardware/physical-safe-template.json")
        records = ingest_telemetry_text(
            row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )
        self.assertEqual(len(records), 1)
        for key, value in ids.items():
            self.assertEqual(records[0][key], value)
        self.assertEqual(
            records[0]["counter_interval"],
            {
                "counter_bits": 32,
                "raw_start_counter": 1200,
                "raw_end_counter": 1301,
                "wrap_safe_delta_ticks": 101,
            },
        )

        mapped_row = (
            "T64BENCH,MAPPED_EVENT,event_kind=CPU_AFFINE_EPILOGUE,resource_id=cpu,"
            "trace_start_ticks=400,trace_end_ticks=500,"
            "raw_start_counter=1400,raw_end_counter=1500," + fields
        )
        mapped_record = ingest_telemetry_text(
            mapped_row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )[0]
        self.assertEqual(mapped_record["tag"], "T64BENCH/MAPPED_EVENT")
        self.assertEqual(mapped_record["measurements"]["trace_start_ticks"], 400)
        self.assertEqual(mapped_record["measurements"]["trace_end_ticks"], 500)
        self.assertEqual(mapped_record["plan_node_id"], ids["plan_node_id"])
        self.assertEqual(
            mapped_record["counter_interval"]["wrap_safe_delta_ticks"], 100
        )
        try:
            import jsonschema
        except ModuleNotFoundError:
            return
        jsonschema.validate(
            mapped_record,
            load_json(ROOT / "codesign/schemas/measurement_record.schema.json"),
        )

    def test_raw_counter_interval_is_wrap_safe_and_validates_cost_bounds(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        row = (
            "T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH,"
            "feature_kind=bytes,feature_value=64,"
            "duration_lower_ticks=32,duration_upper_ticks=48,"
            "duration_semantics=pi_issue_to_observed_completion,"
            "raw_start_counter=0xfffffff0,raw_issue_counter=0x0,"
            "raw_end_counter=0x20,sample=0"
        )
        record = ingest_telemetry_text(
            row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )[0]
        self.assertEqual(
            record["counter_interval"],
            {
                "counter_bits": 32,
                "raw_start_counter": 0xFFFFFFF0,
                "raw_issue_counter": 0,
                "raw_end_counter": 0x20,
                "wrap_safe_delta_ticks": 48,
                "start_to_issue_delta_ticks": 16,
                "issue_to_end_delta_ticks": 32,
            },
        )

    def test_incomplete_raw_counter_interval_is_rejected(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        with self.assertRaisesRegex(ValueError, "must include start and end"):
            ingest_telemetry_text(
                "T64BENCH,MAPPED_EVENT,event_kind=test,resource_id=cpu,"
                "trace_start_ticks=1,trace_end_ticks=2,raw_start_counter=1",
                profile=profile,
                source_kind="physical",
                capture_state="complete",
                ticks_per_second=46_875_000,
            )

    def test_pi_transaction_scale_normalizes_size_alignment_and_counter_interval(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        row = (
            "PI_TRANSACTION_SCALE,bytes=24,sample=1,source_off=25088,"
            "source_mod_2k=512,source_mod_8=0,dst_mod_2k=256,dst_mod_16=0,"
            "expected_crc=12345678,observed_crc=12345678,mismatch_bytes=0,"
            "pre_guard_changes=0,post_guard_changes=0,match=1,"
            "raw_start_counter=200,raw_issue_counter=203,raw_end_counter=250"
        )
        record = ingest_telemetry_text(
            row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )[0]
        self.assertEqual(record["measurements"]["pi_bytes_issued"], 24)
        self.assertEqual(record["measurements"]["pi_source_mod_8"], 0)
        self.assertEqual(record["measurements"]["rdram_destination_mod_16"], 0)
        self.assertEqual(record["measurements"]["correctness_match"], 1)
        self.assertEqual(
            record["counter_interval"]["issue_to_end_delta_ticks"], 47
        )

    def test_pi_source_row_normalizes_row_geometry_and_counter_interval(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        row = (
            "PI_SOURCE_ROW,mode=cross_8,bytes=256,sample=1,"
            "source_off=75528,source_mod_2k=1800,source_end_mod_2k=8,"
            "source_rows_touched=2,dst_mod_2k=256,"
            "expected_crc=12345678,observed_crc=12345678,mismatch_bytes=0,"
            "pre_guard_changes=0,post_guard_changes=0,match=1,"
            "raw_start_counter=300,raw_issue_counter=303,raw_end_counter=360"
        )
        record = ingest_telemetry_text(
            row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )[0]
        measurements = record["measurements"]
        self.assertEqual(measurements["pi_bytes_issued"], 256)
        self.assertEqual(measurements["pi_source_mod_2k"], 1800)
        self.assertEqual(measurements["pi_source_end_mod_2k"], 8)
        self.assertEqual(measurements["pi_source_rows_touched"], 2)
        self.assertEqual(measurements["correctness_match"], 1)
        self.assertEqual(
            record["counter_interval"]["issue_to_end_delta_ticks"], 57
        )

    def test_pi_source_decode64k_normalizes_correctness_and_raw_count_interval(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        row = (
            "PI_SOURCE_DECODE64K,mode=cross_half,bytes=1024,sample=1,"
            "source_off=64512,source_cart_addr=0x1000fc00,"
            "source_start_upper16=0x1000,source_end_upper16=0x1001,"
            "crosses_64k=1,reference_chunks=2,"
            "expected_crc=9ddfe00d,observed_crc=9ddfe00d,"
            "mismatch_bytes=0,pre_guard_changes=0,post_guard_changes=0,"
            "dma_ok=1,match=1,raw_start_counter=100,"
            "raw_issue_counter=103,raw_end_counter=200"
        )
        record = ingest_telemetry_text(
            row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )[0]
        measurements = record["measurements"]
        self.assertEqual(measurements["pi_bytes_issued"], 1024)
        self.assertEqual(measurements["pi_source_crosses_64k"], 1)
        self.assertEqual(measurements["reference_chunks"], 2)
        self.assertEqual(measurements["correctness_match"], 1)
        self.assertEqual(
            record["counter_interval"]["issue_to_end_delta_ticks"], 97
        )

    def test_pi_rdram_edge_normalizes_correctness_and_raw_count_interval(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        row = (
            "PI_RDRAM_EDGE,placement=cross_8,bytes=256,source_off=16896,"
            "source_mod_2k=512,dst_mod_2k=1800,dst_end_mod_2k=8,"
            "expected_crc=9ddfe00d,observed_crc=9ddfe00d,"
            "mismatch_bytes=0,first_mismatch=4294967295,"
            "pre_guard_changes=0,post_guard_changes=0,dma_ok=1,match=1,"
            "raw_start_counter=100,raw_issue_counter=103,raw_end_counter=200"
        )
        record = ingest_telemetry_text(
            row,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )[0]
        self.assertEqual(record["measurements"]["pi_bytes_issued"], 256)
        self.assertEqual(
            record["measurements"]["rdram_destination_mod_2k"], 1800
        )
        self.assertEqual(record["measurements"]["data_mismatch_bytes"], 0)
        self.assertEqual(record["measurements"]["correctness_match"], 1)
        self.assertEqual(
            record["counter_interval"]["wrap_safe_delta_ticks"], 100
        )
        self.assertEqual(
            record["counter_interval"]["issue_to_end_delta_ticks"], 97
        )

    def test_sp_dma_and_rsp_compute_are_normalized(self):
        sp = normalize_telemetry_line(
            "SP_DMA,direction=rdram_to_dmem,bytes=2048,sample=2,sp_ticks=77",
            source_kind="physical",
        )
        self.assertEqual(sp.values["sp_bytes"], 2048)
        self.assertEqual(sp.values["sp_observed_ticks"], 77)
        self.assertNotIn("pi_bytes_issued", sp.values)

        rsp = normalize_telemetry_line(
            "RSP_COMPUTE,kernel=q16_matvec,vectors=64,repeats=32,macs=32768,"
            "sample=1,rsp_ticks=1234",
            source_kind="physical",
        )
        self.assertEqual(
            rsp.values["rsp_submit_to_observed_drain_ticks"], 1234
        )
        self.assertNotIn("wall_ticks", rsp.values)

    def test_cost_primitive_retains_direct_feature_and_duration_semantics(self):
        rec = normalize_telemetry_line(
            "T64BENCH,COST_PRIMITIVE,event_kind=RSP_GEMV_CHUNK,"
            "feature_kind=macs,feature_value=2048,duration_lower_ticks=990,"
            "duration_upper_ticks=1010,duration_semantics=rsp_submit_to_observed_drain,"
            "kernel_id=t64:kernel:v1:0123456789abcdef01234567",
            source_kind="physical",
        )
        self.assertEqual(rec.tag, "T64BENCH/COST_PRIMITIVE")
        self.assertEqual(rec.clock_domain, "physical_console_cp0_count")
        self.assertEqual(rec.values["cost_feature_value"], 2048)
        self.assertEqual(rec.values["cost_duration_lower_ticks"], 990)
        self.assertEqual(rec.values["cost_duration_upper_ticks"], 1010)
        self.assertEqual(
            rec.raw_fields["duration_semantics"], "rsp_submit_to_observed_drain"
        )
        self.assertEqual(
            rec.raw_fields["kernel_id"],
            "t64:kernel:v1:0123456789abcdef01234567",
        )

        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        lineage = {
            "model_revision_id": stable_id("model_revision", "primitive-test"),
            "layout_id": stable_id("layout", "primitive-test"),
            "candidate_id": stable_id("candidate", "primitive-test"),
            "mapping_id": stable_id("mapping", "primitive-test"),
            "plan_node_id": stable_id("plan_node", "primitive-test"),
        }
        records = ingest_telemetry_text(
            "T64BENCH,START,ticks_per_sec=46875000\n"
            "T64BENCH,COST_PRIMITIVE,event_kind=RSP_GEMV_CHUNK,"
            "feature_kind=macs,feature_value=2048,duration_lower_ticks=990,"
            "duration_upper_ticks=1010,duration_semantics=rsp_submit_to_observed_drain,"
            "kernel_id=t64:kernel:v1:0123456789abcdef01234567\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            lineage=lineage,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["tag"], "T64BENCH/COST_PRIMITIVE")
        self.assertEqual(records[0]["candidate_id"], lineage["candidate_id"])
        self.assertEqual(records[0]["plan_node_id"], lineage["plan_node_id"])
        self.assertEqual(records[0]["measurements"]["cost_feature_value"], 2048)
        self.assertEqual(
            records[0]["hardware_profile_dimensions"]["profile_binding_status"],
            "template_requires_runtime_capture",
        )

    def test_runtime_profile_meta_binds_physical_pi_and_ri_registers(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        text = (
            "META,schema=17,ticks_per_sec=46875000,"
            "hardware_profile_capture=runtime_registers_v1,"
            "dom1_lat=5,dom1_pwd=12,"
            "dom1_pgs=15,dom1_rls=2,ri_mode=1,ri_config=2,ri_select=3,"
            "ri_refresh=4,ri_latency=5\n"
            "T64BENCH,COST_PRIMITIVE,event_kind=CPU_AFFINE_EPILOGUE,"
            "feature_kind=bytes_rw,feature_value=384,duration_lower_ticks=99,"
            "duration_upper_ticks=101,duration_semantics=cpu_elapsed,sample=0\n"
        )
        records = ingest_telemetry_text(
            text,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        self.assertEqual(len(records), 1)
        record = records[0]
        dimensions = record["hardware_profile_dimensions"]
        self.assertEqual(dimensions["profile_binding_status"], "runtime_captured")
        self.assertEqual(
            dimensions["pi_register_overrides"],
            {"lat": 5, "pwd": 12, "pgs": 15, "rls": 2},
        )
        self.assertEqual(
            dimensions["rdram_register_overrides"],
            {"mode": 1, "config": 2, "select": 3, "refresh": 4, "latency": 5},
        )
        self.assertNotEqual(
            record["hardware_profile_id"],
            profile["hardware_profile"]["hardware_profile_id"],
        )
        self.assertEqual(record["raw_fields"]["ri_latency"], "5")

    def test_runtime_profile_v2_binds_cpu_and_count_provenance(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        text = (
            "META,schema=17,ticks_per_sec=46875000,"
            "hardware_profile_capture=runtime_registers_v2,"
            "dom1_lat=5,dom1_pwd=12,dom1_pgs=15,dom1_rls=2,"
            "ri_mode=1,ri_config=2,ri_select=3,ri_refresh=4,ri_latency=5,"
            "cp0_prid=0x00000b22,cp1_fcr0=0x00000511,"
            "count_clock_domain=cp0_count,"
            "count_rate_source=nominal_unverified,"
            "count_nominal_ticks_per_second=46875000,"
            "count_calibration_id=none\n"
            "T64BENCH,COST_PRIMITIVE,event_kind=CPU_AFFINE_EPILOGUE,"
            "feature_kind=bytes_rw,feature_value=384,duration_lower_ticks=99,"
            "duration_upper_ticks=101,duration_semantics=cpu_elapsed,sample=0\n"
        )
        records = ingest_telemetry_text(
            text,
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        dimensions = records[0]["hardware_profile_dimensions"]
        self.assertEqual(
            dimensions["cpu_identity"],
            {"cp0_prid": 0x00000B22, "cp1_fcr0": 0x00000511},
        )
        self.assertEqual(
            dimensions["count_clock_provenance"],
            {
                "clock_domain": "cp0_count",
                "rate_source": "nominal_unverified",
                "nominal_ticks_per_second": 46875000,
                "calibration_id": "none",
            },
        )
        self.assertEqual(
            records[0]["raw_fields"]["hardware_profile_capture"],
            "runtime_registers_v2",
        )
        self.assertEqual(
            dimensions["profile_binding_status"],
            "runtime_captured",
        )

    def test_runtime_profile_identity_ignores_only_dynamic_refresh_bank_bit(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )

        def record_for_refresh(refresh: int):
            text = (
                "META,schema=17,ticks_per_sec=46875000,"
                "hardware_profile_capture=runtime_registers_v2,"
                "dom1_lat=5,dom1_pwd=7,dom1_pgs=15,dom1_rls=1,"
                f"ri_mode=14,ri_config=64,ri_select=20,ri_refresh={refresh},"
                "ri_latency=15,cp0_prid=0x00000b10,cp1_fcr0=0x00000a00,"
                "count_clock_domain=cp0_count,"
                "count_rate_source=nominal_unverified,"
                "count_nominal_ticks_per_second=46875000,"
                "count_calibration_id=none\n"
                "T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH,"
                "feature_kind=bytes,feature_value=1024,duration_lower_ticks=90,"
                "duration_upper_ticks=95,"
                "duration_semantics=pi_issue_to_observed_completion,"
                "raw_start_counter=100,raw_issue_counter=105,"
                "raw_end_counter=195,sample=0\n"
            )
            return ingest_telemetry_text(
                text,
                profile=profile,
                source_kind="physical",
                capture_state="complete",
            )[0]

        base = record_for_refresh(0x007F3634)
        bank_flipped = record_for_refresh(0x007E3634)
        config_flipped = record_for_refresh(0x007D3634)

        self.assertEqual(base["hardware_profile_id"], bank_flipped["hardware_profile_id"])
        self.assertNotEqual(base["hardware_profile_id"], config_flipped["hardware_profile_id"])
        self.assertNotEqual(
            base["hardware_profile_dimensions"]["rdram_register_overrides"]["refresh"],
            bank_flipped["hardware_profile_dimensions"]["rdram_register_overrides"]["refresh"],
        )

    def test_runtime_profile_v2_rejects_unbound_nominal_calibration(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        text = (
            "META,schema=17,ticks_per_sec=46875000,"
            "hardware_profile_capture=runtime_registers_v2,"
            "dom1_lat=5,dom1_pwd=12,dom1_pgs=15,dom1_rls=2,"
            "ri_mode=1,ri_config=2,ri_select=3,ri_refresh=4,ri_latency=5,"
            "cp0_prid=0x00000b22,cp1_fcr0=0x00000511,"
            "count_clock_domain=cp0_count,"
            "count_rate_source=nominal_unverified,"
            "count_nominal_ticks_per_second=46875000,"
            "count_calibration_id=t64:count_calibration:v1:0123456789abcdef01234567\n"
            "T64BENCH,COST_PRIMITIVE,event_kind=CPU_AFFINE_EPILOGUE,"
            "feature_kind=bytes_rw,feature_value=384,duration_lower_ticks=99,"
            "duration_upper_ticks=101,duration_semantics=cpu_elapsed,sample=0\n"
        )
        with self.assertRaisesRegex(ValueError, "calibration_id=none"):
            ingest_telemetry_text(
                text,
                profile=profile,
                source_kind="physical",
                capture_state="complete",
            )

    def test_incomplete_runtime_profile_meta_does_not_bind_physical_profile(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        records = ingest_telemetry_text(
            "META,schema=17,ticks_per_sec=46875000,"
            "hardware_profile_capture=runtime_registers_v1,"
            "dom1_lat=5,dom1_pwd=12,"
            "dom1_pgs=15,dom1_rls=2,ri_mode=1,ri_config=2\n"
            "T64BENCH,COST_PRIMITIVE,event_kind=CPU_AFFINE_EPILOGUE,"
            "feature_kind=bytes_rw,feature_value=384,duration_lower_ticks=99,"
            "duration_upper_ticks=101,duration_semantics=cpu_elapsed,sample=0\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        self.assertEqual(
            records[0]["hardware_profile_dimensions"]["profile_binding_status"],
            "template_requires_runtime_capture",
        )

    def test_conflicting_runtime_profile_meta_is_rejected(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        prefix = (
            "META,schema=17,ticks_per_sec=46875000,"
            "hardware_profile_capture=runtime_registers_v1,"
            "dom1_lat=5,dom1_pwd=12,"
            "dom1_pgs=15,dom1_rls=2,ri_mode=1,ri_config=2,ri_select=3,"
            "ri_refresh=4,ri_latency=5\n"
        )
        with self.assertRaisesRegex(ValueError, "conflicting runtime hardware profile"):
            ingest_telemetry_text(
                prefix + prefix.replace("ri_latency=5", "ri_latency=6"),
                profile=profile,
                source_kind="physical",
                capture_state="complete",
            )

    def test_rdram_contention_preserves_non_additive_intervals(self):
        rec = normalize_telemetry_line(
            "RDRAM_CONTENTION,mode=cpu_plus_sp_dma,level=1,"
            "working_set_bytes=32768,rsp_repeats=32,sample=2,cpu_bytes=65536,"
            "sp_bytes=16384,cpu_ticks=900,wall_ticks=1100,checksum=deadbeef",
            source_kind="physical",
        )
        self.assertEqual(rec.values["rdram_working_set_bytes"], 32768)
        self.assertEqual(rec.values["sp_dma_repeats"], 32)
        self.assertEqual(rec.values["cpu_rdram_bytes"], 65536)
        self.assertEqual(rec.values["cpu_rdram_observed_ticks"], 900)
        self.assertEqual(rec.values["sp_bytes"], 16384)
        self.assertEqual(rec.values["wall_ticks"], 1100)
        self.assertNotIn("sp_observed_ticks", rec.values)
        self.assertNotEqual(
            rec.values["cpu_rdram_observed_ticks"], rec.values["wall_ticks"]
        )

    def test_cache_curve_is_normalized(self):
        rec = normalize_telemetry_line(
            "CACHE_CURVE,working_set_bytes=8192,stride_bytes=16,"
            "repetitions=256,sample=2,cached_ticks=123,"
            "uncached_ticks=456,checksum=deadbeef",
            source_kind="physical",
        )
        self.assertEqual(rec.values["cache_working_set_bytes"], 8192)
        self.assertEqual(rec.values["cache_stride_bytes"], 16)
        self.assertEqual(rec.values["cache_repetitions"], 256)
        self.assertEqual(rec.values["cache_cached_ticks"], 123)
        self.assertEqual(rec.values["cache_uncached_ticks"], 456)

    def test_pi_sp_contention_preserves_overlap_bounds(self):
        overlap = normalize_telemetry_line(
            "PI_SP_CONTENTION,mode=pi_plus_sp_dma,level=1,pi_bytes=16384,"
            "rsp_repeats=32,sp_bytes=8192,sample=3,sp_drain_ticks=700,"
            "pi_tail_wait_ticks=50,wall_ticks=750,signature=12345678",
            source_kind="physical",
        )
        self.assertEqual(overlap.values["pi_transfer_bytes_configured"], 16384)
        self.assertEqual(overlap.values["pi_bytes_issued"], 16384)
        self.assertEqual(overlap.values["sp_transfer_bytes_configured"], 8192)
        self.assertEqual(overlap.values["sp_bytes"], 8192)
        self.assertEqual(overlap.values["sp_dma_repeats"], 32)
        self.assertEqual(overlap.values["overlap_start_to_sp_drain_ticks"], 700)
        self.assertEqual(
            overlap.values["pi_exposed_wait_after_sp_drain_ticks"], 50
        )
        self.assertEqual(overlap.values["wall_ticks"], 750)
        self.assertNotIn("pi_issue_to_observed_completion_ticks", overlap.values)
        self.assertNotIn("sp_observed_ticks", overlap.values)

        pi_only = normalize_telemetry_line(
            "PI_SP_CONTENTION,mode=pi_only,pi_bytes=4096,rsp_repeats=8,"
            "sp_bytes=2048,sample=0,pi_ticks=300,wall_ticks=300",
            source_kind="physical",
        )
        self.assertEqual(
            pi_only.values["pi_issue_to_observed_completion_ticks"], 300
        )
        self.assertNotIn("sp_bytes", pi_only.values)

        sp_only = normalize_telemetry_line(
            "PI_SP_CONTENTION,mode=sp_dma_only,pi_bytes=4096,rsp_repeats=8,"
            "sp_bytes=2048,sample=0,sp_ticks=200,wall_ticks=200",
            source_kind="physical",
        )
        self.assertEqual(sp_only.values["sp_observed_ticks"], 200)
        self.assertNotIn("pi_bytes_issued", sp_only.values)

    def test_cpu_pi_contention_is_normalized_and_ingested(self):
        mixed_line = (
            "CPU_PI_CONTENTION,mode=cpu_plus_pi,level=1,"
            "cpu_feature_kind=bytes_rw,cpu_feature_value=3104,"
            "pi_bytes=221184,sample=2,cpu_ticks=1200,pi_ticks=900000,"
            "pi_tail_wait_ticks=898800,wall_ticks=900000,"
            "signature=12345678,guard_ok=1"
        )
        mixed = normalize_telemetry_line(mixed_line, source_kind="physical")
        self.assertEqual(mixed.values["cpu_feature_value_configured"], 3104)
        self.assertEqual(mixed.values["pi_transfer_bytes_configured"], 221184)
        self.assertEqual(mixed.values["pi_bytes_issued"], 221184)
        self.assertEqual(mixed.values["cpu_compute_observed_ticks"], 1200)
        self.assertEqual(
            mixed.values["pi_issue_to_observed_completion_ticks"], 900000
        )
        self.assertEqual(mixed.values["pi_exposed_wait_after_cpu_ticks"], 898800)
        self.assertEqual(mixed.values["wall_ticks"], 900000)

        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        records = ingest_telemetry_text(
            "T64BENCH,START,ticks_per_sec=46875000\n" + mixed_line + "\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["tag"], "CPU_PI_CONTENTION")
        self.assertEqual(
            records[0]["measurements"]["cpu_compute_observed_ticks"], 1200
        )
        self.assertEqual(
            records[0]["measurements"]["pi_issue_to_observed_completion_ticks"],
            900000,
        )

    def test_rdram_contention_is_ingested(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        records = ingest_telemetry_text(
            "\n".join([
                "T64BENCH,START,ticks_per_sec=46875000",
                "RDRAM_CONTENTION,mode=sp_dma_only,sample=0,sp_bytes=16384,"
                "sp_ticks=100,wall_ticks=100",
            ]) + "\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["tag"], "RDRAM_CONTENTION")
        self.assertEqual(records[0]["measurements"]["sp_bytes"], 16384)
        self.assertEqual(records[0]["measurements"]["sp_observed_ticks"], 100)

    def test_resource_calibration_records_are_ingested(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        records = ingest_telemetry_text(
            "\n".join([
                "T64BENCH,START,ticks_per_sec=46875000",
                "SP_DMA,direction=rdram_to_dmem,bytes=1024,sample=0,sp_ticks=40",
                "RSP_COMPUTE,kernel=q16_matvec,vectors=64,repeats=32,macs=32768,"
                "sample=0,rsp_ticks=800",
            ]) + "\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        self.assertEqual([record["tag"] for record in records], ["SP_DMA", "RSP_COMPUTE"])
        self.assertEqual(records[0]["measurements"]["sp_bytes"], 1024)
        self.assertEqual(records[0]["measurements"]["sp_observed_ticks"], 40)
        self.assertEqual(
            records[1]["measurements"]["rsp_submit_to_observed_drain_ticks"], 800
        )

    def test_decoder_fine_and_split_tags_are_ingested(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        records = ingest_telemetry_text(
            "\n".join([
                "T64BENCH,START,ticks_per_sec=46875000",
                "T64BENCH,SMOL_PREFILL_HEAD,head_ticks=11",
                "T64BENCH,SMOL_STEP_SPLIT,n=1,fwd=12,head=3",
                "T64BENCH,FINE_EPI,n=1,inval=1,dots=2,meta=3,fma=4,store=5",
                "T64BENCH,FINE_MAMBA,n=1,prep=6,scan=7,gate=8",
                "T64BENCH,FINE_ATTN,n=1,rope=9,dots=10,softmax=11,reduce=12",
                "T64BENCH,FINE_PI,n=1,wait=13,dma_raw=14",
                "T64BENCH,PI_ROOFLINE_STEP,n=1,desc_issued=1,bytes_issued=64,"
                "desc_completed=1,bytes_completed=64,desc_consumed=1,"
                "bytes_consumed=64,desc_discarded=0,bytes_discarded=0,"
                "resets=0,idle_ticks=2,dma_ticks=14",
            ]) + "\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
        )
        self.assertEqual(len(records), 7)
        self.assertEqual(records[0]["measurements"]["reported_head_ticks"], 11)
        self.assertEqual(records[1]["measurements"]["reported_forward_ticks"], 12)
        self.assertEqual(records[2]["measurements"]["reported_epi_fma_ticks"], 4)
        self.assertEqual(records[3]["measurements"]["reported_mamba_scan_ticks"], 7)
        self.assertEqual(
            records[4]["measurements"]["reported_attention_softmax_ticks"], 11
        )
        self.assertEqual(records[5]["measurements"]["pi_exposed_wait_ticks"], 13)
        self.assertEqual(
            records[5]["measurements"]["pi_dma_init_to_irq_sum_ticks"], 14
        )
        self.assertEqual(records[6]["measurements"]["pi_bytes_issued"], 64)


class EvidenceIngestionTests(unittest.TestCase):
    def test_ingest_preserves_timing_semantics_and_physical_profile(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        text = "\n".join([
            "T64BENCH,START,ticks_per_sec=46875000",
            "T64BENCH,SMOL_STEP,n=10,total_ticks=5000,dma_ticks=100,"
            "rsp_ticks=250,epilogue_ticks=200,rom_bytes=1000",
            "PI_FIELDS,pattern,traffic,block_bytes,sample,target_bytes,actual_bytes,"
            "requests,sum_issue_to_observed_done_ticks,wall_ticks,exposed_ticks,"
            "rsp_submit_to_drain_ticks,pi_service_rate_valid,"
            "pi_service_rate_MB_s_milli,wall_rate_MB_s_milli,observed_min,"
            "observed_median,observed_p95,observed_max,final_min,final_median,"
            "final_p95,final_max,checksum_fnv1a32",
            "PI_BLOCK,sequential,idle_vi,4096,0,1000,1000,1,400,500,50,300,1,0,0,"
            "0,0,0,0,0,0,0,0,deadbeef",
            "LAYER_ARCHETYPE,name=gated_ffn_i4,streamed_bytes=800,"
            "pi_lower_ticks=600,pi_upper_ticks=650,rsp_ticks=700,"
            "cpu_epilogue_ticks=300,wall_ticks=1200,overlap_mode=serial_baseline",
            "PI_FRONTIER,index=1,lat=5,pwd=12,pgs=15,rls=2,bytes=1400800,"
            "service_min_ticks=8633723,service_max_ticks=8633784",
        ]) + "\n"
        candidate_id = stable_id("candidate", "fixture", 1)
        records = ingest_telemetry_text(
            text,
            profile=profile,
            source_kind="physical",
            capture_state="partial",
            lineage={"candidate_id": candidate_id},
        )
        smol = records[0]
        self.assertEqual(smol["source_kind"], "physical")
        self.assertEqual(smol["clock_domain"], "physical_console_cp0_count")
        self.assertEqual(smol["measurements"]["wall_ticks"], 5000)
        self.assertEqual(smol["measurements"]["pi_bytes_issued"], 1000)
        self.assertEqual(smol["measurements"]["pi_exposed_wait_ticks"], 100)
        self.assertEqual(
            smol["measurements"]["rsp_submit_to_observed_drain_ticks"], 250
        )
        self.assertEqual(smol["measurements"]["cpu_epilogue_ticks"], 200)
        self.assertNotIn("component_sum_ticks", smol["measurements"])
        self.assertEqual(smol["candidate_id"], candidate_id)
        self.assertEqual(smol["capture_provenance"]["capture_state"], "partial")
        self.assertEqual(
            smol["hardware_profile_id"],
            profile["hardware_profile"]["hardware_profile_id"],
        )

        pi_block, layer, frontier = records[1:]
        self.assertEqual(pi_block["measurements"]["pi_exposed_wait_ticks"], 50)
        self.assertEqual(
            pi_block["measurements"]["pi_issue_to_observed_completion_ticks"],
            400,
        )
        self.assertEqual(layer["measurements"]["wall_ticks"], 1200)
        self.assertEqual(
            layer["measurements"]["pi_issue_to_observed_completion_lower_ticks"],
            600,
        )
        self.assertEqual(
            layer["measurements"]["pi_issue_to_observed_completion_upper_ticks"],
            650,
        )
        self.assertEqual(layer["raw_fields"]["overlap_mode"], "serial_baseline")
        self.assertEqual(
            frontier["hardware_profile_dimensions"]["pi_register_overrides"],
            {"lat": 5, "pwd": 12, "pgs": 15, "rls": 2},
        )
        self.assertNotEqual(
            frontier["hardware_profile_id"],
            profile["hardware_profile"]["hardware_profile_id"],
        )
        self.assertEqual(records[0]["run_id"], records[-1]["run_id"])

    def test_candidate_id_ignores_observed_timing_values(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        first, second = ingest_telemetry_text(
            "\n".join([
                "LAYER_ARCHETYPE,name=looped_depth_i4,mode=resident_once,"
                "hidden=512,loops=4,issued_bytes=131072,wall_ticks=100,"
                "scope=real_pi_real_rsp_recurrent_activation,status=passed",
                "LAYER_ARCHETYPE,name=looped_depth_i4,mode=resident_once,"
                "hidden=512,loops=4,issued_bytes=131072,wall_ticks=125,"
                "scope=real_pi_real_rsp_recurrent_activation,status=passed",
            ]) + "\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
        )
        self.assertEqual(first["candidate_id"], second["candidate_id"])

    def test_bundle_state_cannot_promote_a_partial_checkpoint(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "profile.json").write_text(json.dumps(profile))
            (root / "telemetry.txt").write_text(
                "T64BENCH,START,ticks_per_sec=46875000\n"
                "T64BENCH,SMOL_STEP,n=1,total_ticks=10\n"
            )
            (root / "metadata.json").write_text("{}")
            (root / "extractor.txt").write_text(
                "validated T64HW02 partial checkpoint (RUN!)\n"
            )
            with self.assertRaisesRegex(ValueError, "conflicts with validated"):
                ingest_capture_bundle(
                    root / "telemetry.txt",
                    root / "profile.json",
                    source_kind="physical",
                    capture_state="complete",
                    output_path=root / "measurements.jsonl",
                    metadata_path=root / "metadata.json",
                )

    def test_lineage_ids_are_validated_and_carried(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        lineage = {
            "model_revision_id": stable_id("model_revision", "falcon-rev-a"),
            "layout_id": stable_id("layout", "gate-projection-int4"),
            "candidate_id": stable_id("candidate", "projection-map", 1),
            "mapping_id": stable_id("mapping", "projection-map", 1),
            "plan_node_id": stable_id("plan_node", "projection-map", "pi-0"),
        }
        record = ingest_telemetry_text(
            "T64BENCH,SMOL_STEP,n=1,total_ticks=10\n",
            profile=profile,
            source_kind="physical",
            capture_state="complete",
            ticks_per_second=46_875_000,
            lineage=lineage,
        )[0]
        for name, value in lineage.items():
            self.assertEqual(record[name], value)
        with self.assertRaisesRegex(ValueError, "stable ID string"):
            ingest_telemetry_text(
                "T64BENCH,SMOL_STEP,n=1,total_ticks=10\n",
                profile=profile,
                source_kind="physical",
                capture_state="complete",
                ticks_per_second=46_875_000,
                lineage={"model_revision_id": 42},
            )

    def test_record_conforms_to_json_schema_when_jsonschema_is_available(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is an optional Phase-1 dependency")
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        record = ingest_telemetry_text(
            "T64BENCH,SMOL_STEP,n=1,total_ticks=10,dma_ticks=2,rom_bytes=16\n",
            profile=profile,
            source_kind="physical",
            capture_state="partial",
            ticks_per_second=46_875_000,
        )[0]
        schema = load_json(ROOT / "codesign/schemas/measurement_record.schema.json")
        jsonschema.validate(record, schema)

    def test_ingest_rejects_ares_data_with_physical_profile(self):
        profile = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        with self.assertRaisesRegex(ValueError, "cannot use a 'physical'"):
            ingest_telemetry_text(
                "T64BENCH,SMOL_STEP,n=1,total_ticks=1\n",
                profile=profile,
                source_kind="ares",
                capture_state="complete",
                ticks_per_second=46_875_000,
            )


if __name__ == "__main__":
    unittest.main()
