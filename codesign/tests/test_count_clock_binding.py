from __future__ import annotations

import copy
from pathlib import Path
import unittest

from tensor64_codesign.count_clock_binding import (
    CountClockBindingError,
    bind_count_clock,
    ticks_to_seconds,
)
from tensor64_codesign.evidence import ingest_telemetry_text
from tensor64_codesign.manifests import load_json
from tensor64_codesign.profile_binding import bind_resource_manifest


ROOT = Path(__file__).resolve().parents[2]


class CountClockBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        template = load_json(
            ROOT / "codesign/configs/hardware/physical-safe-template.json"
        )
        telemetry = (
            "META,schema=17,ticks_per_sec=46875000,"
            "hardware_profile_capture=runtime_registers_v2,"
            "dom1_lat=5,dom1_pwd=7,dom1_pgs=15,dom1_rls=1,"
            "ri_mode=14,ri_config=64,ri_select=20,ri_refresh=8336948,"
            "ri_latency=15,cp0_prid=0x00000b10,cp1_fcr0=0x00000a00,"
            "count_clock_domain=cp0_count,count_rate_source=nominal_unverified,"
            "count_nominal_ticks_per_second=46875000,count_calibration_id=none\n"
            "T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH,"
            "feature_kind=bytes,feature_value=1024,duration_lower_ticks=90,"
            "duration_upper_ticks=95,duration_semantics=pi_issue_to_observed_completion,"
            "raw_start_counter=100,raw_issue_counter=105,raw_end_counter=195,sample=0\n"
        )
        records = ingest_telemetry_text(
            telemetry,
            profile=template,
            source_kind="physical",
            capture_state="complete",
        )
        cls.bound = bind_resource_manifest(
            template, records, run_id=records[0]["run_id"]
        )

    def calibration(self):
        return {
            "schema": "tensor64.count_calibration.v1",
            "guest_clock": "cp0_count",
            "count_calibration_id": "t64:count_calibration:v1:" + "1" * 24,
            "fit": {
                "accepted_for_seconds_conversion": True,
                "ticks_per_second_estimate": 46_874_900.0,
                "ticks_per_second_lower_bound": 46_874_800.0,
                "ticks_per_second_upper_bound": 46_875_000.0,
            },
            "hardware_identity": {
                "cp0_prid": 0xB10,
                "cp1_fcr0": 0xA00,
                "pi_registers": {"lat": 5, "pwd": 7, "pgs": 15, "rls": 1},
                "rdram_registers": {
                    "mode": 14, "config": 64, "select": 20,
                    "refresh": 8336948, "latency": 15,
                },
                "nominal_ticks_per_second": 46875000,
                "identity_telemetry_sha256": "a" * 64,
            },
        }

    def test_binds_accepted_matching_calibration(self):
        binding = bind_count_clock(self.bound, self.calibration())
        self.assertEqual(binding["rate_source"], "external_calibrated")
        self.assertEqual(
            binding["hardware_profile_id"],
            self.bound["hardware_profile"]["hardware_profile_id"],
        )
        self.assertRegex(
            binding["count_clock_binding_id"],
            r"^t64:count_clock_binding:v1:[0-9a-f]{24}$",
        )
        self.assertAlmostEqual(
            ticks_to_seconds(46_874_900, binding), 1.0, places=12
        )

    def test_rejects_cpu_identity_mismatch(self):
        calibration = self.calibration()
        calibration["hardware_identity"]["cp0_prid"] = 0xB11
        with self.assertRaisesRegex(CountClockBindingError, "CPU identity"):
            bind_count_clock(self.bound, calibration)

    def test_rejects_pi_profile_mismatch(self):
        calibration = self.calibration()
        calibration["hardware_identity"]["pi_registers"]["pwd"] = 8
        with self.assertRaisesRegex(CountClockBindingError, "PI registers"):
            bind_count_clock(self.bound, calibration)

    def test_accepts_dynamic_ri_refresh_bank_bit_difference(self):
        calibration = self.calibration()
        calibration["hardware_identity"]["rdram_registers"]["refresh"] ^= 1 << 16
        binding = bind_count_clock(self.bound, calibration)
        self.assertEqual(
            binding["rdram_identity_normalization"]["ri_refresh_dynamic_mask"],
            1 << 16,
        )

    def test_rejects_non_dynamic_ri_refresh_difference(self):
        calibration = self.calibration()
        calibration["hardware_identity"]["rdram_registers"]["refresh"] ^= 1 << 17
        with self.assertRaisesRegex(CountClockBindingError, "RDRAM registers"):
            bind_count_clock(self.bound, calibration)

    def test_rejects_failed_quality_gate(self):
        calibration = self.calibration()
        calibration["fit"]["accepted_for_seconds_conversion"] = False
        with self.assertRaisesRegex(CountClockBindingError, "quality gate"):
            bind_count_clock(self.bound, calibration)

    def test_does_not_mutate_bound_resource_manifest(self):
        original = copy.deepcopy(self.bound)
        bind_count_clock(self.bound, self.calibration())
        self.assertEqual(self.bound, original)


if __name__ == "__main__":
    unittest.main()
