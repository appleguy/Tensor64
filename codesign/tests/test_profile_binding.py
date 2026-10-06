import copy
import json
from pathlib import Path
import unittest

from tensor64_codesign.evidence import ingest_telemetry_text
from tensor64_codesign.manifests import load_json
from tensor64_codesign.profile_binding import (
    ProfileBindingError,
    bind_resource_manifest,
)


ROOT = Path(__file__).resolve().parents[2]


class ProfileBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = load_json(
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
            "T64BENCH,COST_PRIMITIVE,event_kind=PI_SLAB_FETCH,"
            "feature_kind=bytes,feature_value=2048,duration_lower_ticks=120,"
            "duration_upper_ticks=125,duration_semantics=pi_issue_to_observed_completion,"
            "raw_start_counter=200,raw_issue_counter=205,raw_end_counter=325,sample=0\n"
        )
        cls.records = ingest_telemetry_text(
            telemetry,
            profile=cls.template,
            source_kind="physical",
            capture_state="complete",
        )
        cls.run_id = cls.records[0]["run_id"]

    def test_binds_exact_complete_physical_run_and_preserves_resources(self):
        original = copy.deepcopy(self.template)
        bound = bind_resource_manifest(
            self.template, self.records, run_id=self.run_id
        )
        hardware = bound["hardware_profile"]
        capture = hardware["provenance"]["capture"]
        self.assertEqual(hardware["hardware_profile_id"], self.records[0]["hardware_profile_id"])
        self.assertEqual(hardware["provenance"]["status"], "runtime_captured")
        self.assertEqual(hardware["pi_profile"]["registers"], {
            "lat": 5, "pwd": 7, "pgs": 15, "rls": 1
        })
        self.assertEqual(hardware["rdram_profile"]["registers"], {
            "mode": 14, "config": 64, "select": 20,
            "refresh": 8336948, "latency": 15
        })
        self.assertEqual(capture["run_id"], self.run_id)
        self.assertEqual(capture["record_count"], 2)
        self.assertEqual(capture["count_clock_provenance"]["rate_source"], "nominal_unverified")
        self.assertEqual(bound["resources"], self.template["resources"])
        self.assertEqual(self.template, original)
        self.assertNotIn("timing", json.dumps(bound).lower())

    def test_rejects_partial_capture(self):
        records = copy.deepcopy(self.records)
        records[0]["capture_provenance"]["capture_state"] = "partial"
        with self.assertRaisesRegex(ProfileBindingError, "non-complete"):
            bind_resource_manifest(self.template, records, run_id=self.run_id)

    def test_rejects_profile_identity_tampering(self):
        records = copy.deepcopy(self.records)
        records[0]["hardware_profile_id"] = "t64:hardware_profile:v1:" + "0" * 24
        with self.assertRaisesRegex(ProfileBindingError, "identity verification"):
            bind_resource_manifest(self.template, records, run_id=self.run_id)

    def test_rejects_a_mixed_profile_within_one_run(self):
        records = copy.deepcopy(self.records)
        records[1]["raw_fields"]["dom1_pwd"] = "8"
        with self.assertRaisesRegex(ProfileBindingError, "identity verification"):
            bind_resource_manifest(self.template, records, run_id=self.run_id)

    def test_rejects_wrong_source_kind(self):
        records = copy.deepcopy(self.records)
        records[0]["source_kind"] = "ares"
        with self.assertRaisesRegex(ProfileBindingError, "not physical"):
            bind_resource_manifest(self.template, records, run_id=self.run_id)


if __name__ == "__main__":
    unittest.main()
