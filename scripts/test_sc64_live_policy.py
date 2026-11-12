#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import unittest

MODULE = Path(__file__).with_name("sc64_live.py")
SPEC = importlib.util.spec_from_file_location("sc64_live", MODULE)
assert SPEC and SPEC.loader
SC64 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SC64)


class DebugProgressTests(unittest.TestCase):
    def test_debug_progress_sequence(self):
        self.assertEqual(
            SC64.debug_progress_sequence("T64WATCH,HEARTBEAT,seq=42\n"), 42
        )

    def test_unrelated_debug_line_is_ignored(self):
        self.assertIsNone(
            SC64.debug_progress_sequence("T64BENCH,SC64_AUX_INIT,ready=1\n")
        )


class ProgressPacketTests(unittest.TestCase):
    def test_progress_packet_sequence(self):
        self.assertEqual(
            SC64.aux_progress_sequence(SC64.AUX_PROGRESS_BASE | 0x321), 0x321
        )

    def test_non_progress_aux_values_are_ignored(self):
        self.assertIsNone(SC64.aux_progress_sequence(SC64.AUX_PING))
        self.assertIsNone(SC64.aux_progress_sequence(SC64.AUX_REBOOT))
        self.assertIsNone(SC64.aux_progress_sequence(SC64.AUX_PROGRESS_DONE))
        self.assertIsNone(SC64.aux_progress_sequence(SC64.AUX_PROGRESS_INCOMPLETE))
        self.assertIsNone(SC64.aux_progress_sequence(0x54364152))


class CountCalibrationTests(unittest.TestCase):
    def test_unwrap_u32_count_wrap(self):
        values = [0xFFFFFF00, 0x00000020, 0x00000100]
        self.assertEqual(
            SC64._unwrap_u32_counts(values),
            [0xFFFFFF00, 0x100000020, 0x100000100],
        )

    def test_fit_exact_synthetic_rate(self):
        rate = 46_875_000
        base_count = 0xF0000000
        base_ns = 1_000_000_000_000
        samples = []
        for i in range(5):
            midpoint = base_ns + i * 2_000_000_000
            rtt = 2_000_000
            count = (base_count + i * rate * 2) & 0xFFFFFFFF
            samples.append({
                "count": count,
                "host_start_ns": midpoint - rtt // 2,
                "host_end_ns": midpoint + rtt // 2,
            })
        fit = SC64.fit_count_calibration(samples)
        self.assertAlmostEqual(fit["ticks_per_second_estimate"], rate, places=5)
        self.assertLess(
            fit["ticks_per_second_lower_bound"], rate
        )
        self.assertGreater(
            fit["ticks_per_second_upper_bound"], rate
        )

    def test_fit_quality_accepts_long_low_rtt_exact_rate(self):
        rate = 46_875_000
        base_ns = 5_000_000_000_000
        samples = []
        for i in range(9):
            midpoint = base_ns + i * 2_500_000_000
            rtt = 2_000_000
            samples.append({
                "count": (1000 + i * rate * 5 // 2) & 0xFFFFFFFF,
                "host_start_ns": midpoint - rtt // 2,
                "host_end_ns": midpoint + rtt // 2,
            })
        fit = SC64.fit_count_calibration(samples)
        self.assertTrue(fit["accepted_for_seconds_conversion"])
        self.assertEqual(fit["quality_reasons"], [])
        self.assertAlmostEqual(fit["estimate_ppm_from_nominal"], 0.0, places=4)

    def test_fit_quality_rejects_short_noisy_interval(self):
        samples = [
            {"count": 1000, "host_start_ns": 0, "host_end_ns": 60_000_000},
            {
                "count": 1_000_000,
                "host_start_ns": 400_000_000,
                "host_end_ns": 480_000_000,
            },
            {
                "count": 2_000_000,
                "host_start_ns": 900_000_000,
                "host_end_ns": 970_000_000,
            },
        ]
        fit = SC64.fit_count_calibration(samples)
        self.assertFalse(fit["accepted_for_seconds_conversion"])
        self.assertIn("host_span_under_5s", fit["quality_reasons"])
        self.assertIn("aux_rtt_over_50ms", fit["quality_reasons"])

    def test_identity_from_schema19_telemetry(self):
        import tempfile
        payload = (
            "META,hardware_profile_capture=runtime_registers_v2,"
            "dom1_lat=5,dom1_pwd=7,dom1_pgs=15,dom1_rls=1,"
            "ri_mode=0x0e,ri_config=0x40,ri_select=0x14,"
            "ri_refresh=0x007f3634,ri_latency=0x0f,"
            "cp0_prid=0x00000b10,cp1_fcr0=0x00000a00,"
            "count_clock_domain=cp0_count,"
            "count_rate_source=nominal_unverified,"
            "count_nominal_ticks_per_second=46875000,"
            "count_calibration_id=none\n"
            "META,schema=19,kind=count_calibration_control,"
            "ticks_per_sec=46875000\n"
            "STATUS,count_calibration_control,ready\n"
            "T64BENCH,COUNT_CALIBRATION_CONTROL_DONE,1\n"
        )
        with tempfile.NamedTemporaryFile("w", delete=False) as stream:
            stream.write(payload)
            path = stream.name
        self.addCleanup(Path(path).unlink, missing_ok=True)
        identity = SC64.count_calibration_identity_from_telemetry(path)
        self.assertEqual(identity["cp0_prid"], 0xB10)
        self.assertEqual(identity["cp1_fcr0"], 0xA00)
        self.assertEqual(
            identity["pi_registers"],
            {"lat": 5, "pwd": 7, "pgs": 15, "rls": 1},
        )
        self.assertEqual(identity["rdram_registers"]["refresh"], 0x007F3634)
        self.assertRegex(
            identity["identity_telemetry_sha256"], r"^[0-9a-f]{64}$"
        )

    def test_calibration_id_changes_with_hardware_identity(self):
        samples = [
            {"count": 100, "host_start_ns": 0, "host_end_ns": 1_000_000},
            {
                "count": 46_875_100,
                "host_start_ns": 999_500_000,
                "host_end_ns": 1_000_500_000,
            },
            {
                "count": 93_750_100,
                "host_start_ns": 1_999_500_000,
                "host_end_ns": 2_000_500_000,
            },
        ]
        a = SC64.count_calibration_artifact(
            samples,
            serial_device="/dev/test",
            hardware_identity={"cp0_prid": 0xB10},
        )
        b = SC64.count_calibration_artifact(
            samples,
            serial_device="/dev/test",
            hardware_identity={"cp0_prid": 0xB11},
        )
        self.assertNotEqual(a["count_calibration_id"], b["count_calibration_id"])

    def test_artifact_id_is_stable(self):
        samples = [
            {"count": 100, "host_start_ns": 0, "host_end_ns": 1_000_000},
            {
                "count": 46_875_100,
                "host_start_ns": 999_500_000,
                "host_end_ns": 1_000_500_000,
            },
            {
                "count": 93_750_100,
                "host_start_ns": 1_999_500_000,
                "host_end_ns": 2_000_500_000,
            },
        ]
        a = SC64.count_calibration_artifact(samples, serial_device="/dev/test")
        b = SC64.count_calibration_artifact(samples, serial_device="/dev/test")
        self.assertEqual(a["count_calibration_id"], b["count_calibration_id"])
        c = SC64.count_calibration_artifact(samples, serial_device="/dev/other")
        self.assertEqual(a["count_calibration_id"], c["count_calibration_id"])
        self.assertRegex(
            a["count_calibration_id"],
            r"^t64:count_calibration:v1:[0-9a-f]{24}$",
        )


class RecoveryPolicyTests(unittest.TestCase):
    def classify(self, usb, aux, last):
        return SC64.recovery_recommendation(usb, aux, last)[0]

    def test_healthy_aux_prefers_warm_relaunch(self):
        self.assertEqual(
            self.classify(True, True, "none"), "warm-relaunch-available"
        )

    def test_dead_guest_with_live_sc64_requires_physical_reset(self):
        self.assertEqual(
            self.classify(True, False, "none"), "physical-reset-required"
        )

    def test_failed_physical_reset_escalates_to_power_cycle(self):
        self.assertEqual(
            self.classify(True, False, "physical-reset"), "power-cycle-required"
        )

    def test_failed_power_cycle_stops_reset_loop(self):
        self.assertEqual(
            self.classify(True, False, "power-cycle"),
            "hardware-diagnostic-required",
        )

    def test_missing_usb_is_ambiguous_before_power_cycle(self):
        self.assertEqual(
            self.classify(False, None, "physical-reset"),
            "check-usb-or-power-cycle",
        )

    def test_missing_usb_after_power_cycle_requires_link_diagnostics(self):
        self.assertEqual(
            self.classify(False, None, "power-cycle"),
            "hardware-link-diagnostic-required",
        )



    def test_guard_never_blocks_on_upstream_script_failure(self):
        SC64.repin()
        import subprocess
        from unittest import mock
        fake_cp = subprocess.CompletedProcess(
            ["zsh", "guard.sh"], 1, stdout="error: local branch test has no lease\n", stderr=""
        )
        with mock.patch("subprocess.run") as mock_run:
            def fake_run(cmd, *args, **kwargs):
                if "git" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef\n", stderr="")
                return fake_cp
            mock_run.side_effect = fake_run
            # Must not raise under any circumstances
            SC64.guard()
            self.assertIsNotNone(SC64._PIN)
            self.assertEqual(SC64._PIN["guard"], "error: local branch test has no lease")


if __name__ == "__main__":
    unittest.main()
