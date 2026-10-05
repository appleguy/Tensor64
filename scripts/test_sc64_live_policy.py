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


if __name__ == "__main__":
    unittest.main()
