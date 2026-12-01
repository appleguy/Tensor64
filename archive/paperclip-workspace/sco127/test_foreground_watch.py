#!/usr/bin/env python3
"""Tests for foreground_watch.py. The transport test runs the real sampler on this Mac through an inert
ssh stand-in; it reads LaunchServices only."""
import json
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import foreground_watch as watch  # noqa: E402
from test_seat_isolation_check import FAKE_SSH  # noqa: E402


class VerdictTests(unittest.TestCase):
    def test_dedicated_browser_in_front_fails(self):
        summary = {"samples": 10, "transitions": [{"t": 0, "front": {"bundle_id": "com.apple.finder"}},
                                                  {"t": 3, "front": {"bundle_id": "com.google.Chrome.beta"}}],
                   "front_bundle_ids_seen": ["com.apple.finder", "com.google.Chrome.beta"]}
        v = watch.verdict(summary, "com.google.Chrome.beta")
        self.assertFalse(v["dedicated_bundle_id_never_frontmost"])
        self.assertFalse(v["front_application_did_not_change"])
        self.assertEqual(v["front_changes"], 1)

    def test_a_person_switching_apps_is_not_a_pass(self):
        summary = {"samples": 10, "transitions": [{"t": 0}, {"t": 2}, {"t": 5}], "front_bundle_ids_seen": ["a", "b", "c"]}
        v = watch.verdict(summary, "com.google.Chrome.beta")
        self.assertTrue(v["dedicated_bundle_id_never_frontmost"])
        self.assertFalse(v["front_application_did_not_change"])

    def test_no_samples_is_not_a_pass(self):
        v = watch.verdict({"samples": 0, "transitions": [], "front_bundle_ids_seen": []}, "x")
        self.assertFalse(v["dedicated_bundle_id_never_frontmost"])
        self.assertFalse(v["front_application_did_not_change"])

    def test_steady_front_application_passes(self):
        summary = {"samples": 8, "transitions": [{"t": 0, "front": {"bundle_id": "com.apple.finder"}}],
                   "front_bundle_ids_seen": ["com.apple.finder"]}
        v = watch.verdict(summary, "com.google.Chrome.beta")
        self.assertTrue(v["dedicated_bundle_id_never_frontmost"] and v["front_application_did_not_change"])


class SamplerTests(unittest.TestCase):
    def test_the_real_sampler_runs_through_the_inert_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            ssh = os.path.join(tmp, "fake-ssh")
            with open(ssh, "w") as fh:
                fh.write(FAKE_SSH)
            os.chmod(ssh, os.stat(ssh).st_mode | stat.S_IXUSR)
            out = watch.probe.run_remote("fake-host", {"seconds": 2, "interval": 0.5}, watch.REMOTE_SCRIPT, ssh=ssh)
            summary = json.loads(out)
            self.assertGreaterEqual(summary["samples"], 2)
            self.assertIn("transitions", summary)
            self.assertNotIn("window", json.dumps(summary).lower())


if __name__ == "__main__":
    unittest.main()
