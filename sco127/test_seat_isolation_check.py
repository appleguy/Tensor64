#!/usr/bin/env python3
"""Tests for seat_isolation_check.py. No network, no ssh, no browser: the transport tests use an inert
local stand-in for ssh that joins its remaining arguments with spaces and hands them to /bin/sh, exactly
as ssh does for the remote login shell."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seat_isolation_check as probe  # noqa: E402

CFG = {"app_path": "/Users/scott/openrig-m2-web/browser/Google Chrome Beta.app", "app_name": "Google Chrome Beta",
       "bundle_id": "com.google.Chrome.beta", "user_data_dir": "/Users/scott/Library/Application Support/Google/Chrome Beta"}
SHA = "a" * 64

FAKE_SSH = r'''#!/usr/bin/env python3
import json, os, subprocess, sys
args = sys.argv[1:]
i = 0
while i < len(args) and args[i] == "-o":
    i += 2
rest = args[i + 1:]  # args[i] is the host
if os.environ.get("FAKE_SSH_LOG"):
    with open(os.environ["FAKE_SSH_LOG"], "a") as fh:
        fh.write(json.dumps(rest) + "\n")
# ssh joins what is left with single spaces and gives it to the remote login shell
sys.exit(subprocess.run(["/bin/sh", "-c", " ".join(rest)], stdin=sys.stdin).returncode)
'''


def good_remote():
    return {
        "app_exists": True, "app_realpath": CFG["app_path"], "shared_app_realpath": "/Applications/Google Chrome.app",
        "codesign_ok": True, "team_identifier": probe.GOOGLE_TEAM, "bundle_id": CFG["bundle_id"],
        "profile_dir_exists": True, "profile_is_shared_directory": False, "profile_inside_shared_directory": False,
        "shared_chrome": [{"pid": "71841", "started": "x"}],
        "dedicated_running": [{"pid": "9001", "started": "x", "user_data_dir_arg": None, "lsof_ok": True,
                               "files_open_in_configured_profile": 12, "files_open_in_shared_profile": 0}],
        "lsappinfo_ok": True, "pids_for_dedicated_bundle_id": ["9001"], "pids_for_shared_bundle_id": ["71841"],
    }


def good_evidence():
    return {"config_sha256": SHA, "bundle_id": CFG["bundle_id"], "control_isolation": "proven",
            "authenticated": "verified", "browser_access_host": "verified", "picker": "verified"}


class EvaluateTests(unittest.TestCase):
    def test_everything_true_and_observed_is_ready(self):
        report = probe.evaluate(CFG, good_remote(), good_evidence(), SHA)
        self.assertTrue(report["states"]["inventory_ok"], report["inventory_checks"])
        self.assertTrue(report["states"]["runtime_ready"], report["runtime_checks"])
        self.assertTrue(report["ready"])

    def test_no_dedicated_process_is_not_ready_the_board_reproduction(self):
        remote = good_remote()
        remote["dedicated_running"] = []
        remote["pids_for_dedicated_bundle_id"] = []
        report = probe.evaluate(CFG, remote, good_evidence(), SHA)
        self.assertTrue(report["states"]["inventory_ok"])  # an installed, signed copy is only inventory
        self.assertFalse(report["states"]["runtime_ready"])
        self.assertFalse(report["ready"])
        self.assertFalse(report["runtime_checks"]["dedicated_process_is_running"])

    def test_profile_not_proven_is_not_accepted(self):
        for mutate in (lambda p: p.update(lsof_ok=False),
                       lambda p: p.update(files_open_in_configured_profile=0),
                       lambda p: p.update(files_open_in_configured_profile=None),
                       lambda p: p.update(files_open_in_shared_profile=None),
                       lambda p: p.update(files_open_in_shared_profile=3),
                       lambda p: p.update(user_data_dir_arg="/Users/scott/Library/Application Support/Google/Chrome")):
            remote = good_remote()
            mutate(remote["dedicated_running"][0])
            report = probe.evaluate(CFG, remote, good_evidence(), SHA)
            self.assertFalse(report["states"]["runtime_ready"], remote["dedicated_running"][0])
            self.assertFalse(report["ready"])

    def test_dedicated_pid_equal_to_a_shared_pid_is_rejected(self):
        remote = good_remote()
        remote["shared_chrome"] = [{"pid": "9001", "started": "x"}]
        self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["runtime_ready"])

    def test_bundle_id_must_resolve_to_the_dedicated_process(self):
        for resolved in ([], ["71841"], ["9001", "71841"]):
            remote = good_remote()
            remote["pids_for_dedicated_bundle_id"] = resolved
            self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["runtime_ready"], resolved)
        remote = good_remote()
        remote["pids_for_shared_bundle_id"] = ["9001"]
        self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["runtime_ready"])

    def test_none_never_counts_as_success(self):
        for key in ("app_exists", "codesign_ok", "profile_is_shared_directory", "profile_inside_shared_directory"):
            remote = good_remote()
            remote[key] = None
            self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["inventory_ok"], key)
        remote = good_remote()
        remote["lsappinfo_ok"] = None
        self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["runtime_ready"])

    def test_shared_directory_or_app_is_rejected(self):
        remote = good_remote()
        remote["profile_is_shared_directory"] = True
        self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["inventory_ok"])
        remote = good_remote()
        remote["profile_inside_shared_directory"] = True
        self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["inventory_ok"])
        remote = good_remote()
        remote["app_realpath"] = remote["shared_app_realpath"]
        self.assertFalse(probe.evaluate(CFG, remote, good_evidence(), SHA)["states"]["inventory_ok"])

    def test_states_this_script_cannot_observe_stay_unchecked_without_evidence(self):
        report = probe.evaluate(CFG, good_remote(), None, SHA)
        self.assertTrue(report["states"]["inventory_ok"] and report["states"]["runtime_ready"])
        self.assertEqual(report["states"]["control_isolation"], "unproven")
        for key in ("authenticated", "browser_access_host", "picker"):
            self.assertEqual(report["states"][key], "not_checked")
        self.assertFalse(report["ready"])

    def test_each_observed_state_is_required_separately(self):
        for key in ("control_isolation", "authenticated", "browser_access_host", "picker"):
            evidence = good_evidence()
            evidence[key] = "yes"
            report = probe.evaluate(CFG, good_remote(), evidence, SHA)
            self.assertFalse(report["ready"], key)

    def test_evidence_for_another_config_is_rejected(self):
        evidence = good_evidence()
        evidence["config_sha256"] = "b" * 64
        report = probe.evaluate(CFG, good_remote(), evidence, SHA)
        self.assertFalse(report["ready"])
        self.assertTrue(report["states"]["picker"].startswith("rejected"))
        evidence = good_evidence()
        evidence["bundle_id"] = "com.google.Chrome"
        self.assertFalse(probe.evaluate(CFG, good_remote(), evidence, SHA)["ready"])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.ssh = os.path.join(self.dir.name, "fake-ssh")
        with open(self.ssh, "w") as fh:
            fh.write(FAKE_SSH)
        os.chmod(self.ssh, os.stat(self.ssh).st_mode | stat.S_IXUSR)
        self.log = os.path.join(self.dir.name, "argv.log")
        os.environ["FAKE_SSH_LOG"] = self.log
        self.addCleanup(os.environ.pop, "FAKE_SSH_LOG", None)

    def test_literal_values_round_trip_and_never_reach_the_remote_shell(self):
        marker = os.path.join(self.dir.name, "injected")
        nasty = {
            "app_path": "/Users/scott/a b/\"quoted\" 'single'/Google Chrome Beta.app",
            "app_name": "$(touch %s) `touch %s`; touch %s & echo \\ done" % (marker, marker, marker),
            "bundle_id": "com.google.Chrome.beta\nsecond line {\"json\": [1, 2]} é中",
            "user_data_dir": "/Users/scott/x y/$HOME/${HOME}/~/*?[a]/Chrome Beta",
        }
        out = probe.run_remote("fake-host", nasty, "print(json.dumps(CFG))", ssh=self.ssh)
        self.assertEqual(json.loads(out), nasty)
        self.assertFalse(os.path.exists(marker), "a configuration value was executed by a shell")
        argv_log = open(self.log).read()
        self.assertEqual(len(argv_log.strip().splitlines()), 1)
        self.assertEqual(json.loads(argv_log), [probe.REMOTE_COMMAND])  # one constant argument, nothing from the config
        for needle in ("touch", "Google Chrome Beta.app", "second line"):
            self.assertNotIn(needle, argv_log)

    def test_the_real_remote_script_runs_and_reports_absence_as_not_ready(self):
        cfg = {"app_path": os.path.join(self.dir.name, "No Such Chrome Beta.app"), "app_name": "No Such",
               "bundle_id": "com.example.nosuchbrowser", "user_data_dir": os.path.join(self.dir.name, "profile dir")}
        remote = json.loads(probe.run_remote("fake-host", cfg, probe.REMOTE_SCRIPT, ssh=self.ssh))
        self.assertFalse(remote["app_exists"])
        self.assertEqual(remote["dedicated_running"], [])
        report = probe.evaluate(cfg, remote, None, SHA)
        self.assertFalse(report["states"]["inventory_ok"])
        self.assertFalse(report["states"]["runtime_ready"])
        self.assertFalse(report["ready"])

    def test_a_remote_failure_is_an_error_not_a_pass(self):
        with self.assertRaises(RuntimeError):
            probe.run_remote("fake-host", CFG, "raise SystemExit(3)", ssh=self.ssh)

    def test_cli_exit_codes(self):
        cfg_path = os.path.join(self.dir.name, "seat-browser.json")
        json.dump({"app_path": os.path.join(self.dir.name, "none.app"), "app_name": "n", "bundle_id": "com.example.none",
                   "user_data_dir": os.path.join(self.dir.name, "p")}, open(cfg_path, "w"))
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seat_isolation_check.py")
        base = [sys.executable, script, "--config", cfg_path, "--ssh", self.ssh, "--host", "fake-host"]
        self.assertEqual(subprocess.run(base, capture_output=True).returncode, 1)
        self.assertEqual(subprocess.run(base + ["--stage", "runtime"], capture_output=True).returncode, 1)
        self.assertEqual(subprocess.run(base[:3] + [os.path.join(self.dir.name, "missing.json")] + base[4:], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
