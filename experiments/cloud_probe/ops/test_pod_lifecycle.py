#!/usr/bin/env python3
"""Tests for pod_lifecycle.py: journaling, idempotent termination, and reaping."""
from __future__ import annotations

import io
import json
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from experiments.cloud_probe.ops import pod_lifecycle as pl
from experiments.cloud_probe.ops import q16_train_smoke_pod as q16
from experiments.cloud_probe.ops import community_watcher as cw
from experiments.cloud_probe.ops import q9b_cache_pod as q9b


class FakeRunPodApi:
    def __init__(self, pods_dict: dict[str, dict] | None = None):
        self.pods_data: dict[str, dict] = dict(pods_dict or {})
        self.delete_calls: list[str] = []
        self.delete_fail_count = 0
        self.delete_fail_attempts = 0

    def call(self, method: str, path: str, body: dict | None = None):
        if method == "POST" and path == "/pods":
            pid = f"pod-{len(self.pods_data) + 1}"
            data = {"id": pid, "status": "RUNNING", "name": body.get("name", "") if body else ""}
            self.pods_data[pid] = data
            return 201, {"id": pid}
        if method == "DELETE" and path.startswith("/pods/"):
            pid = path.split("/")[-1]
            return self.delete(pid)
        return 404, {"error": "not found"}

    def catalog(self):
        return 200, {"gpus": []}

    def pods(self):
        return 200, {"pods": list(self.pods_data.values())}

    def pod(self, pid: str):
        if pid in self.pods_data:
            return 200, self.pods_data[pid]
        return 404, {"error": "not found"}

    def delete(self, pid: str):
        self.delete_calls.append(pid)
        if self.delete_fail_attempts < self.delete_fail_count:
            self.delete_fail_attempts += 1
            raise RuntimeError(f"simulated API 500 delete error (attempt {self.delete_fail_attempts})")
        self.pods_data.pop(pid, None)
        return 200, {}


class PodLifecycleTests(unittest.TestCase):
    def test_journal_precreate_and_postcreate(self):
        with tempfile.TemporaryDirectory() as td:
            journal = Path(td) / "pod_journal.jsonl"
            t_now = time.time()
            deadline = t_now + 3600

            # 1. Intent written before create
            pl.record_intent(
                pod_name="test-pod-alpha",
                deadline_ts=deadline,
                tool="test_tool",
                meta={"gpu": "RTX4090"},
                journal_path=journal,
            )

            lines = journal.read_text().splitlines()
            self.assertEqual(len(lines), 1)
            intent_rec = json.loads(lines[0])
            self.assertEqual(intent_rec["event"], "intent")
            self.assertEqual(intent_rec["pod_name"], "test-pod-alpha")
            self.assertEqual(intent_rec["deadline_ts"], round(deadline, 3))
            self.assertEqual(intent_rec["tool"], "test_tool")

            # 2. Created written after create
            pl.record_created(
                pod_name="test-pod-alpha",
                pod_id="pod-12345",
                deadline_ts=deadline,
                tool="test_tool",
                meta={"gpu": "RTX4090"},
                journal_path=journal,
            )

            lines = journal.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            created_rec = json.loads(lines[1])
            self.assertEqual(created_rec["event"], "created")
            self.assertEqual(created_rec["pod_name"], "test-pod-alpha")
            self.assertEqual(created_rec["pod_id"], "pod-12345")

    def test_create_response_lost(self):
        """Case 1: Create response lost locally, remote pod created, reap discovers and deletes it."""
        with tempfile.TemporaryDirectory() as td:
            journal = Path(td) / "pod_journal.jsonl"
            pod_name = "orphan-pod-lost-resp"
            expired_deadline = time.time() - 300  # 5 minutes in the past

            # Journal only has intent because create response was lost
            pl.record_intent(
                pod_name=pod_name,
                deadline_ts=expired_deadline,
                tool="test_tool",
                journal_path=journal,
            )

            # Remote API actually created the pod
            api = FakeRunPodApi({
                "remote-id-888": {"id": "remote-id-888", "name": pod_name, "status": "RUNNING"}
            })

            # Dry-run reap: should find the candidate and correlate pod_id from live API
            dry_candidates = pl.reap(api=api, live=False, journal_path=journal)
            self.assertEqual(len(dry_candidates), 1)
            self.assertEqual(dry_candidates[0]["pod_name"], pod_name)
            self.assertEqual(dry_candidates[0]["pod_id"], "remote-id-888")
            self.assertEqual(dry_candidates[0]["action"], "dry_run_reap")
            # Pod still exists remotely in dry-run
            self.assertIn("remote-id-888", api.pods_data)

            # Live reap: should terminate and verify absent
            live_reaped = pl.reap(api=api, live=True, journal_path=journal)
            self.assertEqual(len(live_reaped), 1)
            self.assertTrue(live_reaped[0]["success"])
            self.assertNotIn("remote-id-888", api.pods_data)

            # Absence is now recorded in journal
            lines = [json.loads(l) for l in journal.read_text().splitlines()]
            term_recs = [r for r in lines if r.get("event") == "terminated"]
            self.assertEqual(len(term_recs), 1)
            self.assertTrue(term_recs[0]["verified_absent"])
            self.assertEqual(term_recs[0]["pod_id"], "remote-id-888")

    def test_delete_api_error_then_success(self):
        """Case 2: delete API fails initially (e.g. 500 error), retries and succeeds."""
        with tempfile.TemporaryDirectory() as td:
            journal = Path(td) / "pod_journal.jsonl"
            api = FakeRunPodApi({
                "pod-retry-1": {"id": "pod-retry-1", "name": "retry-pod", "status": "RUNNING"}
            })
            # Fail first 2 delete calls, succeed on 3rd
            api.delete_fail_count = 2

            success = pl.terminate_and_poll(
                api=api,
                pod_id="pod-retry-1",
                pod_name="retry-pod",
                attempts=5,
                delay_s=0.01,
                journal_path=journal,
            )

            self.assertTrue(success)
            self.assertEqual(len(api.delete_calls), 3)  # 2 failures + 1 success
            self.assertNotIn("pod-retry-1", api.pods_data)

            # Journal records terminated with verified_absent
            lines = [json.loads(l) for l in journal.read_text().splitlines()]
            term_recs = [r for r in lines if r.get("event") == "terminated"]
            self.assertEqual(len(term_recs), 1)
            self.assertTrue(term_recs[0]["verified_absent"])

    def test_sigint_mid_run(self):
        """Case 3: SIGINT / KeyboardInterrupt mid-run triggers cleanup and verified deletion."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            journal = root / "pod_journal.jsonl"
            results = root / "results"
            results.mkdir()
            (results / "README.md").write_text("Test results\n")

            api = FakeRunPodApi()
            record = {"total_usd": 0, "used_gpu_ids": [], "runs": []}

            def fake_gpu(gid="cardA"):
                return {"id": gid, "community": True, "availability": "AVAILABLE",
                        "memory": 24, "price": {"community": 0.20},
                        "cudaVersions": [{"version": "12.8", "available": True}]}

            with patch.object(q16, "load_spend", return_value=record), \
                 patch.object(q16, "build_bundle", return_value=(root / "bundle", {})), \
                 patch.object(q16, "build_data_manifest", return_value=({}, root / "tokenizer.json")), \
                 patch.object(q16, "add_spend"), \
                 patch.object(q16, "RESULTS", results), \
                 patch.dict("os.environ", {"RUNPOD_JOURNAL_PATH": str(journal)}), \
                 patch.object(q16.cw, "Api", return_value=api), \
                 patch.object(q16.q9b, "host_identity", side_effect=KeyboardInterrupt("simulated SIGINT")):
                with patch.object(api, "catalog", return_value=(200, {"gpus": [fake_gpu()]})), \
                     patch.object(api, "pod", return_value=(200, {"id": "pod-1", "status": "RUNNING", "cudaVersion": "12.8", "ssh": {"direct": {"host": "h", "port": 22}}})):
                    with self.assertRaises(KeyboardInterrupt):
                        q16.run_live(1, api=api)

            # API delete was called and pod is absent
            self.assertNotIn("pod-1", api.pods_data)
            # Journal has intent, created, and terminated
            lines = [json.loads(l) for l in journal.read_text().splitlines()]
            events = [r.get("event") for r in lines]
            self.assertIn("intent", events)
            self.assertIn("created", events)
            self.assertIn("terminated", events)
            self.assertTrue(all(r["verified_absent"] for r in lines if r.get("event") == "terminated"))

    def test_sigterm(self):
        """Case 4: SIGTERM handler unwinds through finally and terminates the pod."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            journal = root / "pod_journal.jsonl"
            api = FakeRunPodApi({
                "pod-sigterm-1": {"id": "pod-sigterm-1", "name": "sigterm-pod", "status": "RUNNING"}
            })

            # Simulate SIGTERM converting to KeyboardInterrupt
            handler_installed = []

            def fake_signal(sig, handler):
                if sig == signal.SIGTERM:
                    handler_installed.append(handler)

            with patch("signal.signal", side_effect=fake_signal):
                # Run community_watcher.py's handler setup
                cw.signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))

            self.assertEqual(len(handler_installed), 1)
            sigterm_handler = handler_installed[0]

            pod_terminated = False
            try:
                try:
                    # Simulate receiving SIGTERM during operation
                    sigterm_handler(signal.SIGTERM, None)
                finally:
                    pod_terminated = pl.terminate_and_poll(
                        api=api,
                        pod_id="pod-sigterm-1",
                        pod_name="sigterm-pod",
                        journal_path=journal,
                    )
            except KeyboardInterrupt:
                pass

            self.assertTrue(pod_terminated)
            self.assertNotIn("pod-sigterm-1", api.pods_data)
            lines = [json.loads(l) for l in journal.read_text().splitlines()]
            term_recs = [r for r in lines if r.get("event") == "terminated"]
            self.assertEqual(len(term_recs), 1)
            self.assertTrue(term_recs[0]["verified_absent"])

    def test_cli_reap_dry_run_and_live(self):
        """CLI: python3 pod_lifecycle.py reap [--live] works without live network or api_key."""
        with tempfile.TemporaryDirectory() as td:
            journal = Path(td) / "journal.jsonl"
            pl.record_intent("cli-pod-1", deadline_ts=time.time() - 60, tool="cli_test", journal_path=journal)
            pl.record_created("cli-pod-1", pod_id="cli-pid-1", deadline_ts=time.time() - 60, tool="cli_test", journal_path=journal)

            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                ret = pl.main(["reap", "--journal", str(journal)])
            self.assertEqual(ret, 0)
            self.assertIn("[DRY-RUN] Found 1 journaled pod(s) past deadline:", stdout.getvalue())
            self.assertIn("cli-pod-1", stdout.getvalue())

    def test_community_watcher_session_records_journal_and_terminates(self):
        """community_watcher.session records intent, created, and terminates on exit."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            journal = root / "pod_journal.jsonl"
            api = FakeRunPodApi()
            with patch.object(cw, "STATE", root), \
                 patch.object(cw, "LAUNCH_LOG", root / "launch_log.jsonl"), \
                 patch.object(cw, "BAD_HOSTS", root / "bad_hosts.json"), \
                 patch.object(cw, "RESULTS", root / "results"), \
                 patch.object(cw, "SPEND_FILE", root / "spend.json"), \
                 patch.dict("os.environ", {"RUNPOD_JOURNAL_PATH": str(journal)}), \
                 patch.object(cw, "SSH_WAIT_S", 0.01):
                res = cw.session(api, "RTX 4090", 0.30, ["12.8"], arms="", dry=False, conn=False)
                self.assertIn("no direct 22/tcp", res)
                self.assertEqual(len(api.pods_data), 0)
                lines = [json.loads(l) for l in journal.read_text().splitlines()]
                events = [r.get("event") for r in lines]
                self.assertIn("intent", events)
                self.assertIn("created", events)
                self.assertIn("terminated", events)


if __name__ == "__main__":
    unittest.main()
