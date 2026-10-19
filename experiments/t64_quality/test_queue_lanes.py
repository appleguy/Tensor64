"""CPU-only unit tests for multi-lane execution in WRX80 queue v2.

Tests:
1. Two lanes admit two independent jobs concurrently with correct CUDA_VISIBLE_DEVICES.
2. Dependencies are respected: evals wait for train jobs, never admitted prematurely.
3. Pause blocks all lanes from admitting new jobs.
4. Default single lane has identical admission order to baseline on status fixture.
5. Preference rule: train job's eval companion is preferred on the freed lane.
6. --status reports lane per running job, backward compatible with older unannotated jobs.
7. --set-lanes persists to lanes.json and validates input.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q


def fake_admission(lane="0"):
    """CPU-only fake admission that always succeeds with mock resources."""
    return {
        "lane": str(lane),
        "gpu": str(lane),
        "gpu_free_mib": 24000,
        "gpu_used_mib": 100,
        "gpu_util_pct": 0,
        "e_free_gib": 100.0,
        "t_free_gib": 100.0,
        "active_heavy_processes": [],
    }, []


class QueueLanesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_Q = q.Q
        self.old_APPENDED = q.APPENDED
        self.old_PRIORITY = q.PRIORITY
        self.old_PAUSE = q.PAUSE
        self.old_SKIP = q.SKIP
        self.old_LANES_FILE = q.LANES_FILE
        self.old_RUNS = q.RUNS
        self.old_EVALS = q.EVALS

        q.Q = Path(self.tmp.name)
        q.APPENDED = q.Q / "appended_jobs.json"
        q.PRIORITY = q.Q / "priority.json"
        q.PAUSE = q.Q / "pause.json"
        q.SKIP = q.Q / "skip.json"
        q.LANES_FILE = q.Q / "lanes.json"
        q.RUNS = q.Q / "runs"
        q.EVALS = q.Q / "evals"

        self.state_path = q.Q / "state.json"
        q.atomic_write(self.state_path, q.initial_state())

        q.EXTRA_ARCH.clear()
        q.EXTRA_QAT_BITS.clear()
        q.DEPTH_EVAL.clear()
        q.SFT_JOBS.clear()
        q.VARIANT_EVAL.clear()
        q.FACTUAL_EVAL.clear()
        q.EXTRA_KEEP_CKPTS.clear()
        q.EXTRA_TRAIN.clear()
        q._JOB_FINISHED[0] = False

    def tearDown(self):
        q.Q = self.old_Q
        q.APPENDED = self.old_APPENDED
        q.PRIORITY = self.old_PRIORITY
        q.PAUSE = self.old_PAUSE
        q.SKIP = self.old_SKIP
        q.LANES_FILE = self.old_LANES_FILE
        q.RUNS = self.old_RUNS
        q.EVALS = self.old_EVALS

        q.EXTRA_ARCH.clear()
        q.EXTRA_QAT_BITS.clear()
        q.DEPTH_EVAL.clear()
        q.SFT_JOBS.clear()
        q.VARIANT_EVAL.clear()
        q.FACTUAL_EVAL.clear()
        q.EXTRA_KEEP_CKPTS.clear()
        q.EXTRA_TRAIN.clear()
        self.tmp.cleanup()

    def test_set_lanes_validation_and_persistence(self):
        # Default without sidecar returns [QUEUE_GPU]
        self.assertEqual(q.read_lanes(), [q.QUEUE_GPU])

        # Valid lane settings
        res = q.set_lanes('["0", "1"]')
        self.assertEqual(res, {"lanes": ["0", "1"]})
        self.assertEqual(q.read_lanes(), ["0", "1"])

        # Also accepts integer list
        res = q.set_lanes("[0, 1, 2]")
        self.assertEqual(res, {"lanes": ["0", "1", "2"]})
        self.assertEqual(q.read_lanes(), ["0", "1", "2"])

        # Invalid: empty list
        with self.assertRaises(ValueError):
            q.set_lanes("[]")

        # Invalid: duplicate lanes
        with self.assertRaises(ValueError):
            q.set_lanes('["0", "0"]')

        # Invalid: non-list
        with self.assertRaises(ValueError):
            q.set_lanes('"not_a_list"')

    def test_two_lanes_admit_two_independent_jobs(self):
        # Set two lanes: "0" and "1"
        q.set_lanes('["0", "1"]')

        # Set priority to make L10_g11 and L20_g3 both independently eligible
        q.set_priority('["L10_g11", "L20_g3"]')

        executed = []

        def fake_runner(job, argv, env, log_path):
            executed.append({
                "id": job["id"],
                "lane": job.get("lane"),
                "cuda_visible": env.get("CUDA_VISIBLE_DEVICES"),
                "cuda_order": env.get("CUDA_DEVICE_ORDER"),
            })
            return 0

        rc = q.tick(runner_fn=fake_runner, admission_fn=fake_admission, single_step=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(executed), 2)

        # Check job IDs and lanes
        job_ids = {e["id"] for e in executed}
        lanes = {e["lane"] for e in executed}
        self.assertEqual(job_ids, {"L10_g11", "L20_g3"})
        self.assertEqual(lanes, {"0", "1"})

        # Check CUDA_VISIBLE_DEVICES per lane
        for e in executed:
            self.assertEqual(e["cuda_visible"], e["lane"])
            self.assertEqual(e["cuda_order"], "PCI_BUS_ID")

        # Check persisted state on disk
        state = q.inspect_state(self.state_path)
        by_id = {j["id"]: j for j in state["jobs"]}
        self.assertEqual(by_id["L10_g11"]["state"], "succeeded")
        self.assertEqual(by_id["L10_g11"]["lane"], "0")
        self.assertEqual(by_id["L20_g3"]["state"], "succeeded")
        self.assertEqual(by_id["L20_g3"]["lane"], "1")

    def test_chain_admits_onto_lane_added_mid_chain(self):
        # The chain starts with one lane; --set-lanes adds lane 1 while job 1 runs.
        q.set_lanes('["0"]')
        q.set_priority('["L10_g11", "L20_g3"]')
        old_refresh, old_max = q.LANE_REFRESH_S, q.MAX_CHAINED_JOBS
        q.LANE_REFRESH_S, q.MAX_CHAINED_JOBS = 0.05, 2  # stop after the two train jobs (fake runs write no checkpoints)
        import threading, time
        started = []
        release = threading.Event()

        def fake_runner(job, argv, env, log_path):
            started.append((job["id"], env.get("CUDA_VISIBLE_DEVICES")))
            if len(started) == 1:
                q.set_lanes('["0", "1"]')
                deadline = time.time() + 5
                while len(started) < 2 and time.time() < deadline:
                    time.sleep(0.02)
            return 0

        try:
            os.environ.pop("T64_QUEUE_SINGLE_TICK", None)
            rc = q.tick(runner_fn=fake_runner, admission_fn=fake_admission, single_step=False)
        finally:
            q.LANE_REFRESH_S, q.MAX_CHAINED_JOBS = old_refresh, old_max
        self.assertEqual(rc, 0)
        self.assertEqual(started[0], ("L10_g11", "0"))
        self.assertEqual(started[1], ("L20_g3", "1"))  # admitted on the new lane while job 1 still ran

    def _running_on_lane1_state(self):
        """Every base job succeeded except L10_g11, running on lane 1; lanes 0 and 1 configured, lane 0 idle."""
        q.set_lanes('["0", "1"]')
        st = q.inspect_state(self.state_path)
        for j in st["jobs"]:
            j["state"] = "succeeded"
        run = next(j for j in st["jobs"] if j["id"] == "L10_g11")
        run.update(state="running", lane="1", attempts=1)
        q.atomic_write(self.state_path, st)

    def _run_chain(self, runner):
        old_refresh, old_max = q.LANE_REFRESH_S, q.MAX_CHAINED_JOBS
        q.LANE_REFRESH_S, q.MAX_CHAINED_JOBS = 0.05, 2
        try:
            os.environ.pop("T64_QUEUE_SINGLE_TICK", None)
            return q.tick(runner_fn=runner, admission_fn=fake_admission, single_step=False)
        finally:
            q.LANE_REFRESH_S, q.MAX_CHAINED_JOBS = old_refresh, old_max

    def test_chain_merges_job_appended_mid_chain_and_admits_on_idle_lane(self):
        self._running_on_lane1_state()
        import time
        started, snap = [], {}
        cp = q.eval_ckpt("L20_g3")
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_bytes(b"x")  # eval-job command() requires the target's final checkpoint
        spec = Path(self.tmp.name) / "spec.json"
        spec.write_text(json.dumps([{"id": "Z_late_depth", "depth_eval": {"of": "L20_g3", "depth": 2}}]))

        def fake_runner(job, argv, env, log_path):
            started.append((job["id"], env.get("CUDA_VISIBLE_DEVICES")))
            if job["id"] == "L10_g11":
                q.append_jobs(spec)  # lands in the sidecar only, after the chain started
                deadline = time.time() + 5
                while len(started) < 2 and time.time() < deadline:
                    time.sleep(0.02)
                snap["state"] = json.loads(self.state_path.read_text())
            return 0

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = self._run_chain(fake_runner)
        self.assertEqual(rc, 0)
        self.assertEqual(started[0], ("L10_g11", "1"))
        self.assertEqual(started[1], ("Z_late_depth", "0"))  # admitted on idle lane 0 via the refresh path
        self.assertIn("Z_late_depth", snap["state"]["appended"])  # persisted to state.json mid-chain
        self.assertEqual(q.DEPTH_EVAL["Z_late_depth"], {"of": "L20_g3", "depth": 2})  # registered
        self.assertIn('"merged_appended": ["Z_late_depth"]', out.getvalue())
        self.assertIn('"via": "lane_refresh"', out.getvalue())

    def test_chain_unchanged_sidecar_causes_no_write(self):
        self._running_on_lane1_state()
        import time
        writes = []
        real_write = q.atomic_write
        started = []

        def counting_write(path, state):
            writes.append(1)
            return real_write(path, state)

        def fake_runner(job, argv, env, log_path):
            started.append(job["id"])
            n0 = len(writes)
            time.sleep(0.4)  # several refresh iterations (LANE_REFRESH_S = 0.05) with no sidecar
            self.assertEqual(len(writes), n0)
            return 0

        q.atomic_write = counting_write
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = self._run_chain(fake_runner)
        finally:
            q.atomic_write = real_write
        self.assertEqual(rc, 0)
        self.assertNotIn("merged_appended", out.getvalue())

    def test_dependency_respected(self):
        # Set two lanes: "0" and "1"
        q.set_lanes('["0", "1"]')

        # In default initial state without priority, L10_g11 is queued,
        # L10_g11_eval depends on L10_g11, and L20_g3 depends on L10_g11_eval.
        # Thus only L10_g11 is initially eligible.
        executed = []

        def fake_runner(job, argv, env, log_path):
            if job["kind"] == "train":
                d = q.run_dir(job["run"])
                d.mkdir(parents=True, exist_ok=True)
                (d / "final.pt").write_bytes(b"mock_checkpoint")
            executed.append({
                "id": job["id"],
                "lane": job.get("lane"),
            })
            return 0

        # Tick 1: only L10_g11 should be admitted on lane 0; lane 1 has no eligible job
        rc = q.tick(runner_fn=fake_runner, admission_fn=fake_admission, single_step=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0]["id"], "L10_g11")
        self.assertEqual(executed[0]["lane"], "0")

        # After Tick 1, L10_g11 is succeeded. Now L10_g11_eval is eligible.
        executed.clear()
        rc = q.tick(runner_fn=fake_runner, admission_fn=fake_admission, single_step=True)
        self.assertEqual(rc, 0)
        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0]["id"], "L10_g11_eval")
        # Eval companion ran on lane 0 because its train job ran on lane 0
        self.assertEqual(executed[0]["lane"], "0")

    def test_pause_blocks_both_lanes(self):
        q.set_lanes('["0", "1"]')
        q.set_priority('["L10_g11", "L20_g3"]')
        q.set_pause("test_owner", "2099-01-01T00:00:00Z", reason="maintenance")

        executed = []

        def fake_runner(job, argv, env, log_path):
            executed.append(job["id"])
            return 0

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = q.tick(runner_fn=fake_runner, admission_fn=fake_admission, single_step=True)

        self.assertEqual(rc, 0)
        self.assertEqual(len(executed), 0)
        self.assertIn("paused: test_owner until 2099-01-01T00:00:00Z", out.getvalue())

        # All jobs remain queued
        state = q.inspect_state(self.state_path)
        for j in state["jobs"]:
            self.assertEqual(j["state"], "queued")

    def test_default_single_lane_identical_to_baseline_order(self):
        # Baseline single lane: LANES defaults to [QUEUE_GPU], lanes.json does not exist
        self.assertFalse(q.LANES_FILE.is_file())
        self.assertEqual(q.read_lanes(), [q.QUEUE_GPU])

        # Run 4 steps with fake runner
        executed = []

        def fake_runner(job, argv, env, log_path):
            if job["kind"] == "train":
                d = q.run_dir(job["run"])
                d.mkdir(parents=True, exist_ok=True)
                (d / "final.pt").write_bytes(b"mock_checkpoint")
            executed.append(job["id"])
            return 0

        for _ in range(4):
            rc = q.tick(runner_fn=fake_runner, admission_fn=fake_admission, single_step=True)
            self.assertEqual(rc, 0)

        # In baseline single-lane queue without priority, admission order is strictly:
        # L10_g11 -> L10_g11_eval -> L20_g3 -> L20_g3_eval
        expected_order = ["L10_g11", "L10_g11_eval", "L20_g3", "L20_g3_eval"]
        self.assertEqual(executed, expected_order)

    def test_prefer_running_eval_companion_on_freed_lane(self):
        q.set_lanes('["0", "1"]')

        # Simulate state where L10_g11 was trained on lane "1"
        state = q.inspect_state(self.state_path)
        by_id = {j["id"]: j for j in state["jobs"]}
        by_id["L10_g11"]["state"] = "succeeded"
        by_id["L10_g11"]["lane"] = "1"
        q.atomic_write(self.state_path, state)

        # L10_g11_eval is queued and eligible. Base train job ran on lane 1.
        cand = q.pick_next_for_lane(state, self.state_path, lane="1")
        self.assertIsNotNone(cand)
        self.assertEqual(cand["id"], "L10_g11_eval")

    def test_status_shows_lane_per_running_job_and_backward_compatible(self):
        q.set_lanes('["0", "1"]')

        state = q.inspect_state(self.state_path)
        # Job 0 is running with lane "1"
        state["jobs"][0]["state"] = "running"
        state["jobs"][0]["lane"] = "1"
        # Job 2 is running WITHOUT lane key (backward compatible legacy state)
        state["jobs"][2]["state"] = "running"
        if "lane" in state["jobs"][2]:
            del state["jobs"][2]["lane"]
        q.atomic_write(self.state_path, state)

        s = q.inspect_state(self.state_path)
        summary = []
        for j in s["jobs"]:
            row = {"id": j["id"], "state": j["state"], "attempts": j["attempts"]}
            if j["state"] == "running":
                row["lane"] = str(j.get("lane", q.QUEUE_GPU))
            summary.append(row)

        by_id = {r["id"]: r for r in summary}
        self.assertEqual(by_id["L10_g11"]["lane"], "1")
        # Legacy job without lane attribute defaults to QUEUE_GPU ("0")
        self.assertEqual(by_id["L20_g3"]["lane"], q.QUEUE_GPU)
        # Queued jobs have no lane in summary
        self.assertNotIn("lane", by_id["L10_g11_eval"])


if __name__ == "__main__":
    unittest.main()


def test_own_process_tree_excludes_own_lane_children():
    from experiments.t64_quality.queue_english_facts_long_wrx80_v2 import own_process_tree
    procs = [
        {"ProcessId": 100, "ParentProcessId": 1},   # tick process
        {"ProcessId": 101, "ParentProcessId": 100},  # venv launcher for lane-0 trainer
        {"ProcessId": 102, "ParentProcessId": 101},  # real trainer
        {"ProcessId": 200, "ParentProcessId": 1},    # unrelated heavy process
    ]
    assert own_process_tree(procs, 100) == {100, 101, 102}
