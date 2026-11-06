"""Read-only queue projection regression gates.

No GPU, job launch or real queue state: Q and sidecars are scratch fixtures
and atomic_write/lock/admission are forbidden inside the read-only planner.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

# The historical default queue imports T: on Windows, so isolate module imports
# for this purely local regression suite without changing production behavior.
class _LocalTestImportPath(list):
    def insert(self, position, item):
        if str(item).lower().replace('/', '\\') == r't:\z-scratch\t64q1\repo':
            return
        return super().insert(position, item)

_original_sys_path = sys.path
try:
    sys.path = _LocalTestImportPath(sys.path)
    from experiments.t64_quality import queue_english_facts_wrx80_v1 as v1
    from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as v2
finally:
    sys.path = _original_sys_path

assert Path(v1.__file__).absolute().parent == Path(__file__).absolute().parent
assert Path(v2.__file__).absolute().parent == Path(__file__).absolute().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class V1ReadOnlyPlan(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.old_q = v1.Q
        self.addCleanup(lambda: setattr(v1, "Q", self.old_q))
        v1.Q = self.root
        self.state = self.root / "state.json"
        v1.atomic_write(self.state, v1.initial_state())

    def test_plan_first_job_without_lock_write_or_admission(self):
        before = sha(self.state)
        with patch.object(v1, "atomic_write", side_effect=AssertionError("write")), \
             patch.object(v1, "exclusive_lock", side_effect=AssertionError("lock")), \
             patch.object(v1, "available_resources", side_effect=AssertionError("GPU")):
            result = v1.plan_readonly()
        self.assertEqual(result["next_job"]["id"], v1.PIPELINE[0][0])
        self.assertEqual(result["queue_state_sha256"], before)
        self.assertEqual(sha(self.state), before)
        self.assertFalse((self.root / "worker.lock").exists())
        self.assertFalse(result["queue_state_touched"])

    def test_pinned_dry_run_rejects_before_tick(self):
        with patch.object(v1, "_QUEUE_RELEASE_BINDING", {"source": "mock"}), \
             patch.object(v1, "verify_bound_source", return_value={}, create=True), \
             patch.object(v1, "tick", side_effect=AssertionError("tick")), \
             patch("sys.argv", ["queue", "--dry-run"]):
            with self.assertRaisesRegex(RuntimeError, "use --plan-readonly"):
                v1.main()

    def test_failed_job_halts_without_mutation(self):
        state = json.loads(self.state.read_text())
        state["jobs"][0]["state"] = "failed"
        v1.atomic_write(self.state, state)
        before = sha(self.state)
        with patch.object(v1, "atomic_write", side_effect=AssertionError("write")):
            result = v1.plan_readonly()
        self.assertTrue(result["halted"])
        self.assertIsNone(result["next_job"])
        self.assertEqual(sha(self.state), before)


class V2ReadOnlyPlan(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        props = ("Q", "APPENDED", "PRIORITY", "PAUSE", "SKIP", "LANES_FILE", "RUNS", "EVALS")
        old = {k: getattr(v2, k) for k in props}
        def restore():
            for name, value in old.items():
                setattr(v2, name, value)
            v2.EXTRA_ARCH.clear()
            v2.EXTRA_QAT_BITS.clear()
            v2.EXTRA_TRAIN.clear()
            v2.EXTRA_KEEP_CKPTS.clear()
            v2.DEPTH_EVAL.clear()
            v2.SFT_JOBS.clear()
            v2.DPO_JOBS.clear()
            v2.FACTUAL_EVAL.clear()
            v2.VARIANT_EVAL.clear()
            v2.BPB_EVAL.clear()
        self.addCleanup(restore)
        v2.Q = self.root
        for name, rel in (("APPENDED", "appended_jobs.json"),
                          ("PRIORITY", "priority.json"),
                          ("PAUSE", "pause.json"),
                          ("SKIP", "skip.json"),
                          ("LANES_FILE", "lanes.json")):
            setattr(v2, name, self.root / rel)
        v2.RUNS = self.root / "runs"
        v2.EVALS = self.root / "evals"
        self.state = self.root / "state.json"
        v2.atomic_write(self.state, v2.initial_state())

    def guarded(self):
        from contextlib import ExitStack
        st = ExitStack()
        st.enter_context(patch.object(v2, "atomic_write", side_effect=AssertionError("write")))
        st.enter_context(patch.object(v2, "lock", side_effect=AssertionError("lock")))
        st.enter_context(patch.object(v2, "admission", side_effect=AssertionError("GPU")))
        st.enter_context(patch.object(v2, "execute_job", side_effect=AssertionError("launch")))
        return st

    def test_initial_eligible_job_is_readonly(self):
        before = sha(self.state)
        with self.guarded():
            result = v2.plan_readonly()
        self.assertEqual([r["id"] for r in result["plan"]], ["L10_g11"])
        self.assertEqual(sha(self.state), before)
        self.assertFalse((self.root / "worker.lock").exists())

    def test_apply_pending_skip_in_memory_only(self):
        v2.SKIP.write_text(json.dumps({"skip": ["L10_g11"]}))
        before = (sha(self.state), sha(v2.SKIP))
        with self.guarded():
            result = v2.plan_readonly()
        self.assertTrue(result["skips_applied_in_memory"])
        # A skipped predecessor permits the next training row under the
        # existing scheduler's terminal-dependency policy; nothing is persisted.
        self.assertEqual([r["id"] for r in result["plan"]], ["L20_g3"])
        self.assertEqual((sha(self.state), sha(v2.SKIP)), before)

    def test_failed_eval_dep_does_not_persist_skipped_row(self):
        st = json.loads(self.state.read_text())
        st["jobs"][0]["state"] = "failed"
        v2.atomic_write(self.state, st)
        before = sha(self.state)
        with self.guarded():
            result = v2.plan_readonly()
        self.assertEqual(sha(self.state), before)
        self.assertFalse(result["queue_state_touched"])

    def test_pinned_dry_run_rejects_before_tick(self):
        with patch.object(v2, "_QUEUE_RELEASE_BINDING", {"source": "mock"}), \
             patch.object(v2, "verify_bound_source", return_value={}, create=True), \
             patch.object(v2, "tick", side_effect=AssertionError("tick")), \
             patch.object(v2, "tick_chain", side_effect=AssertionError("tick_chain")), \
             patch("sys.argv", ["queue", "--dry-run"]):
            with self.assertRaisesRegex(RuntimeError, "use --plan-readonly"):
                v2.main()

    def test_future_pause_has_no_plan_or_writes(self):
        v2.PAUSE.write_text(json.dumps({
            "owner": "test", "until": "2100-01-01T00:00:00+00:00",
            "reason": "test pause"
        }))
        before = (sha(self.state), sha(v2.PAUSE))
        with self.guarded():
            result = v2.plan_readonly()
        self.assertEqual(result["plan"], [])
        self.assertTrue(result["paused"])
        self.assertEqual((sha(self.state), sha(v2.PAUSE)), before)

    def test_readonly_with_sidecar_lane_preference(self):
        v2.LANES_FILE.write_text(json.dumps({"lanes": ["0", "1"]}))
        before = (sha(self.state), sha(v2.LANES_FILE))
        with self.guarded():
            result = v2.plan_readonly()
        self.assertEqual(result["lanes"], ["0", "1"])
        self.assertEqual([r["id"] for r in result["plan"]], ["L10_g11"])
        self.assertEqual((sha(self.state), sha(v2.LANES_FILE)), before)


if __name__ == "__main__":
    unittest.main()
