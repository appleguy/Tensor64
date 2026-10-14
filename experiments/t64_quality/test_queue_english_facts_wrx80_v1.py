"""Offline contract tests for fail-closed Tensor64 Windows GPU queue."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality import queue_english_facts_wrx80_v1 as q


class QueueTest(unittest.TestCase):
    def test_sequential_dependency_chain_and_no_long_stage_execution(self):
        jobs = q.initial_state()["jobs"]
        self.assertEqual(len(jobs), 14)
        self.assertEqual(len([j for j in jobs if j["state"]=="queued"]), 7)
        self.assertEqual(len([j for j in jobs if j["state"]=="human_review_required"]), 7)
        self.assertEqual(jobs[1]["dependencies"], [jobs[0]["id"]])
        self.assertEqual(jobs[4]["dependencies"], [jobs[3]["id"]])
        self.assertEqual(jobs[5]["dependencies"], [jobs[4]["id"]])
        self.assertEqual(jobs[6]["dependencies"], [jobs[5]["id"]])
        self.assertTrue(all(j["kind"] == "human_gated" for j in jobs[7:]))
        for j in jobs[7:]:
            with self.assertRaises(ValueError):
                q.commands(j["kind"])

    def test_requires_immutable_job_definitions_and_human_gate(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"state.json"
            x=q.initial_state()
            p.write_text(json.dumps(x))
            self.assertEqual(len(q.inspect_state(p)["jobs"]),14)
            x["jobs"][1]["dependencies"]=[]
            p.write_text(json.dumps(x))
            with self.assertRaises(RuntimeError):
                q.inspect_state(p)
            x=q.initial_state()
            x["jobs"][7]["state"]="queued"
            p.write_text(json.dumps(x))
            with self.assertRaises(RuntimeError):
                q.inspect_state(p)

    def test_only_bounded_canary_commands(self):
        for kind in ("dense_conservative", "dense_refined", "sft"):
            cmd=q.commands(kind)
            self.assertNotIn("2000",cmd)
            self.assertNotIn("--resume",cmd)
            self.assertNotIn("pilot2000",cmd)
        a=q.commands("dense_conservative")
        b=q.commands("dense_refined")
        self.assertEqual(a[a.index("--stage")+1],"canary48")
        self.assertEqual(b[b.index("--stage")+1],"canary48")
        self.assertEqual(a[a.index("--arm")+1],"conservative")
        self.assertEqual(b[b.index("--arm")+1],"refined")
        self.assertIn("--audit-root",a)

    def test_atomic_json_single_complete_state(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"state.json"
            q.atomic_write(p,q.initial_state())
            self.assertEqual(q.inspect_state(p)["schema"],q.SCHEMA)
            self.assertFalse((Path(td)/"state.json.new").exists())
            (Path(td)/"state.json.new").write_text("interrupted")
            with self.assertRaises(RuntimeError):
                q.atomic_write(p,q.initial_state())


if __name__ == "__main__":
    unittest.main()
