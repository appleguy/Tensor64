"""Bounded follow-on job design and safety invariants."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.prepare_ultra_architecture_followon import NEW, proposed_jobs, require_original_series_complete
from experiments.t64_quality.ultra_architecture_sweep import DEFAULT_QUEUE


class FollowonTests(unittest.TestCase):
    def setUp(self):
        self.queue = json.loads(DEFAULT_QUEUE.read_text())

    def test_original_series_terminal_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "series_20261011_v1.jsonl"
            with self.assertRaisesRegex(RuntimeError, "missing"):
                require_original_series_complete(Path(tmp))
            p.write_text('{"event":"ARM_LAUNCH"}\n')
            with self.assertRaisesRegex(RuntimeError, "active, halted or incomplete"):
                require_original_series_complete(Path(tmp))
            p.write_text('{"event":"SERIES_COMPLETED"}\n')
            require_original_series_complete(Path(tmp))

    def test_matched_pilot_and_canary_inputs(self):
        for phase in ("canary", "pilot"):
            js = proposed_jobs(self.queue, phase, Path("/tmp/t64private_followon"))
            self.assertEqual(len(js), 6)
            self.assertEqual(len(set(x["target_dir"] for x in js)), len(js))
            for j in js:
                args = j["argv"]
                self.assertEqual(j["status"], "PROPOSED_NOT_LAUNCHED")
                self.assertFalse(j["model_release_authorized"])
                self.assertIn("--no-resume", args)
                self.assertEqual(j["training_tokens"], (98_304 if phase == "canary" else 8_192_000))
                self.assertEqual(args[args.index("--mix")+1],
                                 "fineweb=0.45,tinystories=0.20,instruct=0.33,persona=0.02")
                self.assertGreater(j["analytical_hardware_only"]["n64_256hot_rdram_estimated_headroom_bytes"], 0)

    def test_capacity_study_controls_are_paired(self):
        js = {j["name"]: j for j in proposed_jobs(self.queue, "pilot", Path("/tmp/followon"))}
        a, b = js["F1_hybrid_top1_cap15_control"]["arch"], js["F2_hybrid_top1_cap3"]["arch"]
        self.assertEqual({k:v for k,v in a.items() if k != "capacity_factor"},
                         {k:v for k,v in b.items() if k != "capacity_factor"})
        self.assertEqual((a["capacity_factor"], b["capacity_factor"]), (1.5,3.0))
        self.assertEqual(js["F3_moe_top2_tied_cap3"]["arch"]["top_k"], 2)
        self.assertEqual(js["F4_moe_top1_tied_cap3"]["arch"]["top_k"], 1)

    def test_elastic_depth_and_embedding_reinjection(self):
        js = {j["name"]: j for j in proposed_jobs(self.queue, "pilot", Path("/tmp/followon"))}
        c, d = js["F5_elastic6_train3to6"]["arch"], js["F6_elastic6_inject_train3to6"]["arch"]
        self.assertEqual(c["loops"], 6)
        self.assertEqual(c["train_loops_min"], 3)
        self.assertFalse(c.get("loop_inject", False))
        self.assertTrue(d["loop_inject"])
        self.assertEqual({k:v for k,v in c.items() if k != "loop_inject"},
                         {k:v for k,v in d.items() if k != "loop_inject"})


if __name__ == "__main__":
    unittest.main()
