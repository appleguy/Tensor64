#!/usr/bin/env python3
"""Read-only matched-sweep job-manifest tests."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from experiments.t64_quality.ultra_architecture_sweep import (
    ARMS, BASE_CFG, PHASES, job_specs
)

HERE = Path(__file__).resolve().parents[2]


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.queue = json.loads((HERE / "docs/research_notes/2026-10-11_matched_kv_train_queue_v1.json").read_text())

    def test_all_families_and_control_covered(self):
        self.assertEqual(len(ARMS), 9)
        jobs = job_specs(self.queue, "canary", Path("/tmp/sweep_private_test"))
        cfg = {x["name"]: x["arch"] for x in jobs}
        self.assertEqual(cfg["A1_recur3_unshared"], BASE_CFG)
        self.assertEqual(cfg["A2_recur3_shared"]["kv_share_loops"], True)
        self.assertEqual(cfg["R5_recur5_shared"]["loops"], 5)
        self.assertEqual(cfg["R6_recur6_shared"]["loops"], 6)
        self.assertTrue(cfg["E1_engram_shared"]["use_engram"])
        self.assertTrue(cfg["M1_moe_top1_shared"]["use_moe"])
        self.assertEqual(cfg["M1_moe_top1_shared"]["top_k"], 1)
        self.assertEqual(cfg["M2_moe_top2_shared"]["top_k"], 2)
        self.assertEqual(cfg["M3_moe_top2_routetied"]["route_mode"], "per_layer")
        self.assertTrue(cfg["H1_engram_moe_top1"]["use_moe"] and cfg["H1_engram_moe_top1"]["use_engram"])

    def test_matched_data_optimizer_and_seed_every_arm(self):
        for phase in PHASES:
            jobs = job_specs(self.queue, phase, Path("/tmp/sweep_private_test"))
            args = []
            for j in jobs:
                argv = j["argv"]
                self.assertIn("--no-resume", argv)
                self.assertEqual(argv[argv.index("--device") + 1], "mps")
                self.assertEqual(argv[argv.index("--seed") + 1], "1996")
                self.assertFalse(j["model_release_authorized"])
                args.append([argv[i + 1] for i, flag in enumerate(argv[:-1])
                             if flag in ("--data-dir", "--mix", "--seed", "--lr",
                                         "--min-lr-frac", "--weight-decay", "--qat-start-frac",
                                         "--batch-size", "--seq-len", "--steps")])
            self.assertTrue(all(x == args[0] for x in args[1:]))
            self.assertEqual(len({j["target_dir"] for j in jobs}), len(jobs))

    def test_canary_and_pilot_both_enter_quantization(self):
        for p in ("canary", "pilot", "study"):
            x = PHASES[p]
            self.assertGreater(x["steps"], 8)
            self.assertEqual(x["seq"], 256)
            self.assertGreaterEqual(x["steps"] - int(.75 * x["steps"]), 12)

    def test_pinned_original_persona_not_sft(self):
        jobs = job_specs(self.queue, "pilot", Path("/tmp/sweep_private_test"))
        for j in jobs:
            self.assertIn("train_t64cs.py", j["argv"][2])
            self.assertNotIn("ultra_female_sft_shard_00.jsonl", " ".join(j["argv"]))
            self.assertIn("Legacy TinyStories", j["validation_note"])


if __name__ == "__main__":
    unittest.main()
