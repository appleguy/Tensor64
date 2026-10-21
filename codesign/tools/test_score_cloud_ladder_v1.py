#!/usr/bin/env python3
"""Contract tests for pre-registered cloud capacity ladder scorer."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from codesign.tools.score_cloud_ladder_v1 import (
    DEFAULT_ROOT,
    DEFAULT_SPEC,
    format_markdown_report,
    score_ladder,
)


def write_synthetic_arm(
    arm_dir: Path,
    steps: int = 4959,
    batch_size: int = 64,
    grad_accum: int = 8,
    seq_len: int = 256,
    train_loss: float = 2.50,
    val_points: dict[int, float] | None = None,
    tokens_seen_final: int | None = None,
    is_moe: bool = False,
    moe_entropy: float = 0.95,
    moe_overflow: float = 0.05,
    moe_consec_reuse: float = 0.50,
    include_moe_telemetry: bool = True,
    corrupt_line_at: int | None = None,
    nan_loss_at: int | None = None,
    nan_val_nll: bool = False,
    omit_final_val: bool = False,
    run_meta_moe_dispatch: str = "static",
) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    if val_points is None:
        val_points = {1240: 3.20, 2480: 3.10, 3720: 3.05, 4959: 3.00}

    # Write run_meta.json
    run_meta = {
        "arch_config": {"use_moe": is_moe},
        "args": {"moe_dispatch": run_meta_moe_dispatch},
    }
    (arm_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    prog_path = arm_dir / "progress.jsonl"
    step_list = [10, 100, 500, 1000, 1240, 2000, 2480, 3000, 3720, 4000, 4500, 4600, 4700, 4800, 4900, 4959]

    lines = []
    line_no = 0
    for st in step_list:
        if st > steps:
            continue
        line_no += 1
        if corrupt_line_at == line_no:
            lines.append('{"step": %d, "loss": malformed}\n' % st)
            continue

        tok = st * batch_size * grad_accum * seq_len
        loss_val = float("nan") if nan_loss_at == st else train_loss
        rec = {
            "step": st,
            "loss": loss_val,
            "grad_norm": 1.0,
            "tokens_seen": tok,
        }

        if is_moe and include_moe_telemetry:
            rec["moe_entropy_mean"] = moe_entropy
            rec["moe_entropy_min"] = moe_entropy - 0.05
            rec["moe_overflow_mean"] = moe_overflow
            rec["moe_consec_reuse"] = moe_consec_reuse

        if st in val_points:
            if not (st == steps and omit_final_val):
                rec["val_nll_fineweb"] = float("nan") if nan_val_nll else val_points[st]

        if st == steps and tokens_seen_final is not None:
            rec["tokens_seen"] = tokens_seen_final

        lines.append(json.dumps(rec) + "\n")

    prog_path.write_text("".join(lines), encoding="utf-8")


class TestScoreCloudLadderV1(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _setup_controls(self, nll_96: float = 3.000, nll_97: float = 3.002, train_loss: float = 2.50):
        write_synthetic_arm(self.root / "X0_ctrl_s1996",
                            val_points={1240: 3.20, 2480: 3.10, 3720: 3.05, 4959: nll_96},
                            train_loss=train_loss)
        write_synthetic_arm(self.root / "X0_ctrl_s1997",
                            val_points={1240: 3.20, 2480: 3.10, 3720: 3.05, 4959: nll_97},
                            train_loss=train_loss)

    def test_a_lift_rule_positive(self):
        # (a) one arm at delta -0.020 with s = 0.002 -> LIFT
        self._setup_controls(nll_96=3.000, nll_97=3.002)
        # mean X0 = 3.001. delta = 2.981 - 3.001 = -0.020. s = 0.002 -> f = max(0.004, 0.0057) = 0.0057.
        write_synthetic_arm(self.root / "C1_engram12x",
                            val_points={1240: 3.15, 2480: 3.05, 3720: 3.00, 4959: 2.981})
        res = score_ladder(self.root, DEFAULT_SPEC)
        c1 = res["arms"]["C1_engram12x"]
        self.assertEqual(c1["status"], "VALID")
        self.assertAlmostEqual(res["floor"]["s"], 0.002, places=4)
        self.assertAlmostEqual(res["floor"]["f"], 0.0057, places=4)
        self.assertAlmostEqual(c1["delta"], -0.020, places=4)
        self.assertEqual(c1["verdict"], "LIFT")

    def test_b_no_lift(self):
        # (b) delta -0.004 -> NO LIFT
        self._setup_controls(nll_96=3.000, nll_97=3.000)
        # mean X0 = 3.000. delta = 2.996 - 3.000 = -0.004. f = 0.0057.
        write_synthetic_arm(self.root / "C1_engram12x",
                            val_points={1240: 3.20, 2480: 3.10, 3720: 3.05, 4959: 2.996})
        res = score_ladder(self.root, DEFAULT_SPEC)
        c1 = res["arms"]["C1_engram12x"]
        self.assertEqual(c1["status"], "VALID")
        self.assertAlmostEqual(c1["delta"], -0.004, places=4)
        self.assertEqual(c1["verdict"], "NO LIFT")

    def test_c_large_seed_spread_scales_floor(self):
        # (c) s = 0.005 (f = 0.010), delta -0.008 -> NO LIFT (would lift under 0.0057)
        self._setup_controls(nll_96=3.000, nll_97=3.005)
        # mean X0 = 3.0025. s = 0.005 -> f = 2s = 0.010. delta = -0.008 -> NLL = 2.9945.
        write_synthetic_arm(self.root / "C1_engram12x",
                            val_points={1240: 3.20, 2480: 3.10, 3720: 3.05, 4959: 2.9945})
        res = score_ladder(self.root, DEFAULT_SPEC)
        c1 = res["arms"]["C1_engram12x"]
        self.assertAlmostEqual(res["floor"]["s"], 0.005, places=4)
        self.assertAlmostEqual(res["floor"]["f"], 0.010, places=4)
        self.assertAlmostEqual(c1["delta"], -0.008, places=4)
        self.assertEqual(c1["verdict"], "NO LIFT")

    def test_d_nan_loss_is_invalid_not_no_lift(self):
        # (d) NaN loss -> INVALID, not NO LIFT
        self._setup_controls()
        write_synthetic_arm(self.root / "C1_engram12x", nan_loss_at=1000)
        res = score_ladder(self.root, DEFAULT_SPEC)
        c1 = res["arms"]["C1_engram12x"]
        self.assertEqual(c1["status"], "INVALID")
        self.assertEqual(c1["invalid_reason"], "non-finite")
        self.assertIsNone(c1["verdict"])
        self.assertNotEqual(c1["verdict"], "NO LIFT")

    def test_e_incomplete_run(self):
        # (e) no final val record -> INCOMPLETE
        self._setup_controls()
        write_synthetic_arm(self.root / "C1_engram12x", omit_final_val=True)
        res = score_ladder(self.root, DEFAULT_SPEC)
        c1 = res["arms"]["C1_engram12x"]
        self.assertEqual(c1["status"], "INCOMPLETE")
        self.assertIsNone(c1["verdict"])

    def test_f_moe_routing_gates(self):
        # (f) MoE entropy 0.30 -> INVALID; MoE with no telemetry -> INVALID; MoE entropy 0.95 overflow 0.05 -> VALID
        self._setup_controls()

        # 1. Routing collapsed (entropy 0.30)
        write_synthetic_arm(self.root / "C2_moe32x512", is_moe=True, moe_entropy=0.30, moe_overflow=0.05)
        res1 = score_ladder(self.root, DEFAULT_SPEC)
        c2_collapsed = res1["arms"]["C2_moe32x512"]
        self.assertEqual(c2_collapsed["status"], "INVALID")
        self.assertEqual(c2_collapsed["invalid_reason"], "routing collapsed")

        # 2. Telemetry missing
        write_synthetic_arm(self.root / "C2_moe32x512", is_moe=True, include_moe_telemetry=False)
        res2 = score_ladder(self.root, DEFAULT_SPEC)
        c2_notel = res2["arms"]["C2_moe32x512"]
        self.assertEqual(c2_notel["status"], "INVALID")
        self.assertEqual(c2_notel["invalid_reason"], "MoE telemetry missing")

        # 3. Healthy MoE (entropy 0.95, overflow 0.05)
        write_synthetic_arm(self.root / "C2_moe32x512", is_moe=True, moe_entropy=0.95, moe_overflow=0.05)
        res3 = score_ladder(self.root, DEFAULT_SPEC)
        c2_healthy = res3["arms"]["C2_moe32x512"]
        self.assertEqual(c2_healthy["status"], "VALID")

    def test_g_train_loss_gate(self):
        # (g) train loss 0.40 behind -> INVALID, 0.40 ahead -> VALID + WARN
        self._setup_controls(train_loss=2.50)

        # 1. Train loss behind by 0.40 -> INVALID
        write_synthetic_arm(self.root / "C1_engram12x", train_loss=2.90)
        res1 = score_ladder(self.root, DEFAULT_SPEC)
        c1_behind = res1["arms"]["C1_engram12x"]
        self.assertEqual(c1_behind["status"], "INVALID")
        self.assertIn("train loss behind X0", c1_behind["invalid_reason"])

        # 2. Train loss ahead by 0.40 -> VALID + WARN
        write_synthetic_arm(self.root / "C1_engram12x", train_loss=2.10)
        res2 = score_ladder(self.root, DEFAULT_SPEC)
        c1_ahead = res2["arms"]["C1_engram12x"]
        self.assertEqual(c1_ahead["status"], "VALID")
        self.assertIn("train loss ahead of X0", c1_ahead.get("warn", ""))

    def test_h_control_missing_disables_floor(self):
        # (h) a control missing -> FLOOR UNAVAILABLE, no verdicts
        # Only write X0_ctrl_s1996; omit X0_ctrl_s1997
        write_synthetic_arm(self.root / "X0_ctrl_s1996")
        write_synthetic_arm(self.root / "C1_engram12x", val_points={1240: 3.20, 2480: 3.10, 3720: 3.05, 4959: 2.90})

        res = score_ladder(self.root, DEFAULT_SPEC)
        self.assertFalse(res["floor"]["available"])
        self.assertIsNone(res["arms"]["C1_engram12x"]["verdict"])
        report = format_markdown_report(res)
        self.assertIn("FLOOR UNAVAILABLE", report)

    def test_i_token_count_mismatch(self):
        # (i) tokens_seen off by one batch -> INVALID
        self._setup_controls()
        expected = 4959 * 64 * 8 * 256
        bad_tokens = expected - (64 * 8 * 256)
        write_synthetic_arm(self.root / "C1_engram12x", tokens_seen_final=bad_tokens)

        res = score_ladder(self.root, DEFAULT_SPEC)
        c1 = res["arms"]["C1_engram12x"]
        self.assertEqual(c1["status"], "INVALID")
        self.assertEqual(c1["invalid_reason"], "token count")

    def test_j_ranking_of_lifting_arms(self):
        # (j) two lifting arms -> ranked by gain/ms (C1 before C4 for equal gains)
        self._setup_controls(nll_96=3.000, nll_97=3.000)
        # mean X0 = 3.000. Both C1 and C4 achieve final NLL 2.980 (delta = -0.020).
        # C1 cost: +9.73 ms -> gain/ms = 0.020 / 9.73 = 0.002055
        # C4 cost: +65.12 ms -> gain/ms = 0.020 / 65.12 = 0.000307
        write_synthetic_arm(self.root / "C1_engram12x", val_points={1240: 3.10, 2480: 3.05, 3720: 3.00, 4959: 2.980})
        write_synthetic_arm(self.root / "C4_ffn1344", val_points={1240: 3.10, 2480: 3.05, 3720: 3.00, 4959: 2.980})

        res = score_ladder(self.root, DEFAULT_SPEC)
        self.assertEqual(len(res["lifting_arms"]), 2)
        self.assertEqual(res["lifting_arms"][0]["name"], "C1_engram12x")
        self.assertEqual(res["lifting_arms"][1]["name"], "C4_ffn1344")
        self.assertGreater(res["lifting_arms"][0]["gain_per_ms"], res["lifting_arms"][1]["gain_per_ms"])

        report = format_markdown_report(res)
        self.assertIn("C1_engram12x", report)
        self.assertIn("C4_ffn1344", report)

    def test_l_exact_boundary_lifts(self):
        # (l) review fix: 4-dp values with delta exactly -f must LIFT (a bare float compare said NO LIFT)
        for nll_96, nll_97, arm, f in ((3.0000, 3.0010, 2.9948, 0.0057), (3.0014, 3.0044, 2.9969, 0.0060)):
            with self.subTest(arm=arm):
                for d in self.root.iterdir():
                    for p in d.iterdir():
                        p.unlink()
                    d.rmdir()
                self._setup_controls(nll_96=nll_96, nll_97=nll_97)
                write_synthetic_arm(self.root / "C1_engram12x",
                                    val_points={1240: 3.15, 2480: 3.05, 3720: 3.00, 4959: arm})
                res = score_ladder(self.root, DEFAULT_SPEC)
                self.assertAlmostEqual(res["floor"]["f"], f, places=9)
                self.assertEqual(res["arms"]["C1_engram12x"]["verdict"], "LIFT")

    def test_m_restart_segment_scored_last_and_flagged(self):
        # (m) review fix: an aborted earlier run appended to progress.jsonl (NaN in it) is discarded and flagged
        self._setup_controls()
        arm_dir = self.root / "C4_ffn1344"
        write_synthetic_arm(arm_dir, val_points={1240: 3.15, 2480: 3.05, 3720: 3.00, 4959: 2.980})
        good = (arm_dir / "progress.jsonl").read_text(encoding="utf-8")
        aborted = "".join(json.dumps({"step": s, "loss": float("nan") if s == 30 else 9.0, "grad_norm": 1.0,
                                      "tokens_seen": s * 131072}) + "\n" for s in (10, 20, 30))
        (arm_dir / "progress.jsonl").write_text(aborted + good, encoding="utf-8")
        res = score_ladder(self.root, DEFAULT_SPEC)
        c4 = res["arms"]["C4_ffn1344"]
        self.assertEqual(c4["status"], "VALID")
        self.assertEqual(c4["restart_segments_discarded"], 1)
        self.assertEqual(c4["verdict"], "LIFT")
        self.assertIn("RESTART: 1 earlier segment(s)", format_markdown_report(res))

    def test_n_fallback_withheld_while_candidates_unscored(self):
        # (n) review fix: INVALID/INCOMPLETE/MISSING candidates are not "no lift"; fallback only if all four VALID
        self._setup_controls()
        write_synthetic_arm(self.root / "C1_engram12x", val_points={1240: 3.15, 2480: 3.05, 3720: 3.00, 4959: 2.999})
        report = format_markdown_report(score_ladder(self.root, DEFAULT_SPEC))
        self.assertIn("Fallback withheld: 3 candidate arm(s) unscored", report)
        self.assertNotIn("Fallback recommendation", report)
        for name in ("C2_moe32x512", "C3_pingpong2x2", "C4_ffn1344"):
            write_synthetic_arm(self.root / name, is_moe=name.startswith("C2"),
                                val_points={1240: 3.15, 2480: 3.05, 3720: 3.00, 4959: 2.999})
        report = format_markdown_report(score_ladder(self.root, DEFAULT_SPEC))
        self.assertIn("Fallback recommendation", report)

    def test_k_running_against_real_default_root(self):
        # (k) running against the real default root (empty today) exits 0 and prints six MISSING arms
        if any(DEFAULT_ROOT.glob("*/progress.jsonl")):
            self.skipTest("ladder results have landed; (k) only holds while the default root is empty")
        cmd = [sys.executable, str(REPO_ROOT / "codesign/tools/score_cloud_ladder_v1.py")]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("X0_ctrl_s1996 | MISSING", proc.stdout)
        self.assertIn("X0_ctrl_s1997 | MISSING", proc.stdout)
        self.assertIn("C1_engram12x | MISSING", proc.stdout)
        self.assertIn("C2_moe32x512 | MISSING", proc.stdout)
        self.assertIn("C3_pingpong2x2 | MISSING", proc.stdout)
        self.assertIn("C4_ffn1344 | MISSING", proc.stdout)
        self.assertIn("FLOOR UNAVAILABLE", proc.stdout)


if __name__ == "__main__":
    unittest.main()
