"""CPU test: a KD run (--kd-cache) that is paused and resumed mid-run must continue exactly like the uninterrupted KD run.
The cache is indexed by draw number from the step the windows were recorded at, not from the step this process resumed at.
Synthetic teacher targets (random top-2, fixed seed) are enough: the check is draw alignment, not teacher quality.
Set TMPDIR/TEMP to admitted visible scratch before running."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import ARCH, BATCH, SEQ, run

STEPS, K = 8, 2


def record_windows(root: Path, steps: int = STEPS) -> Path:
    """Run the trainer's own --kd-record on the fixture data (no model step) and return the record dir."""
    rec = root / "rec"
    argv = ["train_t64cs.py", "--data-dir", str(root / "data"), "--save-dir", str(root / "rec_save"), "--batch-size", str(BATCH),
            "--seq-len", str(SEQ), "--mix", "fineweb=1.0", "--device", "cpu", "--no-persona-eval", "--warmup", "0",
            "--seed", "7", "--arch", json.dumps(ARCH), "--steps", str(steps), "--kd-record", str(rec)]
    old, sys.argv = sys.argv, argv
    try:
        trainer.main()
    finally:
        sys.argv = old
    return rec


def synthetic_cache(rec: Path, out: Path) -> Path:
    out.mkdir()
    record_meta = json.loads((rec / "record_meta.json").read_text())
    n = record_meta["n_micro"]
    rng = np.random.default_rng(3)
    np.save(out / "sha.npy", np.load(rec / "sha.npy"))
    np.save(out / "topi.npy", rng.integers(1, 64, size=(n, BATCH, SEQ, K)).astype(np.uint16))
    np.save(out / "topl.npy", np.log(np.array([0.5, 0.25], dtype=np.float32)).astype(np.float16)[None, None, None, :]
            .repeat(n, 0).repeat(BATCH, 1).repeat(SEQ, 2))
    np.save(out / "tail.npy", np.full((n, BATCH, SEQ), 0.25, dtype=np.float16))
    np.save(out / "valid.npy", np.ones((n, BATCH, SEQ), dtype=np.uint8))
    (out / "meta.json").write_text(json.dumps({"B": BATCH, "S": SEQ, "K": K, "n_micro": n, "record_meta": record_meta}))
    return out


class KDResumeTests(unittest.TestCase):
    def test_kd_pause_then_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run(root, "seed", ["--steps", "1"])  # builds root/data
            cache = synthetic_cache(record_windows(root), root / "cache")
            kd = ["--steps", str(STEPS), "--kd-cache", str(cache), "--kd-lambda", "0.5"]
            ref = run(root, "ref", kd)
            self.assertTrue(all("kd" in r for r in ref))
            pause = root / "PAUSE"
            pause.write_text("x")
            first = run(root, "p", [*kd, "--pause-file", str(pause)])
            self.assertEqual([r["step"] for r in first], [1])
            pause.unlink()
            rows = run(root, "p", [*kd, "--pause-file", str(pause)])
            self.assertEqual([r["step"] for r in rows], list(range(1, STEPS + 1)))
            self.assertEqual([r["loss"] for r in rows], [r["loss"] for r in ref])
            self.assertEqual([r["kd"] for r in rows], [r["kd"] for r in ref])
            a = torch.load(root / "ref" / "final.pt", weights_only=False)["model_state_dict"]
            b = torch.load(root / "p" / "final.pt", weights_only=False)["model_state_dict"]
            for k, v in a.items():
                self.assertTrue(torch.equal(v, b[k]), k)

    def test_scheduled_kd_pause_resume_keeps_global_step_curve_and_contract(self):
        steps = 21
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run(root, "seed", ["--steps", "1"])
            cache = synthetic_cache(record_windows(root, steps), root / "scheduled_cache")
            kd = ["--steps", str(steps), "--kd-cache", str(cache), "--kd-lambda", "0.5",
                  "--kd-lambda-schedule", "ramp-10-90-v1"]
            ref = run(root, "scheduled_ref", kd)
            self.assertEqual(ref[0]["kd_lambda"], 0.0)
            self.assertEqual(ref[2]["kd_lambda"], 0.5)
            self.assertEqual(ref[18]["kd_lambda"], 0.5)
            self.assertEqual(ref[-1]["kd_lambda"], 0.0)

            pause = root / "PAUSE_SCHEDULED"
            pause.write_text("x")
            first = run(root, "scheduled_resume", [*kd, "--pause-file", str(pause)])
            self.assertEqual([row["step"] for row in first], [1])
            pause.unlink()
            resumed = run(root, "scheduled_resume", [*kd, "--pause-file", str(pause)])
            self.assertEqual([row["step"] for row in resumed], list(range(1, steps + 1)))
            self.assertEqual([row["kd_lambda"] for row in resumed], [row["kd_lambda"] for row in ref])
            self.assertEqual([row["loss"] for row in resumed], [row["loss"] for row in ref])
            self.assertEqual([row["kd"] for row in resumed], [row["kd"] for row in ref])
            ref_state = torch.load(root / "scheduled_ref" / "final.pt", weights_only=False)["model_state_dict"]
            resumed_state = torch.load(root / "scheduled_resume" / "final.pt", weights_only=False)["model_state_dict"]
            for key, value in ref_state.items():
                self.assertTrue(torch.equal(value, resumed_state[key]), key)

            with self.assertRaisesRegex(ValueError, "KD lambda schedule/peak"):
                run(root, "scheduled_resume", [*kd[:-3], "0.4", *kd[-2:], "--pause-file", str(pause)])


if __name__ == "__main__":
    unittest.main()
