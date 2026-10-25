"""CPU test (gap F2 of the pause/resume plan): an elastic-depth run (train_loops_min or loops_train_range) that is paused and
resumed must continue exactly like the uninterrupted run. The loop count of each forward is drawn from Python's random module
(t64cs_hybrid._loops); the trainer seeds it once at start, so a resumed process replays the draws from the beginning unless the
checkpoint carries the Python random state next to the torch RNG. Each run() call re-enters trainer.main(), which re-seeds from
--seed exactly as a fresh process does, so a pause-file stop followed by a second call is a faithful stop-and-resume (the
checkpoint is the only state that crosses). The first leg keeps the full --steps (the LR schedule depends on it) and is stopped by
a pause file that appears when latest.pt for step PAUSE_STEP is saved.
Also checks that a checkpoint without the saved state (written before the fix) still loads, and that a flat-depth run resumes
with an unchanged curve. Set TMPDIR/TEMP to admitted visible scratch before running."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from experiments.t64_quality import test_train_t64cs_accum_ramp_v1 as helper
from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import run

REPO = Path(__file__).resolve().parents[2]
STEPS, PAUSE_STEP = 10, 4
KILL_STEPS = 1500
ELASTIC = {
    "train_loops_min": {"loops": 4, "train_loops_min": 1},
    "range_uniform": {"loops": 4, "loops_train_range": [1, 4], "loops_train_dist": "uniform"},
    "range_geometric": {"loops": 4, "loops_train_range": [1, 4], "loops_train_dist": "geometric"},
}


def run_arch(root: Path, name: str, extra, arch_over):
    with mock.patch.object(helper, "ARCH", {**helper.ARCH, **arch_over}):
        return run(root, name, extra)


def paused_leg(root: Path, name: str, arch_over, pause_step: int = PAUSE_STEP):
    """Leg 1: the full-length run, stopped at the step boundary after latest.pt for pause_step is written."""
    pause = root / f"PAUSE_{name}"
    original = trainer.atomic_save

    def spy(obj, path, *a, **kw):
        out = original(obj, path, *a, **kw)
        if Path(path).name == "latest.pt" and obj["step"] == pause_step:
            pause.write_text("x")
        return out

    extra = ["--steps", str(STEPS), "--pause-file", str(pause), "--ckpt-every-minutes", "1e-9"]
    with mock.patch.object(trainer, "atomic_save", spy):
        rows = run_arch(root, name, extra, arch_over)
    pause.unlink()
    return rows, extra


class ElasticDepthResumeTests(unittest.TestCase):
    def check_resume_matches(self, arch_over):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = run_arch(root, "ref", ["--steps", str(STEPS)], arch_over)
            ref_loss = [r["loss"] for r in ref]
            self.assertEqual(len(ref_loss), STEPS)
            self.assertGreater(len({round(x, 12) for x in ref_loss}), 1)
            first, extra = paused_leg(root, "p", arch_over)
            self.assertEqual([r["step"] for r in first], list(range(1, PAUSE_STEP + 1)))
            self.assertTrue((root / "p" / "PAUSED").exists())
            self.assertFalse((root / "p" / "final.pt").exists())
            rows = run_arch(root, "p", extra, arch_over)  # a new main() resumes from latest.pt
            self.assertTrue((root / "p" / "final.pt").exists())
            seen = {r["step"]: r["loss"] for r in rows}
            self.assertEqual(sorted(seen), list(range(1, STEPS + 1)))
            self.assertEqual([seen[s] for s in range(1, STEPS + 1)], ref_loss)
            a = torch.load(root / "ref" / "final.pt", weights_only=False)["model_state_dict"]
            b = torch.load(root / "p" / "final.pt", weights_only=False)["model_state_dict"]
            for k, v in a.items():
                self.assertTrue(torch.equal(v, b[k]), k)

    def test_train_loops_min_resume_keeps_the_loss_curve(self):
        self.check_resume_matches(ELASTIC["train_loops_min"])

    def test_loops_train_range_uniform_resume_keeps_the_loss_curve(self):
        self.check_resume_matches(ELASTIC["range_uniform"])

    def test_loops_train_range_geometric_resume_keeps_the_loss_curve(self):
        self.check_resume_matches(ELASTIC["range_geometric"])

    def test_flat_depth_resume_keeps_the_loss_curve(self):
        self.check_resume_matches({"loops": 2})

    def test_payload_carries_python_random_state_only_for_elastic_depth(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, arch_over, expect in (("flat", {"loops": 2}, False), ("elastic", ELASTIC["train_loops_min"], True),
                                            ("range", ELASTIC["range_uniform"], True)):
                run_arch(root, name, ["--steps", "2"], arch_over)
                ck = torch.load(root / name / "latest.pt", weights_only=False)
                self.assertEqual("python_rng" in ck, expect, name)
                self.assertIn("torch_rng", ck)

    def test_checkpoint_without_python_random_state_still_loads(self):
        arch_over = ELASTIC["train_loops_min"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first, extra = paused_leg(root, "old", arch_over)
            latest = root / "old" / "latest.pt"
            ck = torch.load(latest, weights_only=False)
            ck.pop("python_rng", None)  # what a checkpoint written before the fix looks like
            torch.save(ck, latest)
            rows = run_arch(root, "old", extra, arch_over)
            self.assertEqual({r["step"] for r in rows}, set(range(1, STEPS + 1)))
            self.assertTrue((root / "old" / "final.pt").exists())

    def test_sigkill_then_resume_keeps_the_elastic_depth_loss_curve(self):
        arch_over = ELASTIC["train_loops_min"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = run_arch(root, "ref", ["--steps", str(KILL_STEPS)], arch_over)  # also builds root/data
            ref_loss = {r["step"]: r["loss"] for r in ref}
            save = root / "k"
            argv = [sys.executable, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", str(root / "data"),
                    "--save-dir", str(save), "--batch-size", str(helper.BATCH), "--seq-len", str(helper.SEQ),
                    "--mix", "fineweb=1.0", "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "100",
                    "--val-seqs", "1", "--ckpt-every", "100", "--warmup", "0", "--qat-start-frac", "1.0", "--seed", "7",
                    "--arch", json.dumps({**helper.ARCH, **arch_over}), "--steps", str(KILL_STEPS),
                    "--ckpt-every-minutes", "1e-9", "--latest-generations", "2"]
            proc = subprocess.Popen(argv, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log = save / "progress.jsonl"
            try:
                deadline = time.time() + 120
                while time.time() < deadline and not (log.exists() and len(log.read_text().splitlines()) >= 25):
                    time.sleep(0.05)
            finally:
                proc.send_signal(signal.SIGKILL)
                proc.wait()
            self.assertNotEqual(proc.returncode, 0, "run finished before the kill: raise KILL_STEPS")
            self.assertLess(len(log.read_text().splitlines()), KILL_STEPS)
            rows = run_arch(root, "k", ["--steps", str(KILL_STEPS), "--ckpt-every-minutes", "1e-9", "--latest-generations", "2"],
                            arch_over)
            self.assertTrue((save / "final.pt").exists())
            seen = {}
            for r in rows:
                seen.setdefault(r["step"], []).append(r["loss"])
            self.assertEqual(sorted(seen), sorted(ref_loss))
            for step, losses in seen.items():  # killed-run rows and resumed rows alike must equal the reference
                for loss in losses:
                    self.assertEqual(loss, ref_loss[step], f"step {step}")


if __name__ == "__main__":
    unittest.main()
