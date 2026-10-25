"""CPU drill: a hard kill (SIGKILL) in the middle of a run, then resume, must continue the SAME loss curve and end at the
SAME weights as an uninterrupted run (declared tolerance on CPU: exact equality). Complements test_train_t64cs_crash_safety_v1
(pause-resume equality, SIGKILL resume step, SIGTERM) which does not compare the post-kill curve with a reference.
Set TMPDIR/TEMP to admitted visible scratch before running."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch

from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import ARCH, BATCH, SEQ, run

REPO = Path(__file__).resolve().parents[2]
STEPS = 2000


class KillContinuationTests(unittest.TestCase):
    def test_sigkill_then_resume_continues_the_reference_curve(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = run(root, "ref", ["--steps", str(STEPS)])  # also builds root/data
            ref_loss = {r["step"]: r["loss"] for r in ref}
            save = root / "k"
            argv = [sys.executable, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", str(root / "data"),
                    "--save-dir", str(save), "--batch-size", str(BATCH), "--seq-len", str(SEQ), "--mix", "fineweb=1.0",
                    "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "100", "--val-seqs", "1",
                    "--ckpt-every", "100", "--warmup", "0", "--qat-start-frac", "1.0", "--seed", "7",
                    "--arch", json.dumps(ARCH), "--steps", str(STEPS), "--ckpt-every-minutes", "1e-9",
                    "--latest-generations", "2"]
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
            self.assertNotEqual(proc.returncode, 0, "run finished before the kill: raise STEPS")
            killed_rows = len(log.read_text().splitlines())
            self.assertLess(killed_rows, STEPS)
            resume_from = None
            for name in ("latest.pt", "latest.prev.pt"):  # a kill between the two renames can leave only the previous one
                try:
                    resume_from = torch.load(save / name, weights_only=False)["step"]
                    break
                except Exception:
                    continue
            print(f"[drill] SIGKILL after {killed_rows} logged steps; resuming from checkpoint step {resume_from} of {STEPS}")
            rows = run(root, "k", ["--steps", str(STEPS), "--latest-generations", "2"])
            self.assertTrue((save / "final.pt").exists())
            seen = {}
            for r in rows:
                seen.setdefault(r["step"], []).append(r["loss"])
            self.assertEqual(sorted(seen), sorted(ref_loss))
            for step, losses in seen.items():  # killed-run rows and resumed rows alike must equal the reference
                for loss in losses:
                    self.assertEqual(loss, ref_loss[step], f"step {step}")
            a = torch.load(root / "ref" / "final.pt", weights_only=False)["model_state_dict"]
            b = torch.load(root / "k" / "final.pt", weights_only=False)["model_state_dict"]
            for k, v in a.items():
                self.assertTrue(torch.equal(v, b[k]), k)


if __name__ == "__main__":
    unittest.main()
