"""CPU tests: opt-in crash safety in train_t64cs (--ckpt-every-minutes, --latest-generations 2, --pause-file).
Defaults stay off, so existing runs are unchanged. Set TMPDIR/TEMP to admitted visible scratch before running."""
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

from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import ARCH, BATCH, SEQ, run

REPO = Path(__file__).resolve().parents[2]


class CrashSafetyTests(unittest.TestCase):
    def test_pause_then_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = run(root, "ref", ["--steps", "4", "--grad-accum", "2"])
            pause = root / "PAUSE"
            pause.write_text("x")
            first = run(root, "p", ["--steps", "4", "--grad-accum", "2", "--pause-file", str(pause)])
            self.assertEqual([r["step"] for r in first], [1])
            marker = json.loads((root / "p" / "PAUSED").read_text())
            self.assertEqual(marker["step"], 1)
            self.assertTrue((root / "p" / "latest.pt").exists())
            self.assertFalse((root / "p" / "final.pt").exists())
            pause.unlink()
            rows = run(root, "p", ["--steps", "4", "--grad-accum", "2", "--pause-file", str(pause)])
            self.assertEqual([r["step"] for r in rows], [1, 2, 3, 4])
            self.assertEqual([r["loss"] for r in rows], [r["loss"] for r in ref])
            a = torch.load(root / "ref" / "final.pt", weights_only=False)["model_state_dict"]
            b = torch.load(root / "p" / "final.pt", weights_only=False)["model_state_dict"]
            for k, v in a.items():
                self.assertTrue(torch.equal(v, b[k]), k)

    def test_periodic_latest_only_and_default_off(self):
        saved = []
        original = trainer.atomic_save

        def spy(obj, path, *a, **kw):
            saved.append((Path(path).name, obj["step"]))
            return original(obj, path, *a, **kw)

        with tempfile.TemporaryDirectory() as d, mock.patch.object(trainer, "atomic_save", spy):
            run(Path(d), "off", ["--steps", "3"])
            self.assertEqual([n for n, _ in saved if n == "latest.pt"], ["latest.pt"])
            saved.clear()
            run(Path(d), "on", ["--steps", "3", "--ckpt-every-minutes", "1e-9"])
            self.assertEqual([s for s in saved if s[0] == "latest.pt"], [("latest.pt", 1), ("latest.pt", 2), ("latest.pt", 3)])
            self.assertEqual(sorted(p.name for p in (Path(d) / "on").glob("ckpt_step_*.pt")), [])

    def test_corrupt_latest_falls_back_to_previous_generation(self):
        args = ["--steps", "3", "--ckpt-every-minutes", "1e-9", "--latest-generations", "2"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first = run(root, "c", args)
            save = root / "c"
            self.assertEqual(torch.load(save / "latest.prev.pt", weights_only=False)["step"], 2)
            (save / "latest.pt").write_bytes(b"truncated")
            rows = run(root, "c", args)
            self.assertEqual([r["step"] for r in rows], [1, 2, 3, 3])
            self.assertEqual(rows[3]["loss"], rows[2]["loss"])  # deterministic resume from the step-2 generation

    def test_both_generations_unreadable_refuses_to_restart(self):
        args = ["--steps", "3", "--ckpt-every-minutes", "1e-9", "--latest-generations", "2"]
        with tempfile.TemporaryDirectory() as d:
            run(Path(d), "c", args)
            for name in ("latest.pt", "latest.prev.pt"):
                (Path(d) / "c" / name).write_bytes(b"bad")
            with self.assertRaises(RuntimeError):
                run(Path(d), "c", args)

    def test_sigkill_midrun_then_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run(root, "seed", ["--steps", "1"])  # builds root/data
            save = root / "k"
            argv = [sys.executable, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", str(root / "data"),
                    "--save-dir", str(save), "--batch-size", str(BATCH), "--seq-len", str(SEQ), "--mix", "fineweb=1.0",
                    "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "100000", "--val-seqs", "1",
                    "--ckpt-every", "100000", "--warmup", "0", "--qat-start-frac", "1.0", "--seed", "7",
                    "--arch", json.dumps(ARCH), "--steps", "100000", "--ckpt-every-minutes", "1e-9", "--latest-generations", "2"]
            proc = subprocess.Popen(argv, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.time() + 120
                log = save / "progress.jsonl"
                while time.time() < deadline and not (log.exists() and len(log.read_text().splitlines()) >= 25):
                    time.sleep(0.2)
                self.assertTrue(log.exists() and len(log.read_text().splitlines()) >= 25, "trainer did not progress")
            finally:
                proc.send_signal(signal.SIGKILL)
                proc.wait()
            resume_step = None
            for name in ("latest.pt", "latest.prev.pt"):
                try:
                    resume_step = torch.load(save / name, weights_only=False)["step"]
                    break
                except Exception:
                    continue
            self.assertIsNotNone(resume_step, "no readable generation after SIGKILL")
            pause = root / "PAUSE"
            pause.write_text("x")
            run(root, "k", ["--steps", "100000", "--latest-generations", "2", "--pause-file", str(pause)])
            marker = json.loads((save / "PAUSED").read_text())
            self.assertEqual(marker["step"], resume_step + 1)

    def test_fallback_never_rotates_corrupt_latest_over_good_previous(self):
        args = ["--steps", "3", "--ckpt-every-minutes", "1e-9", "--latest-generations", "2"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run(root, "h", args)
            save = root / "h"
            (save / "latest.pt").write_bytes(b"truncated")
            load = trainer.load_resume_checkpoint
            ck, used = load(save / "latest.pt")
            self.assertEqual(used, save / "latest.prev.pt")
            self.assertEqual(ck["step"], 2)
            self.assertFalse((save / "latest.pt").exists())
            self.assertEqual((save / "latest.corrupt.pt").read_bytes(), b"truncated")
            # the next save must not replace the good previous generation with the corrupt file
            trainer.atomic_save({"step": 9}, save / "latest.pt", generations=2)
            self.assertEqual(torch.load(save / "latest.pt", weights_only=False)["step"], 9)
            self.assertEqual(torch.load(save / "latest.prev.pt", weights_only=False)["step"], 2)

    def test_complete_tmp_is_used_when_latest_is_missing_or_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            save = Path(d)
            latest = save / "latest.pt"
            torch.save({"step": 5}, save / "latest.prev.pt")
            torch.save({"step": 6}, save / "latest.pt.tmp")      # complete newest write, crash before os.replace
            ck, used = trainer.load_resume_checkpoint(latest)
            self.assertEqual((ck["step"], used.name), (6, "latest.pt.tmp"))
            (save / "latest.pt.tmp").write_bytes(b"half")         # truncated tmp is skipped
            ck, used = trainer.load_resume_checkpoint(latest)
            self.assertEqual((ck["step"], used.name), (5, "latest.prev.pt"))

    @unittest.skipUnless(hasattr(signal, "SIGTERM"), "needs SIGTERM")
    def test_sigterm_saves_pauses_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run(root, "seed", ["--steps", "1"])
            save = root / "t"
            argv = [sys.executable, "-m", "experiments.t64_quality.train_t64cs", "--data-dir", str(root / "data"),
                    "--save-dir", str(save), "--batch-size", str(BATCH), "--seq-len", str(SEQ), "--mix", "fineweb=1.0",
                    "--device", "cpu", "--no-persona-eval", "--log-every", "1", "--val-every", "100000", "--val-seqs", "1",
                    "--ckpt-every", "100000", "--warmup", "0", "--qat-start-frac", "1.0", "--seed", "7",
                    "--arch", json.dumps(ARCH), "--steps", "100000", "--pause-file", str(root / "NOPAUSE")]
            proc = subprocess.Popen(argv, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log = save / "progress.jsonl"
            deadline = time.time() + 120
            while time.time() < deadline and not (log.exists() and len(log.read_text().splitlines()) >= 10):
                time.sleep(0.2)
            proc.send_signal(signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=60), 0)
            marker = json.loads((save / "PAUSED").read_text())
            self.assertEqual(torch.load(save / "latest.pt", weights_only=False)["step"], marker["step"])


if __name__ == "__main__":
    unittest.main()
