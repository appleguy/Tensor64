"""Exercise the benchmark's scale selection and saved measurement receipt on CPU."""
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest

from experiments.t64_quality.test_qat_scales import tiny_config


class BenchScaleReceiptTests(unittest.TestCase):
    def test_cpu_both_scales_save_full_arch_and_samples(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            arch = folder / "arch.json"
            arch.write_text(json.dumps(asdict(tiny_config())), encoding="utf-8")
            for mode in ("fp32", "q15"):
                with self.subTest(mode=mode):
                    out = folder / (mode + ".json")
                    samples = folder / (mode + ".jsonl")
                    result = subprocess.run(
                        [sys.executable, str(root / "experiments/t64_quality/bench_step.py"),
                         "--arch-file", str(arch), "--device", "cpu", "--batch-size", "1",
                         "--seq-len", "4", "--grad-accum", "1", "--warmup", "1",
                         "--steps", "2", "--seed", "1996", "--flags", "qat_loop_cache",
                         "--qat-scale", mode, "--out", str(out), "--samples-jsonl", str(samples)],
                        cwd=root, capture_output=True, text=True, timeout=60, check=True,
                    )
                    saved = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(saved, json.loads(result.stdout))
                    self.assertEqual(saved["qat_scale"], mode)
                    self.assertEqual(saved["arch_config"]["vocab_size"], 128)
                    self.assertEqual(saved["seed"], 1996)
                    records = [json.loads(line) for line in samples.read_text().splitlines()]
                    self.assertEqual([r["warmup"] for r in records], [True, False, False])
                    timed = [r["elapsed_ms"] for r in records if not r["warmup"]]
                    self.assertEqual(saved["median_step_ms"], round(statistics.median(timed), 2))
                    self.assertEqual(saved["timed_steps"], len(timed))


if __name__ == "__main__":
    unittest.main()
