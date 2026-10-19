import json
import tempfile
import unittest
from pathlib import Path

from experiments.t64_quality import ifeval_bootstrap_ci_v1 as B
from experiments.t64_quality import ifeval_lite_v1 as L


class T(unittest.TestCase):
    def _write_seed(self, root, arm, seed, item, response):
        run = root / f"{arm}-{seed}"
        run.mkdir()
        row = {"id": item["id"], "prompt": item["prompt"],
               "instruction_id_list": item["instruction_id_list"], "continuation": response}
        (run / "generations.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        result = L.summarize([item], [response])
        (run / "receipt.json").write_text(json.dumps({"seed": seed, "n_prompts": 1, "result": result}), encoding="utf-8")
        return run / "generations.jsonl"

    def test_known_prompt_cluster_and_paired_answer(self):
        item = {"id": "IFL-p1", "prompt": "write lowercase", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture = root / "fixture.jsonl"
            fixture.write_text(json.dumps(item) + "\n", encoding="utf-8")
            ext = root / "ext.jsonl"
            ext.write_text("", encoding="utf-8")
            a_paths = [self._write_seed(root, "A", 1996, item, "all lower"),
                       self._write_seed(root, "A", 1997, item, "UPPER")]
            b_paths = [self._write_seed(root, "B", 1996, item, "UPPER"),
                       self._write_seed(root, "B", 1997, item, "UPPER")]
            output = root / "result.json"
            result, md = B.run([("A", a_paths), ("B", b_paths)], fixture, ext, output, reps=100, rng_seed=20261019)
            self.assertAlmostEqual(result["arms"]["A"]["prompt_strict"]["mean"], 0.5)
            self.assertEqual(result["arms"]["A"]["prompt_strict"]["ci95"], [0.5, 0.5])
            self.assertAlmostEqual(result["arms"]["B"]["instruction_strict"]["mean"], 0.0)
            pair = result["paired_differences"][0]
            self.assertAlmostEqual(pair["prompt_strict"]["mean_difference"], 0.5)
            self.assertEqual(pair["prompt_strict"]["ci95"], [0.5, 0.5])
            self.assertEqual(pair["prompt_strict"]["p_difference_le_zero"], 0.0)
            self.assertTrue(output.is_file())
            self.assertTrue(md.is_file())

    def test_receipt_prompt_strict_mismatch_aborts(self):
        item = {"id": "IFL-p1", "prompt": "write lowercase", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = self._write_seed(root, "A", 1996, item, "all lower")
            receipt_path = path.with_name("receipt.json")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt["result"]["prompt_strict"] = 0.0
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt-strict receipt mismatch"):
                B.score_seed(path, {item["id"]: item})


if __name__ == "__main__":
    unittest.main()
