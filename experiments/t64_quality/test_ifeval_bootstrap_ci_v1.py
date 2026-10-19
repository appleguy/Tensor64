import json
import hashlib
import tempfile
import unittest
from pathlib import Path

from experiments.t64_quality import ifeval_bootstrap_ci_v1 as B
from experiments.t64_quality import ifeval_lite_v1 as L


class T(unittest.TestCase):
    def _write_seed(self, root, arm, seed, item, response, fixture_sha256=None, suffix=""):
        run = root / f"{arm}-{seed}{suffix}"
        run.mkdir()
        row = {"id": item["id"], "prompt": item["prompt"],
               "instruction_id_list": item["instruction_id_list"], "continuation": response}
        (run / "generations.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        result = L.summarize([item], [response])
        receipt = {"seed": seed, "n_prompts": 1, "result": result}
        if fixture_sha256 is not None:
            receipt["fixture_sha256"] = fixture_sha256
        (run / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return run / "generations.jsonl"

    def test_known_prompt_cluster_and_paired_answer(self):
        item = {"id": "IFL-p1", "prompt": "write lowercase", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture = root / "fixture.jsonl"
            fixture.write_text(json.dumps(item) + "\n", encoding="utf-8")
            fixture_sha = hashlib.sha256(fixture.read_bytes()).hexdigest()
            ext = root / "ext.jsonl"
            ext.write_text("", encoding="utf-8")
            a_paths = [self._write_seed(root, "A", 1996, item, "all lower", fixture_sha),
                       self._write_seed(root, "A", 1997, item, "UPPER", fixture_sha)]
            b_paths = [self._write_seed(root, "B", 1996, item, "UPPER", fixture_sha),
                       self._write_seed(root, "B", 1997, item, "UPPER", fixture_sha)]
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

    def test_pool_lite_and_ext_seed_parts(self):
        lite_item = {"id": "IFL-p1", "prompt": "write lowercase", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
        ext_item = {"id": "IFX-p1", "prompt": "avoid commas", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lite = root / "lite.jsonl"
            ext = root / "ext.jsonl"
            lite.write_text(json.dumps(lite_item) + "\n", encoding="utf-8")
            ext.write_text(json.dumps(ext_item) + "\n", encoding="utf-8")
            lite_sha = hashlib.sha256(lite.read_bytes()).hexdigest()
            lite_crlf_sha = hashlib.sha256(lite.read_bytes().replace(b"\n", b"\r\n")).hexdigest()
            ext_sha = hashlib.sha256(ext.read_bytes()).hexdigest()
            a_paths = [
                self._write_seed(root, "A", 1996, lite_item, "all lower", lite_crlf_sha, "-lite-1996"),
                self._write_seed(root, "A", 1996, ext_item, "no comma", ext_sha, "-ext-1996"),
                self._write_seed(root, "A", 1997, lite_item, "UPPER", lite_crlf_sha, "-lite-1997"),
                self._write_seed(root, "A", 1997, ext_item, "has, comma", ext_sha, "-ext-1997"),
            ]
            b_paths = [
                self._write_seed(root, "B", 1996, lite_item, "UPPER", lite_crlf_sha, "-lite-1996"),
                self._write_seed(root, "B", 1996, ext_item, "has, comma", ext_sha, "-ext-1996"),
                self._write_seed(root, "B", 1997, lite_item, "UPPER", lite_crlf_sha, "-lite-1997"),
                self._write_seed(root, "B", 1997, ext_item, "has, comma", ext_sha, "-ext-1997"),
            ]
            result, _ = B.run([("A", a_paths), ("B", b_paths)], lite, ext, root / "pooled.json",
                              reps=100, rng_seed=20261019, pool_ext=True)
            self.assertEqual([item["sha256"] for item in result["fixtures"]], [lite_sha, ext_sha])
            self.assertEqual(result["fixtures"][0]["sha256_crlf"], lite_crlf_sha)
            self.assertEqual(result["arms"]["A"]["n_prompts"], 2)
            self.assertEqual(result["arms"]["A"]["seeds"], [1996, 1997])
            self.assertAlmostEqual(result["arms"]["A"]["prompt_strict"]["mean"], 0.5)
            self.assertAlmostEqual(result["paired_differences"][0]["prompt_strict"]["mean_difference"], 0.5)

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
