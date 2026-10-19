import contextlib
import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.t64_quality import eval_ifeval_lite_v1 as E


class T(unittest.TestCase):
    def _fixture(self, path, count):
        items = []
        for i in range(count):
            items.append({"id": f"IFL-test-{i}", "key": f"test-{i}", "prompt": f"write lowercase {i}",
                          "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]})
        path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
        return items

    def _run(self, tmp, fixture, explicit_fixture=False):
        checkpoint, tokenizer = tmp / "checkpoint.pt", tmp / "tokenizer.json"
        checkpoint.write_bytes(b"checkpoint")
        tokenizer.write_bytes(b"tokenizer")
        out = tmp / ("out-custom" if explicit_fixture else "out-default")
        argv = ["eval_ifeval_lite_v1.py", "--checkpoint", str(checkpoint), "--checkpoint-sha256", "a" * 64,
                "--tokenizer", str(tokenizer), "--outdir", str(out), "--device", "cpu"]
        if explicit_fixture:
            argv += ["--fixture", str(fixture)]
        fake_torch = types.SimpleNamespace(device=lambda value: value)
        sha = lambda path: "a" * 64 if Path(path) == checkpoint else hashlib.sha256(Path(path).read_bytes()).hexdigest()
        with patch.object(E, "FIXTURE", fixture), patch.object(E.ev, "sha256", side_effect=sha), \
                patch.object(E.ev, "locked_tokenizer", return_value=object()), \
                patch.object(E.ev, "strict_checkpoint_model", return_value=(object(), {})), \
                patch.object(E.ev, "seeded_generate", side_effect=lambda *args: ("all lower", [1], "eos")), \
                patch.dict(sys.modules, {"torch": fake_torch}), patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()):
            E.main()
        return json.loads((out / "receipt.json").read_text(encoding="utf-8"))

    def test_default_receipt_fields_and_limit_remain_stable(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fixture = tmp / "lite.jsonl"
            self._fixture(fixture, 121)
            receipt = self._run(tmp, fixture)
            original_fields = {
                "schema", "n_prompts", "checkpoint_sha256", "checkpoint_path", "fixture_sha256",
                "tokenizer_sha256", "max_new_tokens", "seed", "temperature", "top_k", "result",
                "efficiency", "model_meta", "elapsed_seconds", "created_utc",
            }
            self.assertEqual(set(receipt) - {"fixture_path"}, original_fields)
            self.assertEqual(receipt["n_prompts"], 120)
            self.assertEqual(receipt["fixture_path"], str(fixture.resolve()))
            self.assertEqual(receipt["fixture_sha256"], hashlib.sha256(fixture.read_bytes()).hexdigest())

    def test_explicit_fixture_defaults_to_all_rows(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            fixture = tmp / "ext.jsonl"
            self._fixture(fixture, 3)
            receipt = self._run(tmp, fixture, explicit_fixture=True)
            self.assertEqual(receipt["n_prompts"], 3)
            self.assertEqual(receipt["fixture_path"], str(fixture.resolve()))


if __name__ == "__main__":
    unittest.main()
