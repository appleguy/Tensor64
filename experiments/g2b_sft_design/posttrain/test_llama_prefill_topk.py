import ctypes
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("llama_prefill_topk.py")


def load_scorer():
    fake_numpy = types.ModuleType("numpy")
    fake_torch = types.ModuleType("torch")
    with patch.dict(sys.modules, {"numpy": fake_numpy, "torch": fake_torch}):
        spec = importlib.util.spec_from_file_location(
            "llama_prefill_topk_tested", SCRIPT
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class ScorerBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = load_scorer()

    def test_context_params_match_w680_llama_abi(self):
        self.assertEqual(ctypes.sizeof(self.scorer.LlamaContextParams), 176)
        self.assertEqual(self.scorer.LlamaContextParams.kv_unified.offset, 149)
        self.assertEqual(ctypes.sizeof(self.scorer.LlamaModelParams), 80)
        self.assertEqual(self.scorer.LlamaModelParams.main_gpu.offset, 32)

    def test_batches_obey_token_and_sequence_limits(self):
        docs = [
            ("a", [0, 1, 2, 3]),
            ("b", [0, 4, 5]),
            ("c", [0, 6, 7, 8, 9]),
            ("d", [0, 10]),
        ]
        batches = list(self.scorer.iter_batches(docs, docs_per_decode=3, n_batch=6))
        self.assertEqual(
            [[doc_id for doc_id, _ in batch] for batch in batches],
            [["a", "b"], ["c", "d"]],
        )
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            self.assertLessEqual(sum(len(ids) - 1 for _, ids in batch), 6)

    def test_oversized_single_document_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exceeds --n-batch"):
            list(self.scorer.iter_batches([("large", [0, 1, 2, 3])], 2, 2))

    def test_jsonl_precision_flag_preserves_validation_tolerance(self):
        class Array:
            def tolist(self):
                return [[7]]

        records = [("doc", [1, 2], Array(), [[-1.23456789]])]
        precise = io.StringIO()
        self.scorer.write_results(precise, records, "jsonl", logprob_f32=True)
        self.assertEqual(json.loads(precise.getvalue())["top_lp"], [[-1.2345679]])

        default = io.StringIO()
        self.scorer.write_results(default, records, "jsonl")
        self.assertEqual(json.loads(default.getvalue())["top_lp"], [[-1.2346]])


if __name__ == "__main__":
    unittest.main()
