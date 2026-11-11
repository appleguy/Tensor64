import math
import unittest

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.eval_stream import score_document, summarize


class Uniform(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, left_ctx=None):
        self.calls += 1
        return torch.zeros((*x.shape, 12), device=x.device), None


class TestEvalStream(unittest.TestCase):
    def test_scores_every_content_token_once_across_windows(self):
        vocab = {f"<|t64_{i}|>": i for i in range(9)}
        vocab.update({"a": 9, "b": 10, "c": 11})
        tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        model = Uniform()
        r = score_document(model, tok, "abcabcabc", "cpu", context=2)
        self.assertEqual(model.calls, 5)  # ceil(9 / 2), not 8 sliding forwards
        self.assertEqual((r["tokens"], r["bytes"]), (9, 9))
        self.assertAlmostEqual(r["nll_nats"], 9 * math.log(12), places=5)
        totals = summarize([{**r, "family": x} for x in ("fineweb", "tinystories", "instruct")])
        self.assertAlmostEqual(totals["fineweb"]["val_nll_per_byte"], math.log(12), places=5)
        self.assertAlmostEqual(totals["fineweb"]["val_nll_per_token"] * totals["fineweb"]["tokens_per_byte"], totals["fineweb"]["val_nll_per_byte"])
        self.assertAlmostEqual(totals["mixture"]["val_nll_per_byte"], math.log(12), places=5)
        self.assertAlmostEqual(sum(totals["mixture"]["family_weights"].values()), 1.0)
        model = Uniform()
        sliding = score_document(model, tok, "abcabcabc", "cpu", context=2, stride=1)
        self.assertEqual(model.calls, 9)
        self.assertAlmostEqual(sliding["nll_nats"], r["nll_nats"], places=5)
        with self.assertRaisesRegex(ValueError, "stride"):
            score_document(model, tok, "abc", "cpu", context=2, stride=3)
        with self.assertRaises(ValueError):
            summarize([{**r, "family": "fineweb"}])


if __name__ == "__main__":
    unittest.main()
