import math
import unittest

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.eval_stream import score_document, summarize


class Uniform(torch.nn.Module):
    def forward(self, x, left_ctx=None):
        return torch.zeros((*x.shape, 12), device=x.device), None


class TestEvalStream(unittest.TestCase):
    def test_scores_every_content_token_once_across_windows(self):
        vocab = {f"<|t64_{i}|>": i for i in range(9)}
        vocab.update({"a": 9, "b": 10, "c": 11})
        tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        r = score_document(Uniform(), tok, "abcabcabc", "cpu", context=2)
        self.assertEqual((r["tokens"], r["bytes"]), (9, 9))
        self.assertAlmostEqual(r["nll_nats"], 9 * math.log(12), places=5)
        totals = summarize([{**r, "family": x} for x in ("fineweb", "tinystories", "instruct")])
        self.assertAlmostEqual(totals["fineweb"]["val_nll_per_byte"], math.log(12), places=5)
        self.assertAlmostEqual(totals["fineweb"]["val_nll_per_token"] * totals["fineweb"]["tokens_per_byte"], totals["fineweb"]["val_nll_per_byte"])
        with self.assertRaises(ValueError):
            summarize([{**r, "family": "fineweb"}])


if __name__ == "__main__":
    unittest.main()
