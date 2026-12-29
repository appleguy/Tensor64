"""CPU checks with invented tokens and logits. No data downloads."""
from types import SimpleNamespace
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments.t1_likelihood import T1LM


class Toy(torch.nn.Module):
    def forward(self, ids, use_cache):
        assert not use_cache
        self.seen = ids.tolist()
        return SimpleNamespace(logits=4.0 * torch.nn.functional.one_hot((ids + 1) % 12, 12))


class TestT1(unittest.TestCase):
    def setUp(self):
        tok = Tokenizer(WordLevel({"pad": 0, "end": 1, "foo": 8, "bar": 9, "baz": 10}))
        tok.pre_tokenizer = Whitespace()
        self.toy = Toy()
        self.lm = T1LM(self.toy, tok, device="cpu", batch_size=2, context=3)

    def test_clipping_eos_and_scoring(self):
        lm = self.lm
        self.assertEqual(lm.tok_encode("foo bar"), [8, 9])
        self.assertEqual(lm.prefix_token_id, 1)
        scores = lm._loglikelihood_tokens([(None, [10, 9, 8], [9, 10]), (None, [], [8])])
        self.assertEqual(self.toy.seen, [[9, 8, 9], [1, 0, 0]])
        self.assertEqual([s[1] for s in scores], [True, False])
        self.assertAlmostEqual(scores[0][0], 2 * float(torch.tensor([4.] + [0.] * 11).log_softmax(0)[0]), places=5)
        self.assertEqual(lm.counts, dict(choices=2, clipped=1, removed_tokens=1, overflow=0))

    def test_reserved_and_overflow(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.lm.tok_encode("foo end")
        with self.assertRaisesRegex(ValueError, "Continuation exceeds"):
            self.lm._loglikelihood_tokens([(None, [8], [9] * 4)])
        self.assertEqual(self.lm.counts["overflow"], 1)
