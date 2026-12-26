import unittest

import torch
from lm_eval.api.instance import Instance
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments.native_lm_eval import NativeLM


class NextToken(torch.nn.Module):
    def forward(self, ids, segment, pos):
        expected_segment = torch.where(ids == 0, -1, 0)
        expected_segment[:, 0] = 0  # An explicit EOS prefix is live.
        torch.testing.assert_close(segment, expected_segment)
        torch.testing.assert_close(pos, torch.arange(ids.shape[1]).expand_as(ids))
        return (4.0 * torch.nn.functional.one_hot((ids + 1) % 6, 6),)


def requests(*pairs):
    return [Instance("loglikelihood", {}, pair, index) for index, pair in enumerate(pairs)]


class NativeLikelihoodTest(unittest.TestCase):
    def setUp(self):
        tok = Tokenizer(WordLevel({"<eos>": 0, "a": 1, "b": 2, "c": 3, "ab": 4, "?": 5}, unk_token="?"))
        tok.pre_tokenizer = Whitespace()
        self.lm = NativeLM(NextToken(), tok, context=3, device="cpu", batch_size=4)
        self.correct_logprob = float(torch.tensor([4.0, 0, 0, 0, 0, 0]).log_softmax(0)[0])

    def test_order_padding_prefix_and_greedy(self):
        got = self.lm.loglikelihood(requests(("a ", "b c"), ("", "a"), ("a b", " a")))
        self.assertEqual([greedy for _, greedy in got], [True, True, False])
        for (score, _), expected in zip(got, [2 * self.correct_logprob, self.correct_logprob,
                                                self.correct_logprob - 4], strict=True):
            self.assertAlmostEqual(score, expected, places=6)

    def test_left_truncation_preserves_all_continuation_targets(self):
        [(score, greedy)] = self.lm.loglikelihood(requests(("a a b a", " b c ab")))
        self.assertTrue(greedy)
        self.assertAlmostEqual(score, 3 * self.correct_logprob, places=6)

    def test_rejects_split_token(self):
        with self.assertRaisesRegex(ValueError, "not a token prefix"):
            self.lm.loglikelihood(requests(("a", "b")))

    def test_rejects_overlong_continuation(self):
        with self.assertRaisesRegex(ValueError, "exceeds native context"):
            self.lm.loglikelihood(requests(("a", " b c ab ?")))


if __name__ == "__main__":
    unittest.main()
