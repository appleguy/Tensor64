import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from lm_eval.api.instance import Instance
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments.native_lm_eval import NativeLM
from n1data.matched import PACKING, VOCABS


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


class MatchedAnswersTest(unittest.TestCase):
    def test_load_matched_export_and_score_empty_prefix(self):
        for name, v in VOCABS.items():
            with self.subTest(name=name):
                env = dict(T64_DENSE_ARCH="s1", T64_VOCAB_SIZE=str(v.size))
                recipe = dict(data=dict(packing=PACKING, tokenizer=name, tokenizer_sha256=v.sha256,
                                        context=4), env=env, model=dict(commit="synthetic"))
                arm = dict(resolved=recipe, run_id=name, binding_sha="binding")
                state = dict(run_id=name, binding_sha="binding", env=env, model={})
                lib = SimpleNamespace(model=SimpleNamespace(CONTEXT=4, VOCAB=v.size, R1=lambda **kw: NextToken()))
                # Keep the actual tokenizer loader, trainer and disk out of this binding test.
                words = {str(i): i for i in range(v.size)}
                del words[str(v.lf)]
                words["\n"] = v.lf
                with patch("training.identity.check_arm", return_value=arm), \
                        patch("n1stack.manifest.file_sha256", return_value=v.sha256), \
                        patch("torch.load", return_value=state), \
                        patch("training.fit.load_trainer", return_value=lib), \
                        patch("experiments.native_lm_eval.Tokenizer") as reader:
                    reader.from_file.return_value = Tokenizer(WordLevel(words))
                    model = NativeLM.from_export("arm", "l1", "export", "map", device="cpu")
                    self.assertEqual(model.tokenizer_name, "tensor64-" + v.sha256)
                    self.assertTrue(model.loglikelihood(requests(("", str(v.eos + 1))))[0][1])
                    reader.from_str.return_value = reader.from_file.return_value
                    with patch("experiments.native_lm_eval.subprocess.check_output",
                               return_value=v.sha256.encode()) as digest:
                        model = NativeLM.from_export("arm", "l1", "export", b"{}", device="cpu")
                        digest.assert_called_once_with(["zhash", "-"], input=b"{}")
                        reader.from_str.assert_called_once_with("{}")
                        self.assertEqual(model.eot_token_id, v.eos)
                    lib.model.VOCAB = 2048
                    with self.assertRaisesRegex(ValueError, "model vocabulary"):
                        NativeLM.from_export("arm", "l1", "export", "map", device="cpu")

    def test_eos_lf_and_cap_are_map_specific(self):
        for name, vocab in VOCABS.items():
            with self.subTest(name=name):
                # Every string and token assignment here is invented, except the reserved IDs.
                words = {"<pad>": 0, "<eos>": vocab.eos, "\n": vocab.lf, "a": 8,
                         "b": 9, "c": 10, ".\n": 11, "d": 12, "<role>": 13}
                if vocab.bos is not None:
                    words["<bos>"] = vocab.bos
                tok = Tokenizer(WordLevel(words, unk_token="<pad>"))
                tok.pre_tokenizer = Whitespace()
                tok.add_special_tokens(["<role>"])

                class Scripted(torch.nn.Module):
                    def forward(self, ids, segment, pos):
                        torch.testing.assert_close(segment, torch.where(ids == 0, -1, 0))
                        nxt = torch.full_like(ids, vocab.eos)
                        for src, dst in ((8, 9), (10, 11), (12, 13), (13, 13)):
                            nxt[ids == src] = dst
                        return (torch.nn.functional.one_hot(nxt, vocab.lf + 1).float(),)

                lm = NativeLM(Scripted(), tok, context=4, device="cpu", batch_size=3, vocab=vocab)
                self.assertEqual(lm.prefix_token_id, vocab.eos)
                self.assertEqual(lm.first_line(["a", "a c", "d", "b"], 2), [
                    dict(text="b", tokens=[9], stop=vocab.eos, reason="eos"),
                    dict(text=".", tokens=[], stop=11, reason="lf"),
                    dict(text="<role> <role>", tokens=[13, 13], stop=None, reason="cap"),
                    dict(text="", tokens=[], stop=vocab.eos, reason="eos")])
                with self.assertRaisesRegex(ValueError, "room"):
                    lm.first_line(["a b c"], 3)
                with self.assertRaisesRegex(ValueError, "reserved"):
                    lm.tok_encode("unknown")

    def test_wrong_tokenizer_or_export_rejected_before_model_load(self):
        vocab = VOCABS["klm4k"]
        recipe = dict(data=dict(packing=PACKING, tokenizer="klm4k", tokenizer_sha256=vocab.sha256),
                      env=dict(T64_DENSE_ARCH="s1", T64_VOCAB_SIZE="4100"))
        arm = dict(resolved=recipe, run_id="arm", binding_sha="binding")
        state = dict(run_id="arm", binding_sha="binding", env=dict(T64_VOCAB_SIZE="16384"))
        with patch("training.identity.check_arm", return_value=arm), \
                patch("n1stack.manifest.file_sha256", side_effect=[VOCABS["pyra16k"].sha256, vocab.sha256]), \
                patch("torch.load", return_value=state) as load:
            with self.assertRaisesRegex(ValueError, "Tokenizer differs"):
                NativeLM.from_export("arm", "l1", "export", "other")
            load.assert_not_called()
            with self.assertRaisesRegex(ValueError, "vocabulary size"):
                NativeLM.from_export("arm", "l1", "export", "klm")


class MatchedScoreTest(unittest.TestCase):
    def test_arc_full_ordered_zeroshot(self):
        from experiments.matched_score import stock_arc
        lm = object()
        records = {task: [{"doc_id": i} for i in range(n)]
                   for task, n in (("arc_easy", 2376), ("arc_challenge", 1172))}
        with patch("lm_eval.simple_evaluate", return_value={"samples": records}) as score:
            self.assertIs(stock_arc(lm)["samples"], records)
            score.assert_called_once_with(model=lm, tasks=["arc_easy", "arc_challenge"],
                                          num_fewshot=0, log_samples=True)
            records["arc_easy"][0], records["arc_easy"][1] = records["arc_easy"][1], records["arc_easy"][0]
            with self.assertRaisesRegex(ValueError, "ordered arc_easy"):
                stock_arc(lm)

    def test_byte_pooled_likelihood_and_split_boundary(self):
        from experiments.matched_score import likelihood
        import math
        lm = SimpleNamespace(tok_encode=lambda s: list(s), max_length=5,
                             tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(ids)))
        requests = [(None, ["a"], [" ", "é"]), (None, ["b"], ["x"])]
        scores = [(-3 * math.log(2), True), (-2 * math.log(2), False)]
        cases = [dict(doc=3, start=0, end=4, context="a", continuation=" é"),
                 dict(doc=7, start=2, end=4, context="b", continuation="x")]
        with patch.object(lm, "_loglikelihood_tokens", create=True, return_value=scores) as run:
            result = likelihood(lm, cases)
            run.assert_called_once_with(requests)
        self.assertEqual(result["bytes"], 4)
        self.assertAlmostEqual(result["bits_per_byte"], 1.25)
        self.assertEqual(result["records"][0]["pieces"], 2)
        lm.batch_size = 1
        timing = []
        with patch.object(lm, "_loglikelihood_tokens", create=True, side_effect=[[s] for s in scores]) as run, \
                patch("experiments.matched_score.time.perf_counter", side_effect=[1., 3., 5., 6.]):
            self.assertEqual(likelihood(lm, cases, timing=timing), result)
            self.assertEqual([c.args[0] for c in run.call_args_list], [[r] for r in requests])
        self.assertEqual(timing, [dict(first=1, count=1, seconds=1., bytes=1)])
        lm.tok_encode = lambda s: [s]
        with self.assertRaisesRegex(ValueError, "split"):
            likelihood(lm, cases)

    def test_merged_lf_and_cap_count_one_piece_each(self):
        from experiments.matched_score import answers
        lm = SimpleNamespace(first_line=lambda seq, cap: [
            dict(text="done.", tokens=[7], stop=9, reason="lf"),
            dict(text="x", tokens=[5] * cap, stop=None, reason="cap")])
        rows = answers(lm, ["one", "two"])
        self.assertEqual([(r["id"], r["length"]) for r in rows], [(0, 2), (1, 40)])


if __name__ == "__main__":
    unittest.main()
