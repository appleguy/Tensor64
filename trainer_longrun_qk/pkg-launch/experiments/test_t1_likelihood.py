"""CPU checks with invented tokens and logits. No data downloads."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments import t1_likelihood as likelihood
from experiments.t1_arc_free import CHAT_PLAN, chat_identity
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


class TestChildLikelihood(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            step=12288, checkpoint=Path("parent/step-012288.pt"), tokenizer=Path("tokenizer"),
            smoke=True, batch_size=4, child=Path("child/reply.pt"), reply_arm="public-chat",
            reply_input=CHAT_PLAN, reply_input_pin=likelihood.CHAT_ARC_PAIRING,
        )
        self.parent_state = {
            "step": 12288,
            "revision": likelihood.CHAT_PARENT[0],
            "source_sha256": likelihood.CHAT_PARENT[1],
            "recipe": dict(
                name="T1", origin="random", engine=likelihood.ENGINE, tokenizer=likelihood.PYRA,
                vocab_size=16384, length=2048, pad=0, eos=1, bos=None, router="layer",
                source_mix="compass", study="t1.mix.control", branch="control", parent_branch="steady",
            ),
            "model": {"weight": "parent"},
        }
        tied = object()
        self.model = SimpleNamespace(config=SimpleNamespace(), load_state_dict=Mock(),
                                     lm_head=SimpleNamespace(weight=tied),
                                     model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=tied)),
                                     parameters=lambda: [tied])
        self.engine = SimpleNamespace(build=Mock(return_value=self.model))
        self.tok = SimpleNamespace(get_vocab_size=lambda: 16384, token_to_id=lambda _: 1)

    def invoke(self, *states):
        with (patch.object(likelihood, "checked", return_value=b"fake"),
              patch.object(likelihood, "Tokenizer", SimpleNamespace(from_str=lambda _: self.tok)),
              patch.object(likelihood.torch, "load", side_effect=states),
              patch.object(likelihood, "T1LM") as factory):
            lm, identity = likelihood.load(self.args, self.engine)
        self.assertIs(lm, factory.return_value)
        factory.assert_called_once_with(self.model, self.tok, context=2048, device="cpu", batch_size=4)
        return identity

    def child_state(self, **changes):
        adaptation = chat_identity(self.args.reply_arm, self.args.reply_input_pin)
        adaptation.update(changes)
        return dict(adaptation=adaptation, model={"weight": "child"},
                    parent=dict(step=self.args.step, revision=self.parent_state["revision"],
                                source=self.parent_state["source_sha256"], engine=likelihood.ENGINE,
                                tokenizer=likelihood.PYRA, checkpoint=str(self.args.checkpoint)),
                    optimizer={"state": {0: {"step": 84}}})

    def test_both_children_use_shared_loader_and_keep_parent_metadata(self):
        for arm in ("public-chat", "matched-qa2"):
            with self.subTest(arm=arm):
                self.args.reply_arm = arm
                child = self.child_state()
                identity = self.invoke(self.parent_state, child)
                self.assertEqual(identity["parent"]["step"], 12288)
                self.assertEqual(identity["parent"]["checkpoint"], str(self.args.checkpoint))
                self.assertEqual(identity["child"], dict(checkpoint=str(self.args.child), updates=84,
                                                        adaptation=child["adaptation"]))
                self.assertEqual(self.model.load_state_dict.call_args_list[-1].args, (child["model"],))
                self.assertTrue(self.model.load_state_dict.call_args_list[-1].kwargs["strict"])

    def test_parent_only_keeps_existing_identity(self):
        self.args.child = self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        identity = self.invoke(self.parent_state)
        self.assertEqual(identity["step"], 12288)
        self.assertEqual(identity["checkpoint"], str(self.args.checkpoint))
        self.assertNotIn("child", identity)
        self.model.load_state_dict.assert_called_once_with(self.parent_state["model"], strict=True)

    def test_rejects_wrong_cli_pin_or_parent_revision(self):
        pin = self.args.reply_input_pin
        self.args.reply_input_pin = "0" * 64
        with self.assertRaisesRegex(ValueError, "exact reply input pin"):
            likelihood.load(self.args, self.engine)
        self.args.reply_input_pin = pin
        self.args.step = 15872
        with self.assertRaisesRegex(ValueError, "verified 12288 parent"):
            likelihood.load(self.args, self.engine)
        self.args.step = 12288
        stale = dict(self.parent_state, revision="wrong")
        with (patch.object(likelihood, "checked", return_value=b"fake"),
              patch.object(likelihood, "Tokenizer", SimpleNamespace(from_str=lambda _: self.tok)),
              patch.object(likelihood.torch, "load", return_value=stale)):
            with self.assertRaisesRegex(ValueError, "Unexpected 12288 control parent"):
                likelihood.load(self.args, self.engine)
        self.engine.build.assert_not_called()

    def test_mismatched_child_arm_or_pairing_uses_shared_rejection(self):
        for mismatch in ({"arm": "matched-qa2"}, {"input_binding": {"pairing": "0" * 64}}):
            with self.subTest(mismatch=mismatch):
                with (patch.object(likelihood, "checked", return_value=b"fake"),
                      patch.object(likelihood, "Tokenizer", SimpleNamespace(from_str=lambda _: self.tok)),
                      patch.object(likelihood.torch, "load",
                                   side_effect=[self.parent_state, self.child_state(**mismatch)])):
                    with self.assertRaisesRegex(ValueError, "Paired child"):
                        likelihood.load(self.args, self.engine)

    def test_stock_arc_cli_defaults_and_parent_only_cli(self):
        common = ["score", "--step", "12288", "--checkpoint", "parent.pt",
                  "--tokenizer", "tokenizer", "--smoke"]
        reply = ["--child", "reply.pt", "--reply-arm", self.args.reply_arm,
                 "--reply-input", self.args.reply_input, "--reply-input-pin", self.args.reply_input_pin]
        panels = ["piqa", "hellaswag"]
        cases = (
            (common, list(likelihood.PANELS)),
            (common + reply, list(likelihood.ARC_TASKS)),
            (common + reply + ["--tasks", *panels], panels),
        )
        for flags, tasks in cases:
            with self.subTest(tasks=tasks), patch.object(sys, "argv", flags):
                with (patch.object(likelihood, "version", return_value="0.4.12"),
                      patch.object(likelihood, "load", return_value=(object(), {})) as load,
                      patch.object(likelihood, "smoke"), patch("builtins.print")):
                    likelihood.main(self.engine)
                self.assertEqual(load.call_args.args[0].tasks, tasks)


class TestPairedFlips(unittest.TestCase):
    def setUp(self):
        def row(i, acc, acc_norm):
            return dict(doc_id=i, doc_hash=f"doc-{i}", prompt_hash=f"prompt-{i}",
                        target_hash="gold", arguments=[["prompt", "choice"]], filter="none",
                        acc=acc, acc_norm=acc_norm)

        self.reference = {"samples": {"piqa": [row(0, 0, 1), row(1, 1, 0), row(2, 1, 1)]}}
        self.candidate = {"samples": {"piqa": [row(0, 1, 0), row(1, 0, 1), row(2, 1, 1)]}}
        self.panel = patch.dict(likelihood.PANELS, piqa=3)
        self.panel.start()
        self.addCleanup(self.panel.stop)

    def test_reports_raw_and_normalized_flips(self):
        self.assertEqual(likelihood.paired_flips(self.reference, self.candidate, "piqa"), {
            "acc": {"gained": [0], "lost": [1]},
            "acc_norm": {"gained": [1], "lost": [0]},
        })

    def test_same_doc_id_and_hashes_cannot_hide_changed_continuation(self):
        self.candidate["samples"]["piqa"][0]["arguments"][0][1] = "different choice"
        with self.assertRaisesRegex(ValueError, "matching piqa sample at doc_id 0"):
            likelihood.paired_flips(self.reference, self.candidate, "piqa")

    def test_rejects_partial_panel(self):
        self.candidate["samples"]["piqa"].pop()
        with self.assertRaisesRegex(ValueError, "full ordered piqa panel"):
            likelihood.paired_flips(self.reference, self.candidate, "piqa")
