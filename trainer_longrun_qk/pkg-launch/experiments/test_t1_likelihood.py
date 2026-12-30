"""CPU checks with invented tokens and logits. No data downloads."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from experiments import t1_arc_free as reply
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

    def test_primary_rejects_adaptation_and_mix_selection(self):
        for step in (2048, 4096):
            self.args.step = step
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "unadapted"):
                likelihood.child_path(self.args)
            with self.assertRaises(ValueError):
                likelihood.endpoint(step, "control")

    def test_primary_checks_step_and_lineage(self):
        self.args.child = self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        recipe = self.parent_state["recipe"]
        del recipe["branch"], recipe["parent_branch"]
        recipe.update(study="t1.pretraining.compass",
                      rows=dict(fineweb=58, dclm=48, cosmopedia=14, finephrase=8))
        revision, source = likelihood.PRIMARY_PIN
        self.parent_state.update(revision=revision, source_sha256=source)
        self.args.branch = "primary"
        for step, wrong_step in ((2048, 4096), (4096, 2048)):
            self.args.step = self.parent_state["step"] = step
            identity = self.invoke(self.parent_state)
            self.assertEqual((identity["branch"], identity["step"]), ("primary", step))
            for changed in (dict(step=wrong_step), dict(source_sha256="wrong"),
                            dict(recipe=dict(recipe, branch="control")), dict(recipe=dict(recipe, rows={}))):
                with self.subTest(step=step, changed=changed), self.assertRaises(ValueError):
                    self.invoke(dict(self.parent_state, **changed))

    def child_state(self, **changes):
        if self.args.reply_arm == reply.QUARTER_ARM:
            adaptation = reply.quarter_identity(self.args.quarter_stream_pin, self.args.reply_input_pin)
        elif self.args.reply_arm == reply.CLEAN_ARM:
            adaptation = reply.clean_identity(self.args.clean_stream_pin, self.args.reply_input_pin)
        else:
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

    def test_later_matched_qa2_parent(self):
        self.args.step = 15872
        self.args.checkpoint = Path("parent/step-015872.pt")
        self.args.reply_arm = "matched-qa2"
        rev, pin, _ = reply.MIX_PARENTS[self.args.step]
        self.parent_state.update(step=self.args.step, revision=rev, source_sha256=pin)
        self.parent_state["recipe"].update(study="t1.mix.span2048", branch="span2048",
                                           parent_branch="control", train_span=2048)
        child = self.child_state()
        ident = self.invoke(self.parent_state, child)
        self.assertEqual(ident["parent"]["step"], 15872)
        self.assertEqual(ident["child"]["updates"], 84)
        for key, value in (("train_span", 128), ("parent_branch", "steady"), ("branch", "control")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                reply.check_mix_parent(dict(self.parent_state, recipe=dict(
                    self.parent_state["recipe"], **{key: value})), 15872)
        with self.assertRaisesRegex(ValueError, "Unexpected 15872"):
            self.invoke(dict(self.parent_state, source_sha256=likelihood.CHAT_PARENT[1]), child)
        with patch.object(self.args, "reply_input_pin", "a"*64), self.assertRaises(ValueError):
            likelihood.child_path(self.args)
        with patch.object(self.args, "reply_arm", "short"), self.assertRaises(ValueError):
            likelihood.child_path(self.args)

    def span_parent(self, branch):
        self.args.step = reply.SPAN_STEP
        self.args.branch = branch
        self.args.checkpoint = Path(f"parent/{branch}/step-013824.pt")
        self.args.reply_arm = "matched-qa2"
        rev, pin, expected = reply.SPAN_PARENTS[branch]
        self.parent_state.update(step=self.args.step, revision=rev, source_sha256=pin,
                                 recipe=dict(self.parent_state["recipe"], **expected))

    def test_13824_likelihood_checks_both_branch_pins(self):
        for branch in ("span128", "span2048"):
            with self.subTest(branch=branch):
                self.span_parent(branch)
                child = self.child_state()
                with patch.object(likelihood, "check_mix_parent", wraps=reply.check_mix_parent) as check:
                    self.assertEqual(self.invoke(self.parent_state, child)["parent"]["branch"], branch)
                    check.assert_called_once_with(self.parent_state, 13824)
                with self.assertRaisesRegex(ValueError, "Unexpected 13824"):
                    self.invoke(dict(self.parent_state, source_sha256="bad"), child)
                for key, value in (("source_mix", "wiki8"), ("train_span", 512), ("length", 128),
                                   ("parent_branch", "steady"), ("study", "t1.mix.control"), ("branch", None)):
                    bad = dict(self.parent_state, recipe=dict(self.parent_state["recipe"], **{key: value}))
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unexpected 13824"):
                        reply.check_mix_parent(bad, 13824)
        for selection in (None, "span128"):
            with patch.object(self.args, "branch", selection), self.assertRaisesRegex(ValueError, "branch|endpoint"):
                self.invoke(self.parent_state, self.child_state())
        self.args.reply_arm = reply.PROMPT25_ARM
        with self.assertRaisesRegex(ValueError, "matched QA2"):
            likelihood.child_path(self.args)
        self.args.reply_arm = "matched-qa2"
        self.args.reply_input_pin = "a" * 64
        with self.assertRaisesRegex(ValueError, "exact reply input pin"):
            likelihood.child_path(self.args)
        self.args.child = None
        self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        self.assertEqual(self.invoke(self.parent_state)["branch"], "span2048")

    def test_13824_reply_entry_requires_and_matches_selected_branch(self):
        self.span_parent("span128")
        argv = ["t1_arc_free", "--step", "13824", "--fit", "matched-qa2", "--chat", "chat",
                "--reply-input", CHAT_PLAN, "--reply-input-pin", reply.CHAT_ARC_PAIRING,
                "--engine", "engine", "--tokenizer", "tokenizer",
                "--checkpoint", "parent.pt", "--trainer", "trainer",
                "--qa", "qa", "--preflight"]
        self.model.eval = Mock(return_value=self.model)
        with (patch.object(reply, "source", return_value=self.engine) as source,
              patch.object(reply, "checked", return_value=b"fake"),
              patch.object(reply, "Tokenizer", SimpleNamespace(from_str=lambda _: self.tok)),
              patch.object(reply.torch, "load", return_value=self.parent_state),
              patch.object(reply, "adapt") as adapt):
            with patch.object(sys, "argv", argv), patch.object(sys, "stderr") as error:
                with self.assertRaises(SystemExit):
                    reply.main()
                self.assertIn("requires --branch", "".join(c.args[0] for c in error.write.call_args_list))
            with patch.object(sys, "argv", argv + ["--branch", "span2048"]):
                with self.assertRaisesRegex(ValueError, "differs from --branch"):
                    reply.main()
            with patch.object(sys, "argv", argv + ["--branch", "span128"]):
                reply.main()
            adapt.assert_called_once()
            self.assertTrue(all(c.args[1] == "v6_throughput" for c in source.call_args_list))
            for flag in ("--native", "--panel"):
                with (patch.object(sys, "argv", argv + ["--branch", "span128", flag, "unused"]),
                      patch.object(sys, "stderr"), self.assertRaises(SystemExit)):
                    reply.main()
            adapt.assert_called_once()

    def test_training_only_crosses_old_panel_boundary(self):
        args = SimpleNamespace(fit="full", init=None, step=6144, checkpoint=Path("parent.pt"),
                               qa=Path("qa"), trainer=Path("trainer"), fanout=4,
                               preflight=False, output=Mock())
        stream = Mock()
        stream.__enter__ = Mock(return_value=stream)
        stream.__exit__ = Mock(return_value=False)
        args.output.__truediv__ = Mock(return_value=SimpleNamespace(open=lambda _: stream))
        trainer = Mock()
        trainer.training_data.return_value = ([], dict(seed=1, updates=129))
        original_update = trainer.update

        def fit(net, batches):
            trainer.update(net, None, None, None, 128, 129)
            return Mock(), dict(step_ce_aux_norm=[0]*129)

        trainer.fit.side_effect = fit
        with (patch.object(reply, "source", return_value=trainer),
              patch.object(reply, "checked", return_value=b"qa") as checked,
              patch.object(reply, "ResponseModel"), patch.object(reply, "reader") as reader,
              patch.object(reply, "free") as free, patch.object(reply.torch, "save"),
              patch.object(reply.json, "dump") as report):
            reply.adapt(args, self.parent_state, Mock(), None, "cpu")
        checked.assert_called_once_with(args.qa, reply.QA2)
        original_update.assert_called_once()
        reader.assert_not_called()
        free.assert_not_called()
        self.assertEqual(set(report.call_args.args[0]), {"parent", "adaptation", "training"})

    def test_13824_evaluate_validates_parent_before_opening_reader(self):
        self.span_parent("span128")
        with patch.object(reply, "reader") as reader:
            with patch.object(self.args, "branch", "span2048"), self.assertRaisesRegex(
                    ValueError, "differs from --branch"):
                reply.evaluate(self.args, self.parent_state, None, self.tok, None, "cpu")
            with self.assertRaisesRegex(ValueError, "Unexpected 13824"):
                reply.evaluate(self.args, dict(self.parent_state, source_sha256="bad"),
                               None, self.tok, None, "cpu")
            self.args.base, self.args.broad = Path("base"), None
            with self.assertRaisesRegex(ValueError, "--child requires --base and --broad"):
                reply.evaluate(self.args, self.parent_state, None, self.tok, None, "cpu")
            reader.assert_not_called()

    def test_13824_child_uses_only_selected_broad64_comparator(self):
        self.span_parent("span2048")
        self.args.base, self.args.broad, self.args.output = map(Path, ("base", "broad", "output"))
        self.args.preflight = False
        pin = reply.SPAN_BROAD["span2048"]
        checkpoint = {key: self.parent_state[key] for key in ("step", "revision", "source_sha256")}
        broad = dict(checkpoint=checkpoint, records=[], policy={})
        base = SimpleNamespace(PROMPTS="panel-pin", generate=Mock(return_value=[]))
        with (patch.object(reply, "source", return_value=base),
              patch.object(reply, "checked", return_value=json.dumps(broad).encode()) as checked,
              patch.object(reply, "load_child", return_value={}) as load_child,
              patch.object(reply, "free", return_value={"counts": {}}),
              patch.object(reply, "write_report"),
              patch.object(reply.Path, "mkdir"), patch.object(reply.Path, "open"),
              patch.object(reply.json, "dump") as dump):
            reply.child_eval(self.args, self.parent_state, {}, None, [], [], [], self.tok)
            checked.assert_called_once_with(self.args.broad, pin)
            self.assertEqual(dump.call_args.args[0]["comparator_zhash"], pin)
            checked.return_value = json.dumps(dict(broad, checkpoint=dict(checkpoint, revision="bad"))).encode()
            load_child.reset_mock()
            with self.assertRaisesRegex(ValueError, "control and checkpoint differ"):
                reply.child_eval(self.args, self.parent_state, {}, None, [], [], [], self.tok)
            load_child.assert_not_called()
            checked.reset_mock()
            checked.side_effect = ValueError("Unexpected input at broad")
            with self.assertRaisesRegex(ValueError, "Unexpected input at broad"):
                reply.child_eval(self.args, self.parent_state, {}, None, [], [], [], self.tok)
            checked.assert_called_once_with(self.args.broad, pin)
            self.span_parent("span128")
            with patch.dict(reply.SPAN_BROAD, clear=True):
                checked.reset_mock()
                with self.assertRaisesRegex(ValueError, "No pinned Broad64 comparator"):
                    reply.child_eval(self.args, self.parent_state, {}, None, [], [], [], self.tok)
                checked.assert_not_called()

    def test_clean_child_stock_binding(self):
        self.args.reply_arm = reply.CLEAN_ARM
        self.args.reply_input = reply.CLEAN_PLAN
        self.args.clean_stream_pin = "a" * 64
        self.args.reply_input_pin = "b" * 64
        child = self.child_state()
        identity = self.invoke(self.parent_state, child)
        self.assertEqual(identity["parent"]["step"], 12288)
        self.assertEqual(identity["child"]["adaptation"], child["adaptation"])
        self.args.clean_stream_pin = "c" * 64
        with self.assertRaisesRegex(ValueError, "Paired child input differs"):
            self.invoke(self.parent_state, child)
        self.args.clean_stream_pin = None
        with self.assertRaisesRegex(ValueError, "clean-stream-pin"):
            likelihood.child_path(self.args)

    def test_quarter_child_requires_its_stream_and_mixed_pairing(self):
        self.args.reply_arm = reply.QUARTER_ARM
        self.args.reply_input = reply.QUARTER_PLAN
        self.args.quarter_stream_pin = "a" * 64
        self.args.reply_input_pin = "b" * 64
        child = self.child_state()
        identity = self.invoke(self.parent_state, child)
        self.assertEqual(identity["parent"]["step"], 12288)
        self.assertEqual(identity["child"]["adaptation"]["input_binding"]["base_pairing"], reply.CHAT_ARC_PAIRING)

        for key in ("quarter_stream_pin", "reply_input_pin"):
            with self.subTest(key=key), patch.object(self.args, key, "c" * 64):
                with self.assertRaisesRegex(ValueError, "Paired child input differs"):
                    self.invoke(self.parent_state, child)
        self.args.quarter_stream_pin = None
        with self.assertRaisesRegex(ValueError, "quarter-stream-pin"):
            likelihood.child_path(self.args)

    def test_parent_only_keeps_existing_identity(self):
        self.args.child = self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        identity = self.invoke(self.parent_state)
        self.assertEqual(identity["step"], 12288)
        self.assertEqual(identity["checkpoint"], str(self.args.checkpoint))
        self.assertNotIn("child", identity)
        self.model.load_state_dict.assert_called_once_with(self.parent_state["model"], strict=True)

    def test_qa2_uses_saved_adaptation_and_rejects_cross_swaps(self):
        child = self.child_state()
        self.args.reply_arm = "short"
        with self.assertRaisesRegex(ValueError, "without chat inputs"):
            likelihood.child_path(self.args)
        self.args.reply_input = self.args.reply_input_pin = None
        for arm in ("short", "short-kd", "uniform", "uniform-kd"):
            base = arm.removesuffix("-kd")
            other = base if arm != base else base + "-kd"
            self.args.child = Path(f"t1-12288-{arm}-20261229/reply.pt")
            trainer, targets = (reply.UNIFORM_TRAINER, 119714) if base == "uniform" else (reply.TRAINER, 34204)
            recipe = dict(arm=arm, stream=reply.QA2, trainer=trainer,
                          turns=2596, targets=targets, updates=325)
            if arm != base:
                recipe["teacher"] = dict(reply.TEACHER, control_job=f"t1-12288-{base}-20261229")
            child["adaptation"] = recipe
            child["optimizer"]["state"][0]["step"] = 325
            self.args.reply_arm = arm
            identity = self.invoke(self.parent_state, child)
            self.assertEqual(identity["child"]["adaptation"], recipe)
            if arm == base:
                with self.assertRaisesRegex(ValueError, "Unexpected teacher"):
                    self.invoke(self.parent_state, dict(child, adaptation=dict(recipe, teacher=reply.TEACHER)))
            self.args.reply_arm = other
            with self.assertRaisesRegex(ValueError, "Unexpected reply arm"):
                self.invoke(self.parent_state, child)
        self.args.step = 12800
        with self.assertRaisesRegex(ValueError, "12288 parent"):
            likelihood.child_path(self.args)

    def test_wiki8_requires_its_own_base_checkpoint(self):
        self.args.branch = "wiki8"
        with self.assertRaisesRegex(ValueError, "without a bound reply child"):
            likelihood.child_path(self.args)
        self.args.child = self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        recipe = dict(self.parent_state["recipe"], study="t1.mix.wiki8", source_mix="wiki8",
                      branch="wiki8", parent_branch="steady")
        self.assertEqual(self.invoke(dict(self.parent_state, recipe=recipe))["source_mix"], "wiki8")
        for change in (dict(branch="control"), dict(parent_branch="cool"), dict(source_mix="compass")):
            with self.assertRaisesRegex(ValueError, "Unexpected T1 mix endpoint"):
                self.invoke(dict(self.parent_state, recipe=dict(recipe, **change)))

    def test_span_forks_are_disambiguated_by_recipe_at_equal_context(self):
        self.args.child = self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        for step in (12800, 13824):
            self.args.step, self.args.branch = step, None
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "--branch"):
                self.invoke(self.parent_state)
            for span, other in ((128, 2048), (2048, 128)):
                with self.subTest(step=step, span=span):
                    arm = f"span{span}"
                    recipe = dict(self.parent_state["recipe"], branch=arm, study=f"t1.mix.{arm}",
                                  train_span=span, parent_branch="control")
                    state = dict(self.parent_state, step=step, recipe=recipe)
                    self.args.branch = arm
                    result = self.invoke(state)
                    self.assertEqual((result["step"], result["branch"], result["train_span"], result["length"]),
                                     (step, arm, span, 2048))
                    for change in ({"train_span": other}, {"parent_branch": "steady"},
                                   {"study": f"t1.mix.span{other}"}, {"length": 128}):
                        with self.assertRaisesRegex(ValueError, "Unexpected T1 mix endpoint"):
                            self.invoke(dict(state, recipe=dict(recipe, **change)))
                    with self.assertRaisesRegex(ValueError, "Unexpected T1 mix endpoint"):
                        self.invoke(dict(state, step=step - 512))
                    self.args.branch = f"span{other}"
                    with self.assertRaisesRegex(ValueError, "Unexpected T1 mix endpoint"):
                        self.invoke(state)

    def test_unique_endpoints_and_reply_restriction(self):
        self.assertEqual(likelihood.endpoint(15872)["train_span"], 2048)
        self.assertEqual(likelihood.endpoint(12288)["branch"], "control")
        for step in (12288, 15872):
            with self.assertRaisesRegex(ValueError, "--branch"):
                likelihood.endpoint(step, "span128")
        for step in (12800, 13824):
            self.args.step, self.args.branch = step, "span128"
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "verified 12288 parent"):
                self.invoke(self.parent_state)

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
        chat_flags = ["--child", "reply.pt", "--reply-arm", self.args.reply_arm,
                 "--reply-input", self.args.reply_input, "--reply-input-pin", self.args.reply_input_pin]
        clean = ["--child", "clean/reply.pt", "--reply-arm", reply.CLEAN_ARM,
                 "--reply-input", reply.CLEAN_PLAN, "--clean-stream-pin", "a" * 64,
                 "--reply-input-pin", "b" * 64]
        quarter = ["--child", "quarter/reply.pt", "--reply-arm", reply.QUARTER_ARM,
                   "--reply-input", reply.QUARTER_PLAN, "--quarter-stream-pin", "a" * 64,
                   "--reply-input-pin", "b" * 64]
        panels = ["piqa", "hellaswag"]
        cases = (
            (common, list(likelihood.PANELS)),
            (common + chat_flags, list(likelihood.ARC_TASKS)),
            (common + chat_flags + ["--tasks", *panels], panels),
            (common + clean + ["--tasks", *panels], panels),
            (common + quarter, list(likelihood.ARC_TASKS)),
        )
        for flags, tasks in cases:
            with self.subTest(tasks=tasks), patch.object(sys, "argv", flags):
                with (patch.object(likelihood, "version", return_value="0.4.12"),
                      patch.object(likelihood, "load", return_value=(object(), {})) as load,
                      patch.object(likelihood, "smoke"), patch("builtins.print")):
                    likelihood.main(self.engine)
                self.assertEqual(load.call_args.args[0].tasks, tasks)

    def test_stock_taper1351_checks_recipe_and_training_pin(self):
        self.args.step = 13824
        self.args.branch = "taper2048"
        self.args.child = self.args.reply_arm = self.args.reply_input = self.args.reply_input_pin = None
        revision = "54215f92bd387daba198502e7d86028caa246485"
        source = "a0d79963508ac42bf53905c33bdddb23bc6bb2f2c60fb66d99970ee6abe5efc5"
        recipe = dict(self.parent_state["recipe"], study="t1.mix.taper2048", branch="taper2048",
                      parent_branch="span2048", source_mix="compass", train_span=2048, schedule="linear",
                      schedule_start=13312, schedule_end=13824, final_lr=8e-5)
        state = dict(self.parent_state, step=13824, recipe=recipe, revision=revision, source_sha256=source)
        identity = self.invoke(state)
        self.assertEqual((identity["branch"], identity["length"], identity["source"]),
                         ("taper2048", 2048, source))
        for changes in ({"revision": "wrong"}, {"source_sha256": "wrong"},
                        {"recipe": dict(recipe, parent_branch="control")},
                        {"recipe": dict(recipe, schedule_start=12800)}):
            with self.subTest(changes=changes), self.assertRaisesRegex(
                    ValueError, "Unexpected.*(lineage|endpoint)"):
                self.invoke(dict(state, **changes))
        self.args.child = Path("reply.pt")
        self.args.reply_arm = "matched-qa2"
        self.args.reply_input = CHAT_PLAN
        self.args.reply_input_pin = reply.CHAT_ARC_PAIRING
        with self.assertRaisesRegex(ValueError, "base checkpoint"):
            likelihood.child_path(self.args)

    def test_span13824_cli_uses_the_same_four_public_tasks(self):
        tasks = ["arc_easy", "arc_challenge", "hellaswag", "piqa"]
        for step, arms in (("12800", ("span128", "span2048")),
                           ("13824", ("span128", "span2048", "taper2048"))):
            for arm in arms:
                argv = ["score", "--step", step, "--branch", arm, "--checkpoint", "base.pt",
                        "--tokenizer", "tokenizer", "--smoke"]
                with (self.subTest(step=step, arm=arm), patch.object(sys, "argv", argv),
                      patch.object(likelihood, "version", return_value="0.4.12"),
                      patch.object(likelihood, "load", return_value=(object(), {})) as load,
                      patch.object(likelihood, "smoke"), patch("builtins.print")):
                    likelihood.main(self.engine)
                args = load.call_args.args[0]
                self.assertEqual((args.step, args.branch, args.tasks, args.batch_size),
                                 (int(step), arm, tasks, 4))


class TestCleanFit(unittest.TestCase):
    def setUp(self):
        lengths = [41] * 483 + [40] * 183
        self.chat = [dict(prompt=[10, i + 32], reply=[20] * (n - 1) + [1])
                     for i, n in enumerate(lengths)]
        self.slots = list(range(60)) + [665]
        self.clean = [dict(row) for row in self.chat]
        for i in self.slots:
            self.clean[i]["reply"] = [21] + self.chat[i]["reply"][1:]
        self.groups = []
        self.trainer = SimpleNamespace(
            BATCH=8, SEED=181218, PEAK_LR=.00016, digest=self.digest,
            encode_turn=lambda tok, prompt, reply: (prompt, reply), collate=self.collate,
        )
        self.args = SimpleNamespace(fit=reply.CLEAN_ARM, chat="chat", clean="clean",
                                    clean_stream_pin=None, reply_input_pin=None)

    @staticmethod
    def digest(data):
        raw = subprocess.check_output(["zhash", "-"], input=data)
        return raw.decode().split()[0]

    def collate(self, group):
        self.groups.append(group)
        labels = sum(len(target) for _, target in group)
        width = max(len(prompt) + len(target) - 1 for prompt, target in group)
        return (SimpleNamespace(numel=lambda: width * len(group)),
                SimpleNamespace(ne=lambda _: SimpleNamespace(sum=lambda: labels)))

    def run_fit(self, stream_pin=None):
        chat, clean = ("\n".join(map(json.dumps, rows)).encode() for rows in (self.chat, self.clean))
        self.args.clean_stream_pin = stream_pin or self.digest(clean)

        def checked(path, expected):
            if path == "chat":
                self.assertEqual(expected, reply.PUBLIC_CHAT)
                return chat
            self.assertEqual(path, "clean")
            if expected != self.digest(clean):
                raise ValueError("Unexpected clean-selection stream")
            return clean

        with patch.object(reply, "checked", side_effect=checked):
            return reply.chat_training_data(self.args, self.trainer, None)

    def test_fit_preserves_every_slot_and_update_budget(self):
        train, recipe = self.run_fit()
        update_targets = [sum(len(row["reply"]) for row in self.chat[i:i + 8]) for i in range(0, 666, 8)]
        self.assertEqual([len(batch) for batch in self.groups], [8] * 83 + [2])
        self.assertEqual(len(train), 84)
        self.assertEqual(recipe["replacement_slots"], self.slots)
        self.assertEqual(recipe["update_targets"], update_targets)
        self.assertEqual(recipe["targets"], 27123)
        self.assertEqual([turn for batch in self.groups for turn in batch],
                         [(row["prompt"], row["reply"]) for row in self.clean])
        clean_pin = self.args.clean_stream_pin
        binding = dict(clean_stream=clean_pin, replacement_slots=self.slots, update_targets=update_targets)
        self.assertEqual(recipe["input_binding"], dict(
            name=reply.CLEAN_PLAN, clean_stream=clean_pin, public_chat=reply.PUBLIC_CHAT,
            replacements=61, pairing=self.digest(json.dumps(binding, separators=(",", ":")).encode()),
        ))

    def test_fit_rejects_wrong_stream_and_pairing_pins(self):
        with self.assertRaisesRegex(ValueError, "Unexpected clean-selection stream"):
            self.run_fit("f" * 64)
        self.args.reply_input_pin = "f" * 64
        with self.assertRaisesRegex(ValueError, "Pairing differs"):
            self.run_fit()
        self.assertEqual(self.groups, [])

    def test_fit_rejects_length_exchanges_even_within_an_update(self):
        self.clean[0]["reply"].append(1)
        self.clean[1]["reply"].pop()
        with self.assertRaisesRegex(ValueError, r"slot's reply\+EOS length"):
            self.run_fit()
        self.assertEqual(self.groups, [])

    def test_fit_rejects_wrong_changed_slot_count(self):
        self.clean[5] = self.chat[5]
        with self.assertRaisesRegex(ValueError, "61 changed"):
            self.run_fit()


class TestQuarterFit(unittest.TestCase):
    def setUp(self):
        self.slots = [4 * i + i % 4 for i in range(166)]
        slots = set(self.slots)
        long_slots = set(sorted(slots)[:141]) | set(sorted(set(range(666)) - slots)[:342])
        lengths = [41 if i in long_slots else 40 for i in range(666)]
        self.chat = [dict(prompt=[10, i + 32], reply=[20] * (n - 1) + [1])
                     for i, n in enumerate(lengths)]
        self.qa2 = [dict(prompt=[11, i + 32], reply=[21] * (n - 1) + [1])
                    for i, n in enumerate(lengths)]
        self.qa2.extend([dict(prompt=[11, 800], reply=[21, 1])] * (reply.QA2_ROWS - len(self.qa2)))
        self.public = [dict(slot=i, prompt=[12, i + 32, 11], reply=[22] * (lengths[i] - 1) + [1])
                       for i in self.slots]
        self.groups = []
        self.trainer = SimpleNamespace(
            BATCH=8, SEED=181218, PEAK_LR=.00016, digest=TestCleanFit.digest,
            encode_turn=lambda tok, prompt, reply: (prompt, reply), collate=self.collate,
        )
        self.args = SimpleNamespace(fit=reply.QUARTER_ARM, chat="chat", qa="qa", quarter="quarter",
                                    quarter_stream_pin=None, reply_input_pin=None)
        self.update_targets = [sum(lengths[i:i + 8]) for i in range(0, len(lengths), 8)]
        self.baseline_pin = self.trainer.digest(self.pack(dict(
            qa2_rows=list(range(666)), update_targets=self.update_targets,
        )))

    @staticmethod
    def pack(value):
        return json.dumps(value, separators=(",", ":")).encode()

    def collate(self, group):
        self.groups.append(group)
        labels = sum(len(target) for _, target in group)
        width = max(len(prompt) + len(target) - 1 for prompt, target in group)
        return (SimpleNamespace(numel=lambda: width * len(group)),
                SimpleNamespace(ne=lambda _: SimpleNamespace(sum=lambda: labels)))

    def run_fit(self, *, baseline_pin=None, stream_pin=None):
        raw = dict(chat=self.chat, qa=self.qa2, quarter=self.public)
        raw = {key: b"\n".join(map(self.pack, rows)) for key, rows in raw.items()}
        self.args.quarter_stream_pin = stream_pin or self.trainer.digest(raw["quarter"])

        def checked(path, expected):
            pin = {"chat": reply.PUBLIC_CHAT, "qa": reply.QA2,
                   "quarter": self.trainer.digest(raw["quarter"])}[path]
            if expected != pin:
                raise ValueError("Unexpected stream digest")
            return raw[path]

        with (patch.object(reply, "checked", side_effect=checked),
              patch.object(reply, "CHAT_ARC_PAIRING", baseline_pin or self.baseline_pin)):
            return reply.chat_training_data(self.args, self.trainer, None)

    def test_quarter_fit_substitutes_only_selected_slots_and_preserves_updates(self):
        train, recipe = self.run_fit()
        self.assertEqual([len(batch) for batch in self.groups], [8] * 83 + [2])
        self.assertEqual(len(train), 84)
        self.assertEqual(recipe["update_targets"], self.update_targets)
        self.assertEqual((recipe["public_targets"], recipe["qa2_targets"]), (6781, 20342))
        expected = self.qa2[:666]
        for slot, row in zip(self.slots, self.public, strict=True):
            expected[slot] = row
        self.assertEqual([turn for batch in self.groups for turn in batch],
                         [(row["prompt"], row["reply"]) for row in expected])
        self.assertEqual(recipe["replacement_slots"], self.slots)
        self.assertEqual(recipe["prompt_tokens_delta"], 166)
        baseline_padding = sum(
            len(group) * max(len(row["prompt"]) + len(row["reply"]) - 1 for row in group)
            - sum(len(row["prompt"]) + len(row["reply"]) - 1 for row in group)
            for i in range(0, 666, 8) if (group := self.qa2[i:min(i + 8, 666)])
        )
        self.assertEqual(recipe["router_padding_delta"], recipe["router_padding"] - baseline_padding)
        binding = dict(base_pairing=self.baseline_pin, quarter_stream=self.args.quarter_stream_pin,
                       replacement_slots=self.slots, update_targets=self.update_targets)
        self.assertEqual(recipe["input_binding"]["pairing"], self.trainer.digest(self.pack(binding)))

    def test_quarter_rejects_changed_public_share_even_with_correct_slot_length(self):
        slot = self.slots[140] + 1
        self.public[140].update(slot=slot, reply=self.qa2[slot]["reply"])
        with self.assertRaisesRegex(ValueError, "6781 supervised public targets"):
            self.run_fit()
        self.assertEqual(self.groups, [])

    def test_quarter_fit_rejects_bad_pins_and_shifted_target_lengths(self):
        with self.assertRaisesRegex(ValueError, "original 1424 pairing"):
            self.run_fit(baseline_pin="f" * 64)
        with self.assertRaisesRegex(ValueError, "Unexpected stream digest"):
            self.run_fit(stream_pin="f" * 64)
        with patch.object(self.args, "reply_input_pin", "f" * 64):
            with self.assertRaisesRegex(ValueError, "Pairing differs"):
                self.run_fit()
        with patch.dict(self.public[0], slot=self.slots[1]):
            with self.assertRaisesRegex(ValueError, "one ordered replacement slot"):
                self.run_fit()
        self.public[0]["reply"].append(1)
        self.public[1]["reply"].pop()
        with self.assertRaisesRegex(ValueError, r"slot's reply\+EOS length"):
            self.run_fit()
        self.assertEqual(self.groups, [])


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
