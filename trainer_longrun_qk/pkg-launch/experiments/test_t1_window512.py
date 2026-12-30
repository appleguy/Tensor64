"""Exercise complete-turn fitting and stock loading with CPU fixtures."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from experiments import lean_reply, t1_arc_free as reply, t1_likelihood as stock


def stream(rows):
    return "".join(json.dumps(dict(prompt=p, reply=r)) + "\n" for p, r in rows).encode()


def memory(raw):
    return SimpleNamespace(read_bytes=lambda: raw)


class TestWindow512(unittest.TestCase):
    def test_earlier_control_uses_the_late_selection_only_for_the_matched_swap(self):
        self.args.step, self.args.branch = 12288, "control"
        self.args.reply_arm = reply.SWAP_ARM
        self.args.reply_input = reply.SWAP_PLAN
        self.args.reply_input_pin = "a"*64
        self.assertEqual(stock.child_path(self.args), self.args.child)
        self.assertFalse(reply.paired_endpoint(12288, reply.CHAT1M_ARM, None))
        self.assertFalse(reply.paired_endpoint(13824, reply.SWAP_ARM, None))
        self.args.branch = "wiki8"
        with self.assertRaisesRegex(ValueError, "Wiki8"):
            stock.child_path(self.args)
        self.manifest.update(arm=reply.CHAT1M_ARM, parent_step=12288)
        with self.assertRaisesRegex(ValueError, "original"):
            self.prepare(reply.SWAP_ARM)

    def test_replacement_preserves_length_and_labels(self):
        # The window [3, 5, 7] overshoots by two. Restore the outgoing 1.
        lengths = [9, 5, 7, 1, 3]
        self.assertEqual(reply.swap_positions(lengths, 3, 13), [1, 2, 3])
        self.assertEqual(reply.swap_positions(lengths, 3, 9), [1, 3, 4])
        self.assertEqual(reply.swap_positions([4, 3, 4, 4], 2, 7), [0, 1])
        for count, labels in [(0, 0), (3, 8), (3, 10), (3, 99)]:
            with self.assertRaises(ValueError):
                reply.swap_positions(lengths, count, labels)

    def test_reply_ul_changes_objective_only(self):
        binding = dict(name=reply.SWAP_PLAN, qa2=reply.QA2, shared=[2638, 119984],
                       chat=[4786, 880016])
        ordinary = reply.window512_identity(reply.SWAP_ARM, binding)
        penalized = reply.window512_identity(reply.UL_ARM, binding)
        self.assertEqual(penalized, dict(ordinary, arm=reply.UL_ARM,
                                         objective=reply.UL_OBJECTIVE,
                                         objective_pin=reply.UL_PIN, ul_weight=1.))
        self.assertEqual(reply.REPLY_PLANS[reply.SWAP_ARM], reply.REPLY_PLANS[reply.UL_ARM])
        self.assertEqual([reply.paired_endpoint(i, reply.UL_ARM, None)
                          for i in (12288, 13824, 15872)], [True, False, True])

    def test_qa_substitution_has_its_own_scoring_identity(self):
        binding = dict(name=reply.SWAP_PLAN, qa2=reply.QA2, shared=[2638, 119984],
                       chat=[4786, 880016])
        stats = reply.window512_identity(reply.SWAP_ARM, binding)
        self.assertEqual((stats["turns"], stats["targets"]), (7424, 1000000))
        with self.assertRaises(ValueError):
            reply.window512_identity(reply.CHAT1M_ARM, binding)
        with self.assertRaises(ValueError):
            reply.window512_identity(reply.SWAP_ARM, dict(binding, chat=[4787, 880016]))

    def setUp(self):
        self.qa = [("Question", " x"), ("Other", " y"), ("Tail", " abcde")]
        self.chat = [("a" * 505, " line\n")]
        qa = stream(self.qa)
        pin = reply.digest(qa)
        qa_pin = patch.object(reply, "QA2", pin)
        qa_pin.start()
        self.addCleanup(qa_pin.stop)
        self.manifest = dict(qa2=dict(stream_zhash=pin, control_rows=3, mixed_rows=2,
                                      control_targets=13, mixed_targets=6),
                             chat=dict(targets=7, rows=[[0, 0, "test", 505, 7, False, False]]))
        self.tok = SimpleNamespace(encode=lambda text, add_special_tokens:
                                   SimpleNamespace(ids=self.ids(text)))
        self.args = SimpleNamespace(step=15872, branch="span2048", smoke=True, batch_size=4,
                                    checkpoint=Path("parent/step-015872.pt"), tokenizer=Path("pyra"),
                                    child=Path("child/reply.pt"), reply_input=reply.WINDOW512_PLAN,
                                    reply_input_pin=None, qa=memory(qa), chat=memory(stream(self.chat)))

    @staticmethod
    def ids(text):
        return [2 + ord(c) for c in text]

    def prepare(self, arm):
        self.args.fit = arm
        self.args.window512_manifest = memory(json.dumps(self.manifest).encode())
        return reply.window512_training_data(self.args, lean_reply, self.tok)

    def test_both_arms_mask_prompt_padding_and_input_eos(self):
        arms = zip(reply.WINDOW512_ARMS, (self.qa, self.qa[:2] + self.chat),
                   ((13, 0), (6, 7)), strict=True)
        bindings = []
        for arm, rows, counts in arms:
            with self.subTest(arm=arm):
                batches, recipe = self.prepare(arm)
                (x, y), = batches
                width = max(len(p) + len(r) for p, r in rows)
                self.assertEqual(x.shape[1], width)
                self.assertEqual(recipe["update_targets"], [13])
                self.assertEqual((recipe["qa2_targets"], recipe["public_targets"]), counts)
                expected = []
                for prompt, answer in rows:
                    pad = width - len(prompt) - len(answer)
                    expected.append((self.ids(prompt + answer) + [0] * pad,
                                     [-100] * (len(prompt) - 1) + self.ids(answer) + [1] + [-100] * pad))
                self.assertCountEqual(list(zip(x.tolist(), y.tolist(), strict=True)), expected)
                bindings.append(recipe["input_binding"])
        self.assertEqual(bindings[0], bindings[1])

    def test_conversation_exceeding_512_with_eos_is_rejected(self):
        self.args.chat = memory(stream([("a" * 506, " line\n")]))
        for arm in reply.WINDOW512_ARMS:
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "within 512"):
                self.prepare(arm)

        self.args.chat = memory(stream([(self.chat[0][0], self.chat[0][1][:-1])]))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.prepare(reply.WINDOW512_ARMS[1])

    def test_stock_load_keeps_2048_context_and_validates_children(self):
        rev, source, lineage = reply.MIX_PARENTS[self.args.step]
        parent = dict(step=15872, revision=rev, source_sha256=source, model={"parent": True},
                      recipe=dict(name="T1", origin="random", engine=reply.ENGINE,
                                  tokenizer=reply.PYRA, vocab_size=16384, length=2048,
                                  pad=0, eos=1, bos=None, router="layer", source_mix="compass",
                                  study="t1.mix.span2048", **lineage))
        weight = object()
        model = SimpleNamespace(config=SimpleNamespace(), load_state_dict=Mock(),
                                lm_head=SimpleNamespace(weight=weight),
                                model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight)),
                                parameters=lambda: [weight])
        engine = SimpleNamespace(build=Mock(return_value=model))
        tok = SimpleNamespace(get_vocab_size=lambda: 16384, token_to_id=lambda name: 1)
        for arm in reply.WINDOW512_ARMS:
            with self.subTest(arm=arm):
                self.args.reply_input_pin = None
                _, recipe = self.prepare(arm)
                self.args.reply_arm = arm
                self.args.reply_input_pin = recipe["input_binding"]["pairing"]
                child = dict(parent=dict(step=15872, revision=rev, source=source,
                                         engine=reply.ENGINE, tokenizer=reply.PYRA,
                                         checkpoint=str(self.args.checkpoint)),
                             adaptation=recipe, model={"child": True},
                             optimizer=dict(state={0: {"step": recipe["updates"]}}))
                model.load_state_dict.reset_mock()
                with (patch.object(stock, "checked", return_value=b"fixture"),
                      patch.object(stock, "Tokenizer", SimpleNamespace(from_str=lambda raw: tok)),
                      patch.object(stock.torch, "load", side_effect=[parent, child]),
                      patch.object(stock, "T1LM") as factory):
                    lm, identity = stock.load(self.args, engine)
                factory.assert_called_once_with(model, tok, context=2048, device="cpu", batch_size=4)
                self.assertIs(lm, factory.return_value)
                self.assertEqual(model.load_state_dict.call_args_list,
                                 [call(parent["model"], strict=True), call(child["model"], strict=True)])
                self.assertEqual(identity["parent"]["step"], 15872)
                self.assertEqual(identity["child"]["adaptation"]["context"], 512)
                self.assertEqual(identity["child"]["adaptation"], recipe)
                with (patch.object(self.args, "reply_input_pin", "b" * 64),
                      patch.object(stock.torch, "load", return_value=child),
                      self.assertRaisesRegex(ValueError, "expected pairing")):
                    reply.load_child(self.args, parent, SimpleNamespace(model=model), {}, self.args.child)
