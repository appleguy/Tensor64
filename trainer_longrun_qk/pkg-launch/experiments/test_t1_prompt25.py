"""Bounded CPU checks for the weighted QA2 sibling."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from experiments import lean_reply, t1_arc_free as reply, t1_likelihood as likelihood


class Prompt25(unittest.TestCase):
    def test_causal_targets_and_weighted_loss(self):
        x, y = lean_reply.collate([([9, 2, 3], [4, 5, 1]), ([6], [7, 1])])
        labels, weights = reply.prompt25_targets(x, y)
        self.assertEqual(labels.tolist(), [[2, 3, 4, 5, 1], [7, 1, -100, -100, -100]])
        self.assertEqual(weights.tolist(), [[.25, .25, 1., 1., 1.], [1., 1., 0., 0., 0.]])
        logits = torch.linspace(-2, 3, 110).reshape(2, 5, 11).requires_grad_()
        terms = logits.log_softmax(-1)
        prompt = -(terms[0, 0, 2] + terms[0, 1, 3])
        answer = -(terms[0, 2, 4] + terms[0, 3, 5] + terms[0, 4, 1] + terms[1, 0, 7] + terms[1, 1, 1])
        reference = (.25 * prompt + answer) / 5.5
        loss = reply.prompt25_ce(logits, x, y)
        torch.testing.assert_close(loss, reference)
        expected, = torch.autograd.grad(reference, logits)
        actual, = torch.autograd.grad(loss, logits)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual[1, 2:].any())
        self.assertTrue((actual[:, :, 1][y == 1] < 0).all())

        with patch.object(reply, "PROMPT25_WEIGHT", 0.):
            control = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
            torch.testing.assert_close(reply.prompt25_ce(logits, x, y), control)

    def test_step_matches_control_when_prompt_weight_is_zero(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.linspace(-1, 1, 48).reshape(2, 3, 8))
                self.aux = torch.nn.Parameter(torch.tensor(2.))

            def forward(self, x):
                return self.logits, self.aux, None

        x, y = lean_reply.collate([([2, 3], [4, 1]), ([5], [6, 1])])
        baseline, weighted = Net(), Net()
        optimizer = torch.optim.AdamW(baseline.parameters())
        weighted_opt = torch.optim.AdamW(weighted.parameters())
        for step in (1, 16, 84):
            expected = lean_reply.update(baseline, optimizer, x, y, step, 84)
            with patch.object(reply, "PROMPT25_WEIGHT", 0.):
                actual = reply.prompt25_step(weighted, weighted_opt, x, y, step, 84, lean_reply)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(optimizer.param_groups[0]["lr"], weighted_opt.param_groups[0]["lr"])
            for original, candidate in zip(baseline.parameters(), weighted.parameters(), strict=True):
                torch.testing.assert_close(candidate, original)
            self.assertAlmostEqual(weighted.aux.grad.item(), .01)

    def test_fit_reuses_qa2_order_and_update_boundaries(self):
        public = [([2, 3], [4, 1])] * 8 + [([2, 3, 4], [5, 6, 1])]
        qa2 = [([8, 9, 10], [11, 12, 1])] + [([13, 14], [i, 1]) for i in range(20, 28)]
        raw = {name: "\n".join(json.dumps(dict(prompt=p, reply=r)) for p, r in turns).encode()
               for name, turns in (("chat", public), ("qa", qa2))}
        pairing = lean_reply.digest(json.dumps(dict(qa2_rows=[*range(1, 9), 0], update_targets=[16, 3]),
                                              separators=(",", ":")).encode())
        counts = dict(prompt_targets=10, router_padding=0, target_weight=21.5,
                      last_update_prompt_targets=2, last_update_reply_targets=3)
        trainer = SimpleNamespace(BATCH=8, SEED=lean_reply.SEED, PEAK_LR=lean_reply.PEAK_LR,
                                  digest=lean_reply.digest, collate=lean_reply.collate,
                                  encode_turn=lambda tok, prompt, reply: (prompt, reply))
        args = SimpleNamespace(fit="matched-qa2", chat="chat", qa="qa", reply_input_pin=pairing)
        with (patch.object(reply, "checked", side_effect=lambda route, pin: raw[route]),
              patch.object(reply, "CHAT_COUNTS", (9, 19, 2)),
              patch.object(reply, "QA2_ROWS", 9),
              patch.object(reply, "CHAT_ARC_PAIRING", pairing),
              patch.object(reply, "PROMPT25_COUNTS", counts)):
            control, control_recipe = reply.chat_training_data(args, trainer, None)
            args.fit = reply.PROMPT25_ARM
            sibling, recipe = reply.chat_training_data(args, trainer, None)
            with patch.object(reply, "CHAT_ARC_PAIRING", "0" * 64):
                with self.assertRaisesRegex(ValueError, "original 1424 pairing"):
                    reply.chat_training_data(args, trainer, None)
        for original, candidate, turns in zip(control, sibling, (qa2[1:], qa2[:1]), strict=True):
            torch.testing.assert_close(candidate, original)
            torch.testing.assert_close(candidate, lean_reply.collate(turns))
        for field in ("input_binding", "turns", "targets", "updates", "update_targets",
                      "seed", "peak_lr", "balance", "router_padding"):
            self.assertEqual(recipe[field], control_recipe[field])
        self.assertEqual(recipe["arm"], "qa2-prompt25")
        self.assertEqual(recipe["target_weight"], 21.5)

    def test_stock_and_free_answer_bind_the_child(self):
        args = SimpleNamespace(step=12288, checkpoint=Path("parent.pt"), child=Path("new/reply.pt"),
                               branch="control", smoke=True, batch_size=4, preflight=True, everyday=None, panel=Path("arc32"),
                               tokenizer=Path("pyra"), reply_arm=reply.PROMPT25_ARM, reply_input=reply.CHAT_PLAN,
                               reply_input_pin=reply.CHAT_ARC_PAIRING, base=Path("base"), broad=Path("broad"))
        revision, source_pin, _ = reply.MIX_PARENTS[args.step]
        parent = dict(step=args.step, revision=revision, source_sha256=source_pin, model={"weight": "parent"},
                      recipe=dict(name="T1", origin="random", engine=reply.ENGINE, tokenizer=reply.PYRA,
                                  vocab_size=16384, length=2048, pad=0, eos=1, bos=None, router="layer",
                                  **likelihood.endpoint(args.step, args.branch)))
        child = dict(parent=dict(step=args.step, revision=revision, source=source_pin,
                                 engine=reply.ENGINE, tokenizer=reply.PYRA, checkpoint=str(args.checkpoint)),
                     model={"weight": "child"}, optimizer={"state": {0: {"step": 84}}},
                     adaptation=reply.chat_identity(reply.PROMPT25_ARM, reply.CHAT_ARC_PAIRING))
        tied = object()
        model = SimpleNamespace(parameters=lambda: [tied], load_state_dict=Mock(), config=SimpleNamespace(),
                                lm_head=SimpleNamespace(weight=tied),
                                model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=tied)))
        tok = Mock()
        tok.get_vocab_size.return_value = 16384
        tok.token_to_id.return_value = 1
        reader = Mock()
        reader.model = model
        reader.tok_encode.return_value = [2]
        engine = SimpleNamespace(build=Mock(return_value=model))
        with (patch.object(likelihood, "checked", return_value=b"tokenizer"),
              patch.object(likelihood, "Tokenizer", SimpleNamespace(from_str=lambda _: tok)),
              patch.object(likelihood, "T1LM"),
              patch.object(torch, "load", side_effect=[parent, child])):
            _, stock = likelihood.load(args, engine)
        self.assertEqual(stock["child"]["adaptation"], child["adaptation"])
        self.assertEqual(stock["child"]["updates"], 84)

        broad = dict(checkpoint={key: parent[key] for key in ("step", "revision", "source_sha256")})
        panel = [dict(id=i, question="Q") for i in range(32)]
        with (patch.object(reply, "reader", return_value=reader),
              patch.object(reply, "source"),
              patch.object(reply, "checked", side_effect=[json.dumps(panel).encode(), json.dumps(broad).encode()]),
              patch.object(reply, "load_child", wraps=reply.load_child) as bind,
              patch.object(torch, "load", return_value=child)):
            reply.evaluate(args, parent, model, tok, None, "cpu")
        free_report = bind.call_args.args[3]
        self.assertEqual(free_report["adaptation"], stock["child"]["adaptation"])
        self.assertEqual(free_report["step"], 84)
        self.assertEqual(model.load_state_dict.call_args_list[-1].args, (child["model"],))

        with patch.object(args, "reply_input_pin", "f" * 64):
            with self.assertRaises(ValueError):
                likelihood.child_path(args)
            with patch.object(torch, "load", return_value=child), self.assertRaises(ValueError):
                reply.load_child(args, parent, reader, {}, args.child)
        for changed in (dict(arm="matched-qa2"), dict(prompt_weight=0.), dict(loss_normalization="per-token")):
            altered = dict(child, adaptation=dict(child["adaptation"], **changed))
            with patch.object(torch, "load", return_value=altered), self.assertRaises(ValueError):
                reply.load_child(args, parent, reader, {}, args.child)


if __name__ == "__main__":
    unittest.main()
