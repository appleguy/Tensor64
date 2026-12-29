"""Offline checks with the frozen TSV and the shared fact measurement module."""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import t1_fact_assignment as adapter

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENTS = Path(__file__).resolve().parent
FACTS = (ROOT / "codesign/l1-20261211/cycle-12b-20261212/specialists"
         / "quality/reword-20261222/facts.tsv")
BINDING = (ROOT / "codesign/l1-20261211/cycle-12b-20261212/specialists"
           / "engram/paired-span-reader-20261227/klm_binding_transfer.py")
spec = importlib.util.spec_from_file_location("fact_assignment", EXPERIMENTS / "fact_assignment.py")
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)


def checked(path, pin):
    data = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=data).decode().split()[0] != pin:
        raise ValueError("Unexpected fact panel")
    return data


class MockLM:
    def __init__(self, preference):
        self.preference = preference
        self.tokenizer = self
        self.pieces = {}
        self.decoded = {}
        self.scored = self.generated = 0

    def tok_encode(self, text):
        tokens = []
        for piece in re.findall(r"\s*\S+|\s+$", text):
            index = self.pieces.setdefault(piece, len(self.pieces) + 1)
            self.decoded[index] = piece
            tokens.append(index)
        return tokens

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(self.decoded[t] for t in tokens)

    def _loglikelihood_tokens(self, requests):
        self.scored += len(requests)
        return [(-5 + self.preference * (1 if i % 4 in (0, 3) else -1), False)
                for i in range(len(requests))]

    def first_line(self, prompts, cap):
        assert cap in (1, 40)
        self.generated += len(prompts)
        return [dict(text="", tokens=[], stop=1, reason="eos") for _ in prompts]


class FactScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if FACTS.is_file():
            cls.facts = adapter.read_facts(FACTS, measure, checked)
        else:
            cls.facts = [dict(answer=str(i), reworded=f"Key {i}?", held=f"Which {i}?",
                              statement=f"Key {i} is {i}.") for i in range(219)]

    def test_frozen_panel_and_pair_binding(self):
        stock, child = MockLM(0), MockLM(1)
        identity = dict(revision="base", source="fixed")
        shared = SimpleNamespace(CHAT_PARENT=("base", "fixed"), CHAT_ARC_PAIRING="pairing",
                                 load=Mock(side_effect=[(stock, identity),
                                                       (child, dict(parent=identity, child={"step": 84}))]))
        args = SimpleNamespace(child=Path("reply.pt"), checkpoint=Path("step-012288.pt"),
                               smoke=False, tokenizer=Mock(read_bytes=Mock(side_effect=[b"pyra"])))
        result = adapter.run(args, measure, shared, self.facts)
        bindings = [call.args[0] for call in shared.load.call_args_list]
        self.assertEqual([b.tokenizer.read_bytes() for b in bindings], [b"pyra", b"pyra"])
        args.tokenizer.read_bytes.assert_called_once_with()
        self.assertEqual([b.checkpoint for b in bindings], [args.checkpoint] * 2)
        self.assertEqual([b.step for b in bindings], [12288] * 2)
        self.assertIsNone(bindings[0].child)
        self.assertEqual(bindings[1].child, args.child)
        self.assertEqual(bindings[1].reply_arm, "matched-qa2")
        self.assertEqual(bindings[1].reply_input, "t1-public-chat-qa2-v1")
        self.assertEqual(bindings[1].reply_input_pin, "pairing")
        for arm, lm in zip(result["arms"].values(), (stock, child), strict=True):
            self.assertEqual((lm.scored, lm.generated, lm.max_length), (1376, 516, 127))
            self.assertLessEqual(arm["longest_supplied_prompt"] + 40, 128)
            for form in ("primary", "held"):
                self.assertEqual(len(arm["raw"][form]["extract"]), 258)
        self.assertEqual(result["arms"]["stock"]["summary"]["both_orders"]["ties"], 344)
        self.assertEqual(result["arms"]["matched_qa2"]["summary"]["both_orders"]["strict"], 344)
        self.assertEqual(len(result["changes"]["both_orders"]["strict"]["gained"]), 344)
        self.assertEqual(len(result["changes"]["both_orders"]["strict_pairs_both_forms"]["gained"]), 43)

    def test_cpu_preflight_checks_both_models(self):
        parent = dict(revision="base", source="fixed")
        models = [MockLM(0), MockLM(1)]
        shared = SimpleNamespace(CHAT_PARENT=("base", "fixed"), CHAT_ARC_PAIRING="pairing",
                                 load=Mock(side_effect=[(models[0], parent), (models[1], dict(parent=parent))]),
                                 smoke=Mock())
        args = SimpleNamespace(child=Path("reply.pt"), checkpoint=Path("step-012288.pt"),
                               smoke=True, tokenizer=Mock(read_bytes=Mock(side_effect=[b"pyra"])))
        result = adapter.run(args, measure, shared, self.facts)
        self.assertEqual(result["cpu_smoke"], "passed")
        self.assertEqual(shared.smoke.call_count, 2)
        self.assertTrue(all(c.args[0].smoke for c in shared.load.call_args_list))
        self.assertEqual([(m.scored, m.generated) for m in models], [(24, 2), (24, 2)])
        self.assertNotIn("changes", result)

    def test_span_binding_and_lineage_in_score_and_smoke(self):
        for smoke in (False, True):
            with self.subTest(smoke=smoke):
                args = SimpleNamespace(child=None, checkpoint=Path("span128/step-012800.pt"),
                                       span2048=Path("span2048/step-012800.pt"), smoke=smoke,
                                       tokenizer=Mock(read_bytes=Mock(side_effect=[b"pyra"])))
                models = (MockLM(0), MockLM(1))
                revision, source = adapter.SPAN_DRIVER
                identity = dict(step=12800, revision=revision, source=source, parent_branch="control")
                shared = SimpleNamespace(load=Mock(side_effect=[
                    (models[0], dict(identity, branch="span128", train_span=128)),
                    (models[1], dict(identity, branch="span2048", train_span=2048)),
                ]), smoke=Mock())
                result = adapter.run(args, measure, shared, self.facts)
                args.tokenizer.read_bytes.assert_called_once_with()
                for call, path, branch in zip(shared.load.call_args_list,
                                              (args.checkpoint, args.span2048),
                                              ("span128", "span2048"), strict=True):
                    bound = call.args[0]
                    self.assertEqual((bound.step, bound.checkpoint, bound.branch), (12800, path, branch))
                    self.assertEqual(bound.tokenizer.read_bytes(), b"pyra")
                    self.assertIsNone(bound.child)
                    self.assertEqual(bound.smoke, smoke)
                arms = result["arms"].values()
                self.assertEqual([(a["job"], a["parent_job"], a["parent_step"]) for a in arms],
                                 [(1326, 1310, 12288), (1327, 1310, 12288)])
                budget = (24, 2) if smoke else (1376, 516)
                self.assertEqual([(m.scored, m.generated) for m in models], [budget] * 2)
                self.assertEqual(shared.smoke.call_count, 2 if smoke else 0)
                if not smoke:
                    self.assertEqual(len(result["changes"]["both_orders"]["strict"]["gained"]), 344)

    def test_span_rejects_wrong_checkpoint_driver(self):
        args = SimpleNamespace(child=None, checkpoint=Path("span128/step-012800.pt"),
                               span2048=Path("span2048/step-012800.pt"), smoke=True,
                               tokenizer=Mock(read_bytes=Mock(return_value=b"pyra")))
        shared = SimpleNamespace(load=Mock(return_value=(MockLM(0), dict(revision="other", source="other"))))
        with self.assertRaisesRegex(ValueError, "Unexpected span128 checkpoint driver"):
            adapter.run(args, measure, shared, self.facts)
        shared.load.assert_called_once()

    @unittest.skipUnless(BINDING.is_file(), "Original Engram fixture is outside the checkout")
    def test_binding_panel_retains_cue_and_all_swaps_and_orders(self):
        fixture = importlib.util.spec_from_file_location("klm_binding_transfer", BINDING)
        panel = importlib.util.module_from_spec(fixture)
        fixture.loader.exec_module(panel)
        rows = adapter.binding_cases(panel)
        self.assertEqual(rows, [dict(r, order=o) for o in (0, 1) for r in panel.examples(o)])
        self.assertEqual(len(rows), 128)
        for first, reversed_order in zip(rows[:64], rows[64:], strict=True):
            self.assertEqual(first["id"], reversed_order["id"])
            self.assertEqual(first["answer"], reversed_order["answer"])
            self.assertNotEqual(first["prompt"], reversed_order["prompt"])
            self.assertIn(panel.CUE, reversed_order["prompt"])
        for smoke in (False, True):
            model = MockLM(0)
            # Correct answer is always the first continuation in each pair.
            model._loglikelihood_tokens = Mock(side_effect=lambda req: [
                (-1.0 if i % 2 == 0 else -2.0, False) for i in range(len(req))])
            result = adapter.score_binding(model, rows, smoke)
            self.assertEqual((result["likelihoods"], result["generated"]),
                             (2, 1) if smoke else (256, 128))
            self.assertLessEqual(result["longest_prompt"] + 40, 128)
            requests = model._loglikelihood_tokens.call_args.args[0]
            for own, foil in zip(requests[::2], requests[1::2], strict=True):
                self.assertEqual(own[1], foil[1])
                self.assertNotEqual(own[2], foil[2])
            if not smoke:
                self.assertEqual(len(result["summary"]["complete_subjects"]), 32)
                self.assertEqual(len(result["summary"]["complete_situations"]), 16)
                cases = result["cases"]
                altered = [dict(c, margin=0.0) if i == 0 else c for i, c in enumerate(cases)]
                changes = adapter.compare_binding(result, dict(cases=altered,
                                                  summary=adapter.binding_summary(altered)))
                self.assertEqual(changes["strict"]["lost"], [(rows[0]["id"], 0)])
                self.assertEqual(changes["complete_subjects"]["lost"], [(0, 0)])
                self.assertEqual(changes["complete_situations"]["lost"], [0])

    @unittest.skipUnless(BINDING.is_file(), "Original Engram fixture is outside the checkout")
    def test_binding_on_matched_child_and_parent(self):
        fixture = importlib.util.spec_from_file_location("klm_binding_transfer", BINDING)
        panel = importlib.util.module_from_spec(fixture)
        fixture.loader.exec_module(panel)
        parent = dict(revision="base", source="fixed", step=12288)
        for smoke in (True, False):
            args = SimpleNamespace(child=Path("reply.pt"), checkpoint=Path("step-012288.pt"),
                                   span2048=None, smoke=smoke,
                                   tokenizer=Mock(read_bytes=Mock(side_effect=[b"pyra"])))
            shared = SimpleNamespace(CHAT_PARENT=("base", "fixed"), CHAT_ARC_PAIRING="pairing",
                                     load=Mock(side_effect=[(MockLM(0), parent),
                                                            (MockLM(1), dict(parent=parent))]),
                                     smoke=Mock())
            result = adapter.run(args, measure, shared, None, binding_panel=panel)
            self.assertEqual(list(result["arms"]), ["stock", "matched_qa2"])
            self.assertEqual([r["job"] for r in result["arms"].values()], [1310, 1424])
            for row in result["arms"].values():
                self.assertEqual((row["likelihoods"], row["generated"]),
                                 (2, 1) if smoke else (256, 128))
            self.assertEqual("changes" in result, not smoke)
            self.assertEqual(shared.load.call_args.args[0].reply_input_pin, "pairing")
        args.tokenizer.read_bytes.side_effect = [b"pyra"]
        shared.load.side_effect = [(MockLM(0), parent), (MockLM(1), dict(parent=dict(parent, step=12800)))]
        with self.assertRaisesRegex(ValueError, "identical parent"):
            adapter.run(args, measure, shared, None, binding_panel=panel)

    def test_binding_rejects_token_prefix_drift(self):
        model = MockLM(0)
        with self.assertRaisesRegex(ValueError, "exact, untruncated"):
            adapter.binding_request(model, "Question?\nAnswer:", [12345], "own")

    def test_exact_and_mentions_are_separate(self):
        self.assertTrue(adapter.extraction("The value is red.", "red", "blue")["own_only"])
        self.assertFalse(adapter.extraction("The value is red.", "red", "blue")["exact"])
        self.assertFalse(adapter.extraction("redder", "red", "blue")["own_only"])
        self.assertTrue(adapter.extraction("red and blue", "red", "blue")["both"])
        self.assertTrue(adapter.extraction("  RED  ", "red", "blue")["exact"])

    def test_budget_violation_fails_before_scoring(self):
        lm = MockLM(0)
        lm.tok_encode = lambda _: [4] * 89
        with self.assertRaisesRegex(ValueError, "128-token"):
            adapter.score(lm, self.facts, measure)
        self.assertEqual(lm.scored, 0)

    def test_emits_compilable_pinned_stdin_program(self):
        emitter = Path(__file__).with_name("stream_t1_facts.py")
        data = subprocess.check_output([sys.executable, "-B", str(emitter), str(EXPERIMENTS)])
        self.assertTrue(data.rstrip().endswith(b"pkg.t1_fact_assignment.main(pkg.v6_throughput)"))
        try:
            compile(data, "stdin evaluator", "exec")
        except SyntaxError as error:
            self.fail(f"Invalid stdin evaluator at line {error.lineno}: {error.msg}")


if __name__ == "__main__":
    unittest.main()
