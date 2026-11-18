import unittest
from types import SimpleNamespace

import torch

from experiments.g2b_sft_design.retro_run.d640.eval_engrams_paired import (
    MAX_CTX, paired, prepare, remove_order, summary,
)
from experiments.g2b_sft_design.templates import BOS, EOS, PAD
from experiments.t64_quality.engram_v2 import EngramV2


class ToyTokenizer:
    def encode(self, text, add_special_tokens):
        return SimpleNamespace(ids=[12] * len(text))


class Model:
    engram = object()
    engram_muted = False
    training = False
    cfg = SimpleNamespace(engram_v2={"orders": [2, 4]})

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def __call__(self, tokens, *, left_ctx):
        assert left_ctx.tolist() == [[PAD] * 3]
        self.calls.append((self.engram_muted, tokens.tolist()))
        logits = torch.zeros((*tokens.shape, 16))
        if self.engram_muted and self.fail:
            logits.fill_(float("nan"))
        elif not self.engram_muted:
            logits[0, :-1, 12] = 4
        return logits, None


class TestEngramPair(unittest.TestCase):
    def test_masks_only_selected_order_at_both_actual_projections(self):
        module = EngramV2(8, 32, dict(orders=[2, 3], heads=2, d_head=4, rows=11)).eval()
        x, ids = torch.zeros(1, 3, 8), torch.tensor([[1, 12, 13]])
        calls = []

        def linear(mem, weight):
            calls.append((mem.detach().clone(), weight))
            return torch.nn.functional.linear(mem, weight)

        module._shared_c_engram_linear = linear
        with torch.no_grad():
            module(x, ids, qat=True)
            baseline = calls[:]
            for order in (2, 3):
                calls.clear()
                with remove_order(module, order):
                    module(x, ids, qat=True)
                self.assertIs(module._shared_c_engram_linear, linear)
                for (actual, weight), (original, original_weight) in zip(calls, baseline, strict=True):
                    expected = original.clone()
                    start = (order - 2) * 8
                    self.assertGreater(expected[..., start:start + 8].abs().sum(), 0)
                    expected[..., start:start + 8] = 0
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertIs(weight, original_weight)

    def test_ablation_rejects_no_injection_and_restores_original(self):
        module = EngramV2(8, 32, dict(orders=[2, 3], heads=2, d_head=4, rows=11)).eval()
        module._shared_c_engram_linear = torch.nn.functional.linear
        with self.assertRaisesRegex(ValueError, "one masked"):
            with remove_order(module, 2):
                pass
        self.assertIs(module._shared_c_engram_linear, torch.nn.functional.linear)

    def test_paired_content_gain_without_eos_gain(self):
        model = Model()
        raw = [{"record_id": "a", "text": "abc"}, {"record_id": "b", "text": "defg"}]
        items, excluded = prepare(raw, ToyTokenizer())
        self.assertFalse(excluded)
        self.assertEqual(items[0][1:], ([BOS, 12, 12, 12], [12, 12, 12, EOS]))
        result = summary(paired(model, items, device="cpu"))
        self.assertEqual([c[0] for c in model.calls], [False, True, True, False])
        self.assertEqual(model.calls[2][1], model.calls[3][1])
        self.assertFalse(model.engram_muted)
        self.assertEqual(result["text_tokens"], 7)
        self.assertGreater(result["delta_text_ce_muted_minus_on"], 1.0)
        self.assertEqual(result["delta_eos_ce_muted_minus_on"], 0.0)

    def test_restore_flag_on_failure(self):
        model = Model(fail=True)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            paired(model, [("a", [BOS, 12], [12, EOS])], device="cpu")
        self.assertFalse(model.engram_muted)

    def test_overlong_not_truncated_and_duplicate_fails(self):
        sample = {"record_id": "id", "text": "x" * MAX_CTX}
        panel, excluded = prepare([sample], ToyTokenizer())
        self.assertEqual(panel, [])
        self.assertEqual(excluded, [{"id": "id", "tokens": MAX_CTX + 1}])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare([sample, sample], ToyTokenizer())
