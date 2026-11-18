import unittest
from types import SimpleNamespace

import torch

from experiments.g2b_sft_design.retro_run.d640.eval_tinystories_continuation import (
    CAP, generate, prompts, stop_reason,
)
from experiments.g2b_sft_design.templates import BOS, EOS, EOT


class ToyTokenizer:
    encode_special_tokens = True

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[20 + ord(c) for c in text])


class StoryGenerationTest(unittest.TestCase):
    def test_fail_closed_prompt_prefix_and_context(self):
        records = [{"record_id": "a", "text": "Hello World"}]
        panel = [{"id": "story-a", "prompt": "Hello"}]
        self.assertEqual(prompts(panel, records, ToyTokenizer())[0][0], BOS)
        with self.assertRaises(ValueError):
            prompts(panel * 2, records, ToyTokenizer())
        with self.assertRaises(ValueError):
            prompts([{"id": "story-a", "prompt": "World"}], records, ToyTokenizer())
        too_long = [{"id": "story-a", "prompt": "x" * 128}]
        with self.assertRaises(ValueError):
            prompts(too_long, [{"record_id": "a", "text": "x" * 150}], ToyTokenizer())

    def test_caps_and_control_codes_are_distinct(self):
        self.assertEqual(stop_reason(EOS, CAP), "eos")
        self.assertEqual(stop_reason(EOT, 1), "unexpected_control")
        self.assertIsNone(stop_reason(29, CAP - 1))
        self.assertEqual(stop_reason(29, CAP), "cap")

    def test_padded_batch_scores_real_last_token(self):
        class Model:
            cfg = SimpleNamespace(engram_v2={})

            def __call__(self, tokens, *, left_ctx):
                assert left_ctx.shape == (len(tokens), 2)
                logits = torch.zeros((*tokens.shape, 16))
                for i in range(len(tokens)):
                    for j in range(tokens.shape[1]):
                        label = {10: 12, 11: EOT, 12: EOS}.get(int(tokens[i, j]), 14)
                        logits[i, j, label] = 1
                return logits, None

        self.assertEqual(generate(Model(), [[BOS, 10], [BOS, 13, 11]], "cpu"),
                         [([12, EOS], "eos"), ([EOT], "unexpected_control")])
