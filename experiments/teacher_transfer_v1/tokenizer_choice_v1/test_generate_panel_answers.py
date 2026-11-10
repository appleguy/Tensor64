import unittest
import torch
from experiments.teacher_transfer_v1.tokenizer_choice_v1.generate_panel_answers import generate


class Tokenizer:
    encode_special_tokens = False
    def encode(self, text, add_special_tokens=False):
        class Enc: ids = [10, 11]
        return Enc()
    def decode(self, ids, skip_special_tokens=True):
        return ','.join(map(str, ids))


class Model:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.inputs = []
    def __call__(self, x, left_ctx):
        self.inputs.append((x.tolist()[0], left_ctx.tolist()[0]))
        logits = torch.zeros((1, x.shape[1], 20))
        logits[0, -1, next(self.outputs)] = 1
        return logits, None


class GenerationTests(unittest.TestCase):
    def test_native_and_eos(self):
        model = Model([12, 1])
        result = generate(model, Tokenizer(), 'question', 'cpu')
        self.assertEqual(model.inputs[0], ([0, 5, 10, 11, 2, 6], [3, 3]))
        self.assertEqual(result['answer'], '12')
        self.assertEqual(result['answer_tokens'], 1)
        self.assertTrue(result['stopped_at_eos'])
        self.assertFalse(result['clipped'])
    def test_eot_and_clip_and_left_context(self):
        model = Model([12, 2])
        result = generate(model, Tokenizer(), 'q', 'cpu', context=4)
        self.assertEqual(model.inputs[0], ([10, 11, 2, 6], [0, 5]))
        self.assertTrue(result['prompt_clipped'])
        self.assertTrue(result['stopped_at_eot'])
        self.assertFalse(result['stopped_at_eos'])
        self.assertFalse(result['clipped'])
        self.assertTrue(generate(Model([12]), Tokenizer(), 'q', 'cpu', limit=1)['clipped'])
