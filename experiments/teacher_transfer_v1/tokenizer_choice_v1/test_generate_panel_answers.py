import unittest
import json
import tempfile
from pathlib import Path
import torch
from experiments.teacher_transfer_v1.tokenizer_choice_v1.generate_panel_answers import generate, completed_ids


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
        self.assertFalse(result['context_clipped'])
    def test_eviction_during_answer_is_logged(self):
        # prompt is 6 tokens, fits context 7; the third forward (two answer tokens in) slides BOS out mid-answer
        result = generate(Model([12, 13, 1]), Tokenizer(), 'question', 'cpu', context=7)
        self.assertTrue(result['prompt_clipped'])
        self.assertEqual(result['prompt_tokens_evicted'], 1)
        self.assertFalse(generate(Model([12, 1]), Tokenizer(), 'question', 'cpu', context=7)['prompt_clipped'])
    def test_eot_and_clip_and_left_context(self):
        model = Model([12, 2])
        result = generate(model, Tokenizer(), 'q', 'cpu', context=4)
        self.assertEqual(model.inputs[0], ([10, 11, 2, 6], [0, 5]))
        self.assertTrue(result['prompt_clipped'])
        self.assertTrue(result['context_clipped'])
        self.assertTrue(result['stopped_at_eot'])
        self.assertFalse(result['stopped_at_eos'])
        self.assertFalse(result['clipped'])
        self.assertTrue(generate(Model([12]), Tokenizer(), 'q', 'cpu', limit=1)['clipped'])


class ResumeTests(unittest.TestCase):
    def test_resume_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'answers.jsonl'
            row = {'prompt_id': 'a', 'model_seed': 1996, 'arm': '12k'}
            self.assertEqual(completed_ids(path, [{'id': 'a'}], 1996, '12k'), set())
            path.write_text(json.dumps(row) + '\n', encoding='utf8')
            self.assertEqual(completed_ids(path, [{'id': 'a'}], 1996, '12k'), {'a'})
            self.assertEqual(completed_ids(path, [{'id': 'a'}], 1997, '12k'), set())
            with path.open('a', encoding='utf8') as f:
                f.write(json.dumps(row) + '\n')
            with self.assertRaises(ValueError):
                completed_ids(path, [{'id': 'a'}], 1996, '12k')
