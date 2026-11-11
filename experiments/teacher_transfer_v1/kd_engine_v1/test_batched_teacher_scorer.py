import contextlib
import io
import json
import sys
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from batched_teacher_scorer import prepare, run_native, write_requests
from verify_batched_teacher import compare_heads
from nemotron_single_reference import single_requests

class BatchedTeacherTest(unittest.TestCase):
    def test_mellum_chat_and_request_targets(self):
        messages = [{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'AB'}]
        prompt = '<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n'
        full = prompt + 'AB<|im_end|>'
        ids = {prompt: [1, 2], full: [1, 2, 7, 8, 28]}
        def call(path, data):
            if path == '/apply-template': return {'prompt': prompt if len(data['messages']) == 1 else full}
            return {'tokens': ids[data['content']]}
        window = prepare(messages, 'mellum', call)
        self.assertEqual([len(p) for p in window[2]], [2, 3, 4])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'input.bin'; write_requests(path, [window]); raw = path.read_bytes()
        self.assertEqual(raw[:8], b'T64RQ002')
        self.assertEqual(struct.unpack_from('<III', raw, 16), (1, 4, 3))
        offset = 16+12+1+4*4
        self.assertEqual([struct.unpack_from('<IIiI', raw, offset+16*i)[:3] for i in range(3)],
                         [(1, 0, 7), (2, 1, 8), (3, 2, 28)])
    def test_multiturn_template_uses_all_previous_turns(self):
        messages = [{'role':'user','content':'a'}, {'role':'assistant','content':'b'},
                    {'role':'user','content':'c'}, {'role':'assistant','content':'d'}]
        prompt = '<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n'
        full = prompt + 'd<|im_end|>'
        def call(path, data):
            if path == '/apply-template':
                return {'prompt': prompt if len(data['messages']) == 3 else full}
            return {'tokens': [1,2,3] if data['content'] == prompt else [1,2,3,4,28]}
        self.assertEqual(prepare(messages, 'mellum', call)[1], 3)

    def test_mellum_completed_turn_trailing_newline(self):
        messages = [{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'AB'}]
        prompt = '<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n'
        full = prompt + 'AB<|im_end|>\n'
        def call(path, data):
            if path == '/apply-template':
                if len(data['messages']) == 1: return {'prompt': prompt}
                # llama-server defaults to adding another assistant generation header.
                return {'prompt': full if data.get('add_generation_prompt') is False else full + '<|im_start|>assistant\n'}
            if data['content'] == prompt: return {'tokens': [1, 2]}
            self.assertEqual(data['content'], full[:-1])
            return {'tokens': [1, 2, 7, 8, 28]}
        tokens, start, prefixes = prepare(messages, 'mellum', call)
        self.assertEqual((tokens[-1], start, len(prefixes)), (28, 2, 3))

    def test_mellum_prefill_restores_native_eot(self):
        messages = [{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'AB'}]
        prompt = '<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n'
        def call(path, data):
            if path == '/apply-template':
                return {'prompt': prompt if len(data['messages']) == 1 else prompt + 'AB'}
            if data['content'] == prompt: return {'tokens': [1, 2]}
            self.assertEqual(data['content'], prompt + 'AB<|im_end|>')
            return {'tokens': [1, 2, 7, 8, 28]}
        tokens, start, prefixes = prepare(messages, 'mellum', call)
        self.assertEqual((tokens[-1], start, len(prefixes)), (28, 2, 3))

    def test_qwen_thinking_off_template_and_eot(self):
        messages = [{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'AB'}]
        prompt = '<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        full = prompt + 'AB<|im_end|>\n'
        ids = {prompt: [1, 2, 3], full[:-1]: [1, 2, 3, 7, 8, 248046], '<|im_end|>': [248046]}
        def call(path, data):
            if path == '/apply-template':
                self.assertEqual(data['chat_template_kwargs'], {'enable_thinking': False})
                if len(data['messages']) == 1:
                    return {'prompt': prompt}
                self.assertIs(data.get('add_generation_prompt'), False)
                return {'prompt': full}
            return {'tokens': ids[data['content']]}
        tokens, start, prefixes = prepare(messages, 'qwen', call)
        self.assertEqual((tokens[-1], start, len(prefixes)), (248046, 3, 3))

    def test_qwen_real_server_prefill_restores_eot(self):
        sample = json.loads((Path(__file__).parent / 'testdata' / 'qwen36-thinking-off-prefill.json').read_text())
        prompt, full = sample['generation_prompt'], sample['completed_prefill']
        def call(path, data):
            if path == '/apply-template':
                self.assertEqual(data['chat_template_kwargs'], {'enable_thinking': False})
                return {'prompt': prompt if len(data['messages']) == 1 else full}
            return {'tokens': {prompt: [1, 2, 3], full + '<|im_end|>': [1, 2, 3, 7, 8, 248046],
                               '<|im_end|>': [248046]}[data['content']]}
        tokens, start, prefixes = prepare(sample['messages'], 'qwen', call)
        self.assertEqual((tokens[-1], start, len(prefixes)), (248046, 3, 3))
        def wrong(path, data):
            if path == '/apply-template':
                return {'prompt': prompt if len(data['messages']) == 1 else full + 'extra'}
            return call(path, data)
        with self.assertRaisesRegex(ValueError, 'Qwen assistant EOT missing'):
            prepare(sample['messages'], 'qwen', wrong)

    def test_single_requests_keep_each_prefix_and_target(self):
        windows = [([1, 2, 7, 8, 11], 2, [[1, 2], [1, 2, 7], [1, 2, 7, 8]])]
        requests = list(single_requests(windows))
        self.assertEqual([(tokens[:start], tokens[start], prefixes[0])
                          for tokens, start, prefixes in requests],
                         [([1, 2], 7, [1, 2]), ([1, 2, 7], 8, [1, 2, 7]),
                          ([1, 2, 7, 8], 11, [1, 2, 7, 8])])

    def test_native_failure_shows_diagnostics(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(subprocess.CalledProcessError):
            run_native([sys.executable, '-c', 'import sys; print("native-out"); print("native-error", file=sys.stderr); sys.exit(7)'], os.environ.copy())
        self.assertIn('native-out', stderr.getvalue())
        self.assertIn('native-error', stderr.getvalue())

    def test_comparison_reports_all_positions_and_distinguishes_batch(self):
        windows = [([1, 2, 7, 8, 28], 2, [[1, 2], [1, 2, 7], [1, 2, 7, 8]])]
        refs = [{'token_id': t, 'observed_logp': -1.0, 'top128': [{'id':i, 'logprob':-1.0} for i in range(128)]}
                for t in (7, 8, 28)]
        def head(w, p, t, lp):
            return {'window': w, 'position': p, 'token_id': t, 'observed_logp': lp,
                    'top128': [{'id':i, 'logprob':-1.0} for i in range(128)]}
        batch = [head(0, i, t, -1.3 if i == 0 else -1) for i,t in enumerate((7, 8, 28))]
        single = [head(i, 0, t, -1) for i,t in enumerate((7, 8, 28))]
        result = compare_heads(windows, refs, batch, single, .05)
        self.assertTrue(result['failed'])
        self.assertEqual(result['positions_count'], 3)
        self.assertEqual(result['summary']['batch_single_delta']['over_tolerance'], 1)
        self.assertEqual(result['summary']['single_server_delta']['over_tolerance'], 0)
        self.assertEqual((result['positions'][0]['window'], result['positions'][0]['position']), (0, 0))

    def test_bad_template_rejected(self):
        def call(path, data): return {'prompt': 'wrong'}
        with self.assertRaises(ValueError):
            prepare([{'role':'user','content':'a'}, {'role':'assistant','content':'b'}], 'nemotron', call)
    def test_full_vocab_normalization(self):
        binary = os.environ.get('T64_BATCHED_TEST_BINARY')
        if not binary: self.skipTest('set T64_BATCHED_TEST_BINARY to compiled native scorer')
        row = json.loads(subprocess.check_output([binary, '--math-test'], text=True))
        z = math.exp(2) + 255
        self.assertAlmostEqual(row['logZ'], math.log(z), places=9)
        self.assertAlmostEqual(row['observed_logp'], 2-math.log(z), places=9)
        self.assertAlmostEqual(row['captured_mass'], (math.exp(2)+127)/z, places=9)
        self.assertAlmostEqual(row['other_mass'], 128/z, places=9)
        self.assertEqual([x['id'] for x in row['top128']], list(range(128)))

if __name__ == '__main__': unittest.main()
