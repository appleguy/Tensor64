import json
import math
from pathlib import Path
import tempfile
import unittest
from teacher_answer_quality import score, compare
from nemotron_single_reference import answer_only, native_command, prepare_generic, runtime_env, server_command, single_requests


class QualityTest(unittest.TestCase):
    def test_answer_only_excludes_eot_but_keeps_last_answer_token(self):
        window = ([1, 2, 7, 8, 99], 2, [[1, 2], [1, 2, 7], [1, 2, 7, 8]])
        singles = list(single_requests([answer_only(window)]))
        self.assertEqual([tokens[start] for tokens, start, _ in singles], [7, 8])
        with self.assertRaisesRegex(ValueError, 'no token targets'):
            answer_only(([1, 99], 1, [[1]]))

    def test_generic_template_scores_only_reference_answer(self):
        answer = 'ok'
        prompt = '<|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
        full = prompt + answer + '<turn|>'

        def call(path, body):
            if path == '/apply-template':
                if body['chat_template_kwargs'] != {'enable_thinking': False}:
                    raise AssertionError('thinking-off setting missing')
                return {'prompt': prompt if body['add_generation_prompt'] else full}
            return {'tokens': [ord(char) for char in body['content']]}

        window = prepare_generic([{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': answer}], call)
        singles = list(single_requests([answer_only(window)]))
        self.assertEqual([tokens[start] for tokens, start, _ in singles], [ord('o'), ord('k')])

    def test_generic_template_finds_short_answer_before_control_token(self):
        answer = 'text'
        prompt = '<|turn>user\nQ<turn|>\n<|turn>model\n'
        full = prompt + answer + '<|end_of_text|>'

        def call(path, body):
            if path == '/apply-template':
                return {'prompt': prompt if body['add_generation_prompt'] else full}
            return {'tokens': [ord(char) for char in body['content']]}

        window = prepare_generic([{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': answer}], call)
        singles = list(single_requests([answer_only(window)]))
        self.assertEqual([tokens[start] for tokens, start, _ in singles], [ord(char) for char in answer])

    def test_generic_template_accepts_answer_at_end_of_tokenized_input(self):
        answer = 'done'
        prompt = '<|turn>user\nQ<turn|>\n<|turn>model\n'
        full = prompt + answer

        def call(path, body):
            if path == '/apply-template':
                return {'prompt': prompt if body['add_generation_prompt'] else full}
            return {'tokens': [ord(char) for char in body['content']]}

        window = prepare_generic([{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': answer}], call)
        singles = list(single_requests([answer_only(window)]))
        self.assertEqual([tokens[start] for tokens, start, _ in singles], [ord(char) for char in answer])

    def test_cpu_mode_disables_gpu_and_sets_thread_counts(self):
        from types import SimpleNamespace
        args = SimpleNamespace(cpu=True, threads=4, gpu_index=1, server_exe='llama-server.exe',
                               native='native.exe', model='granite.gguf', port=19763,
                               chat_template_check='generic', cpu_backend_dir='cpu-backends')
        server = server_command(args)
        self.assertEqual(server[server.index('--n-gpu-layers')+1], '0')
        self.assertEqual(server[server.index('--threads')+1], '4')
        self.assertEqual(server[server.index('--threads-batch')+1], '4')
        self.assertEqual(server[server.index('--device')+1], 'none')
        self.assertEqual(runtime_env(args)['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(runtime_env(args)['GGML_CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(runtime_env(args)['T64_GGML_BACKEND_DIR'], 'cpu-backends')
        self.assertEqual(native_command(args, 'requests.bin'), ['native.exe', 'granite.gguf',
                                                               'requests.bin', '4', '--cpu'])

    def test_gpu_mode_keeps_existing_device_and_thread_arguments(self):
        from types import SimpleNamespace
        args = SimpleNamespace(cpu=False, threads=4, gpu_index=1, server_exe='llama-server.exe',
                               native='native.exe', model='granite.gguf', port=19763,
                               chat_template_check='generic')
        server = server_command(args)
        self.assertEqual(server[server.index('--device')+1], 'CUDA0')
        self.assertEqual(server[server.index('--n-gpu-layers')+1], '99')
        self.assertEqual(runtime_env(args)['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(native_command(args, 'requests.bin'), ['native.exe', 'granite.gguf',
                                                               'requests.bin', '8'])

    def test_observed_token_outside_top128_and_paired_bpb(self):
        panel = [{'answer': 'ab'}, {'answer': 'é'}]
        def doc(path, scores):
            windows = [{'window': i, 'heads': [{'position': 0, 'token_id': 999,
                        'observed_logp': lp, 'logZ': math.log(256), 'captured_mass': .5,
                        'top128': [{'id': k, 'logit': 0.0} for k in range(128)]}]}
                       for i, lp in enumerate(scores)]
            path.write_text(json.dumps({'windows': windows, 'positions': len(windows)}, separators=(',', ':')))
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/'a.json', Path(temp)/'b.json'
            doc(a, [-2, -4]); doc(b, [-1, -3])
            value = score(panel, a)
            self.assertEqual((value['answer_bytes'], value['answer_tokens']), (4, 2))
            self.assertAlmostEqual(value['answer_bpb'], 6 / (4 * math.log(2)))
            self.assertAlmostEqual(value['nll_per_token'], 3)
            pair = compare(panel, {'a': a, 'b': b})['pairs']['b-minus-a']
            self.assertAlmostEqual(pair['mean_row_bpb_delta'], -1 / (2 * math.log(2)))
            self.assertAlmostEqual(pair['se_row_bpb_delta'], 0)
            doc(a, [-2])
            with self.assertRaisesRegex(ValueError, 'missing windows'): score(panel, a)


if __name__ == '__main__': unittest.main()
