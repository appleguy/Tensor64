from pathlib import Path
import tempfile
import unittest
import destination_commands as d

class CommandsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name).resolve()
        self.cache, self.out, self.py = str(root/'cache'), str(root/'attempts'), str(root/'venv/bin/python')

    def test_all_original_post_training_commands_and_distinct_pins(self):
        for arm in ('sqqwen', 'sqnemo'):
            p = d.commands(self.cache, self.out, self.py, arm, 'abc12345')
            self.assertFalse(p['admitted'])
            self.assertEqual(p['environment']['CUDA_VISIBLE_DEVICES'], d.GPU)
            export, t75, greedy, loop = p['commands']
            self.assertEqual(export['environment_override']['CUDA_VISIBLE_DEVICES'], '')
            self.assertIn(d.FINALS[arm], export['argv'])
            self.assertIn(d.TOKENIZER_SHA, export['argv'])
            self.assertEqual(t75['argv'][-4:-2], ['--sampler', 't75'])
            self.assertEqual(greedy['argv'][-4:-2], ['--sampler', 'greedy'])
            self.assertEqual([loop['argv'][i+1] for i,x in enumerate(loop['argv']) if x == '--chunk'], ['6','4'])
            self.assertIn('--only-extra', loop['argv'])
            self.assertTrue(loop['argv'][loop['argv'].index('--extra-questions')+1].endswith('/original/t/loop_eval_questions.jsonl'))
            self.assertTrue(all('sft_open.py' not in x for c in p['commands'] for x in c['argv']))

    def test_pair_is_ordered_one_gpu_and_has_separate_outputs(self):
        pair = d.paired_commands(self.cache, self.out, self.py, 'abc12345')
        first, second = pair['arms_in_order']
        self.assertFalse(pair['admitted'])
        self.assertEqual(pair['same_single_gpu'], d.GPU)
        self.assertEqual(first['environment']['CUDA_VISIBLE_DEVICES'], second['environment']['CUDA_VISIBLE_DEVICES'])
        self.assertTrue(first['output'].endswith('/sqqwen'))
        self.assertTrue(second['output'].endswith('/sqnemo'))
        self.assertNotEqual(first['output'], second['output'])

    def test_collision_and_unsafe_paths_are_rejected(self):
        p = d.commands(self.cache, self.out, self.py, 'sqqwen', 'abc12345')
        Path(p['output']).mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            d.commands(self.cache, self.out, self.py, 'sqqwen', 'abc12345')
        for cache, out, attempt in ((self.cache, self.cache+'/out', 'abc12345'),
                                    (self.cache+'/../bad', self.out, 'abc12345'),
                                    (self.cache, self.out, '../bad')):
            with self.subTest(cache=cache, out=out, attempt=attempt), self.assertRaises(ValueError):
                d.commands(cache, out, self.py, 'sqqwen', attempt)

if __name__ == '__main__':
    unittest.main()
