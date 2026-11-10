import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sweep_e1 import (BPEScanModel, CONTROLS, OUT, ROOT, UnigramTrieModel,
                      load_candidate, normalize, percentile, screen_candidate)


class SweepTest(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize('café nai\u0308ve 雪 🦊'), 'cafe naive  ')
        self.assertEqual(normalize('<|t64_eot|>\n'), '<|t64_eot|>\n')

    def test_nearest_rank(self):
        self.assertEqual(percentile([5, 1, 2, 4, 3], .5), 3)
        self.assertEqual(percentile([5, 1, 2, 4, 3], .95), 5)

    def test_chat_prefix_and_percentiles(self):
        rows = [{'prompt': 'p' * 253, 'answer': 'café'},
                {'prompt': 'p' * 252, 'answer': 'ok'}]
        with patch('sweep_e1.load_candidate', return_value=(lambda s: list(s), 100)), \
             patch('sweep_e1.file_sha', return_value='sha'):
            result = screen_candidate('fake', 'fake', rows)
        self.assertEqual(result['prompt_clip_count'], 1)
        self.assertEqual(result['answer_p50'], 2)
        self.assertEqual(result['answer_p95'], 4)
        self.assertEqual(result['bytes_per_token'], 1)

    def test_exhaustive_pair_scan_count(self):
        model = BPEScanModel.__new__(BPEScanModel)
        model.vocab = {'a': 1, 'aa': 2}
        model.ranks = {('a', 'a'): 0}
        pretok = SimpleNamespace(pre_tokenize_str=lambda text: [(text, (0, len(text)))])
        model.tok = SimpleNamespace(pre_tokenizer=pretok,
                                    encode=lambda *a, **k: SimpleNamespace(ids=[2, 1]))
        self.assertEqual(model.count('aaa'), 3)  # two probes, then one terminating probe
        model.tok.encode = lambda *a, **k: SimpleNamespace(ids=[1, 2])
        with self.assertRaisesRegex(ValueError, 'differs'):
            model.count('aaa')

    def test_real_bpe_and_unigram_probe_models(self):
        bpe = BPEScanModel(ROOT / 'g2b_tokenizer/p1_v1/tokenizer.json')
        self.assertGreater(bpe.count("don't <|t64_eot|>\n"), 0)
        path = OUT / 'unigram-8192/tokenizer.model'
        if not path.exists():
            self.skipTest('run the 8K unigram fit to test its artifact')
        model = UnigramTrieModel(path)
        self.assertGreater(model.count('hello  world\n<|t64_eot|>\0'), 0)

    def test_p1_ordinary_control_text(self):
        encode, _ = load_candidate(ROOT / 'g2b_tokenizer/p1_v1/tokenizer.json')
        self.assertTrue(encode(' '.join(CONTROLS)))

    def test_unigram_ordinary_control_text(self):
        path = OUT / 'unigram-8192/tokenizer.model'
        if not path.exists():
            self.skipTest('run the 8K unigram fit to test its artifact')
        encode, _ = load_candidate(path, True)
        self.assertTrue(encode(' '.join(CONTROLS) + ' café\n'.encode('ascii', 'ignore').decode()))


if __name__ == '__main__':
    unittest.main()
