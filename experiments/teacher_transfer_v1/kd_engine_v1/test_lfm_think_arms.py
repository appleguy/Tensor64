import json
import math
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from lfm_think_arms import build, cut_think, split


class ThinkArms(unittest.TestCase):
    def test_cut_think(self):
        self.assertEqual(cut_think('hmm</think>ans'), '<think>hmm</think>')
        self.assertEqual(cut_think('<think>hmm</think>ans'), '<think>hmm</think>')
        self.assertIsNone(cut_think('still thinking'))

    def test_build_skips_unclosed_and_assembles(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'panel.jsonl').write_text(json.dumps({'prompt': 'q1', 'answer': 'a1'}) + '\n' + json.dumps({'prompt': 'q2', 'answer': 'a2'}) + '\n')
            (d / 'tr.jsonl').write_text(json.dumps({'prompt': 'q1', 'think': '<think>t</think>'}) + '\n' + json.dumps({'prompt': 'q2', 'think': None}) + '\n')
            build(Namespace(panel=d / 'panel.jsonl', traces=d / 'tr.jsonl', out=d / 'o.jsonl'))
            rows = [json.loads(l) for l in (d / 'o.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['messages'][1]['content'], '<think>t</think>a1')

    def test_split_boundary(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        vocab = {'<think>': 0, '</think>': 1, 'a': 2, 'b': 3, '<eot>': 4, '[unk]': 5}
        tok = Tokenizer(models.WordLevel(vocab, unk_token='[unk]')); tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); tok.save(str(d / 'tok.json'))
            lp = lambda ids: [{'token_id': i, 'observed_logp': -1.0, 'top128': []} for i in ids]
            heads = {'windows': [{'window': 0, 'heads': lp([2, 1, 2, 3, 4])}]}  # think = [2,1]; answer = [2,3]; eot dropped
            (d / 'h.json').write_text(json.dumps(heads))
            (d / 'p.jsonl').write_text(json.dumps({'prompt': 'q', 'answer': 'ab'}) + '\n')
            split(Namespace(heads=d / 'h.json', panel=d / 'p.jsonl', tokenizer=str(d / 'tok.json'), out=d / 'o.json'))
            r = json.loads((d / 'o.json').read_text())
            self.assertEqual((r['per_row'][0]['think_tokens'], r['per_row'][0]['answer_tokens']), (2, 2))
            self.assertAlmostEqual(r['arm_a_answer_after_think_bpb'], 2.0 / math.log(2) / 2)
            self.assertAlmostEqual(r['arm_b_think_plus_answer_nll_nats'], 4.0)


if __name__ == '__main__':
    unittest.main()
