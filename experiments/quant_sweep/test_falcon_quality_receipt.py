"""Host-only receipt tests with tiny deterministic tensors; no pretrained model load."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from experiments.quant_sweep import falcon_n64 as F


class ToyTokenizer:
    chat_template = 'toy'

    def __call__(self, answer, **kw):
        return {'input_ids': {'a': [0], 'bb': [1, 2], 'é': [3]}[answer]}


class ToyModel:
    def __init__(self, candidate=False):
        self.table = torch.tensor([[2., 0., -1., .2], [0., 3., 1., .5],
                                   [-.5, .3, 2., .7], [1.2, .4, .1, 2.]])
        if candidate:
            self.table += torch.tensor([-1.8, 1.7, .2, -.4])

    def __call__(self, ids, **kw):
        return SimpleNamespace(logits=self.table[ids])


class ToyQuantBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=[])
        self.block = torch.nn.Module()
        self.block.body = torch.nn.Linear(32, 8, bias=False)
        self.embedding = torch.nn.Embedding(4, 32)
        self.lm_head = torch.nn.Linear(32, 4, bias=False)

    def get_input_embeddings(self):
        return self.embedding


class QualityReceiptTest(unittest.TestCase):
    def setUp(self):
        self.items = [{'id': f'i{k}', 'src': 'toy', 'question': f'q{k}', 'answer': a}
                      for k, a in enumerate(['a', 'bb', 'é'])]
        self.patches = [mock.patch.object(F, 'prompt_ids', side_effect=lambda tok, q: [{'q0': 0, 'q1': 1, 'q2': 3}[q]]),
                        mock.patch.object(F, 'stops_of', return_value=[0]),
                        mock.patch.object(F, 'generate_one', return_value=[0, 1])]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_saved_rows_recompute_summary_with_token_and_utf8_weights(self):
        rows0, lp, gens0, acc0, item_gens0 = F.evaluate(ToyModel(), ToyTokenizer(), self.items, [])
        ref = {'lp': lp, 'gen': [], 'item_gen': [g['gen_ids'] for g in item_gens0]}
        rows, _, gens, acc, item_gens = F.evaluate(ToyModel(True), ToyTokenizer(), self.items, [], ref)
        summary = F.summarize(rows, gens, acc, False, item_gens)
        summary0 = F.summarize(rows0, gens0, acc0, True)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            F.write_item_metrics(out, 'fp32', rows0)
            F.write_item_metrics(out, 'candidate', rows)
            for name, source_rows in [('fp32', rows0), ('candidate', rows)]:
                raw = (out / f'{name}.items.metrics.jsonl').read_text()
                self.assertTrue(raw.endswith('\n'))
                self.assertEqual([json.loads(line) for line in raw.splitlines()], source_rows)
            saved = [json.loads(line) for line in (out / 'candidate.items.metrics.jsonl').read_text().splitlines()]
        self.assertEqual([r['n'] for r in saved], [1, 2, 1])
        self.assertEqual([r['answer_bytes'] for r in saved], [1, 2, 2])
        self.assertEqual([r['top1_correct'] for r in saved], [0, 2, 0])
        tokens = sum(r['n'] for r in saved)
        self.assertEqual(tokens, summary['tokens'])
        self.assertEqual(sum(r['kl_sum'] for r in saved) / tokens, summary['kl'])
        self.assertEqual(sum(r['top1_correct'] for r in saved) / tokens, summary['top1'])
        self.assertEqual(sum(r['nats'] for r in saved) / tokens, summary['loss_nats_tok'])
        self.assertAlmostEqual(sum(r['nats'] / math.log(2) / r['answer_bytes'] for r in saved) / len(saved), summary['bpb'])
        self.assertGreater(summary['kl'], 0)
        self.assertNotAlmostEqual(sum(r['kl'] for r in saved) / len(saved), summary['kl'])
        self.assertEqual(summary0['tokens'], tokens)
        self.assertTrue(all('kl_sum' not in r and 'top1_correct' not in r for r in rows0))

    def test_progress_is_one_line_per_ten_teacher_forced_items(self):
        items = [{**self.items[0], 'id': f'i{k}'} for k in range(21)]
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            F.evaluate(ToyModel(), ToyTokenizer(), items, [])
        self.assertEqual(log.getvalue().splitlines(), ['teacher-forced 10/21', 'teacher-forced 20/21'])

    def test_headroom_is_recorded_by_module(self):
        torch.manual_seed(7)
        spec = F.parse('fmt=w8_g32,q=rtn,mac=exact,hr=2,head=w8_lpv_row')
        with tempfile.TemporaryDirectory() as td:
            model, info = F.build(ToyQuantBase(), spec, {}, Path(td))
        self.assertEqual(info['headroom_by_module'], {'block.body': 2, 'lm_head': 2})
        self.assertEqual([m.headroom for m in model._rsp_mods], [2, 2])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
