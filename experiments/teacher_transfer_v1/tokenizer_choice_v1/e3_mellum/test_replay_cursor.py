import copy
import itertools
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_schedule import updates
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.replay_cursor import ReplayCursor
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.test_paired_schedule import tok


class ResumeCursorTest(unittest.TestCase):
    def test_paired_reconstruction_with_prefetch(self):
        def source():
            return updates(itertools.cycle(['ab', 'abab', 'ababab']), tok([]), tok([('a', 'b')]),
                           byte_budget=10, batch_size=2, grad_accum=2, seq_len=4)
        baseline = ReplayCursor(source, 6, prefetch=True)
        resumed = None
        try:
            expected = [next(baseline) for _ in range(3)]
            state = baseline.state()
            tail = [next(baseline) for _ in range(3)]
            final = baseline.state()
            resumed = ReplayCursor(source, 6, prefetch=True)
            resumed.restore(state)
            self.assertEqual(resumed.state(), state)
            for a in tail:
                b = next(resumed)
                self.assertEqual(a['document_sha256'], b['document_sha256'])
                for arm in ('p16', 'c16'):
                    self.assertTrue((a['arms'][arm]['y'] == b['arms'][arm]['y']).all())
            self.assertEqual(resumed.state(), final)
            tampered = copy.deepcopy(state)
            tampered['bytes'] += 1
            with self.assertRaisesRegex(ValueError, 'does not match'):
                resumed.restore(tampered)
        finally:
            baseline.close()
            if resumed:
                resumed.close()


    def test_sampler_restores_tiny_shards(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_sampler import PairedSampler, sha
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = Tokenizer(models.BPE(vocab={"<|endoftext|>": 0, "a": 1, "b": 2}, merges=[]))
            source.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            source.decoder = decoders.ByteLevel()
            source.save(str(root / 'source.json'))
            tok([]).save(str(root / 'p16.json'))
            tok([('a', 'b')]).save(str(root / 'c16.json'))
            (root / 'arch.json').write_text('{}')
            panel = 'bbbb'
            (root / 'panel.jsonl').write_text(json.dumps({'text': panel, 'sha256': hashlib.sha256(panel.encode()).hexdigest()}) + '\n')
            for family in ('fineweb', 'tinystories', 'instruct'):
                np.array([1, 2, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 1, 0], dtype='<u2').tofile(root / family)
            paths = {'source_tokenizer': root / 'source.json', 'p16': root / 'p16.json',
                     'c16': root / 'c16.json', 'arch': root / 'arch.json', 'panel': root / 'panel.jsonl',
                     **{family: root / family for family in ('fineweb', 'tinystories', 'instruct')}}
            spec = root / 'spec.json'
            spec.write_text(json.dumps({'seed': 1996, 'byte_budget': 10,
                                        'files': {k: {'path': str(v), 'sha256': sha(v)} for k, v in paths.items()}}))
            with patch('experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.tokenizer_identity.verify_identity', return_value={}):
                for arm in ('p16', 'c16'):
                    def sampler():
                        return PairedSampler(spec, sha(spec), arm, paths[arm], paths['arch'], 2, 2, 4, 1996,
                                             prefetch=True, planned_steps=6, resumable=True)
                    baseline, restarted = sampler(), sampler()
                    try:
                        for _ in range(6):
                            baseline.batch(2, torch.device('cpu'))
                        state = baseline.state()
                        restarted.set_state(state)
                        for _ in range(6):
                            expected = baseline.batch(2, torch.device('cpu'))
                            actual = restarted.batch(2, torch.device('cpu'))
                            for a, b in zip(expected, actual):
                                self.assertTrue(torch.equal(a, b))
                        self.assertEqual(baseline.state()['cursor'], restarted.state()['cursor'])
                        self.assertEqual(baseline.stats['document_stream_sha256'], restarted.stats['document_stream_sha256'])
                    finally:
                        baseline.close()
                        restarted.close()

    def test_tiny_torch_training_resume_both_arms(self):
        import io
        import torch
        import torch.nn.functional as F
        torch.set_num_threads(1)
        def factory():
            return updates(itertools.cycle(['ab', 'abab', 'ababab']), tok([]), tok([('a', 'b')]),
                           byte_budget=10, batch_size=2, grad_accum=2, seq_len=4)
        def run(arm, restart):
            torch.manual_seed(40)
            model = torch.nn.Embedding(12, 12)
            opt = torch.optim.AdamW(model.parameters(), lr=.01)
            stream = ReplayCursor(factory, 6, prefetch=True)
            losses = []
            try:
                for step in range(6):
                    item = next(stream)['arms'][arm]
                    x = torch.tensor(item['x'].astype('int64'))
                    y = torch.tensor(item['y'].astype('int64'))
                    y[y == 65535] = -100
                    opt.zero_grad()
                    loss = F.cross_entropy(model(x).reshape(-1, 12), y.reshape(-1))
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                    if restart and step == 2:
                        buffer = io.BytesIO()
                        torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(),
                                    'cursor': stream.state(), 'rng': torch.get_rng_state()}, buffer)
                        stream.close()
                        model = torch.nn.Embedding(12, 12)
                        opt = torch.optim.AdamW(model.parameters(), lr=.01)
                        buffer.seek(0)
                        ck = torch.load(buffer, weights_only=False)
                        model.load_state_dict(ck['model'])
                        opt.load_state_dict(ck['optimizer'])
                        torch.set_rng_state(ck['rng'])
                        stream = ReplayCursor(factory, 6, prefetch=True)
                        stream.restore(ck['cursor'])
                return losses, stream.state(), model.weight.detach().clone()
            finally:
                stream.close()
        for arm in ('p16', 'c16'):
            baseline, resumed = run(arm, False), run(arm, True)
            self.assertEqual(baseline[1], resumed[1])
            self.assertEqual(baseline[0], resumed[0])
            self.assertTrue(torch.equal(baseline[2], resumed[2]))


if __name__ == '__main__':
    unittest.main()
