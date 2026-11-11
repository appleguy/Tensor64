"""Exercise E3 restart through the real trainer on local uint16 shards."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import ARCH
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.paired_sampler import sha


class Interrupted(Exception):
    pass


def tokenizer(merges=()):
    controls = [f'<|t64_{name}|>' for name in ('bos', 'eos', 'eot', 'pad', 'system', 'user', 'assistant', 'think_start', 'think_end')]
    vocab = {v: i for i, v in enumerate(controls)}
    vocab.update({'a': 9, 'b': 10, 'ab': 11, 'c': 12, 'd': 13, 'e': 14, 'f': 15})
    t = Tokenizer(models.BPE(vocab=vocab, merges=list(merges)))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    return t


class TrainerResumeTest(unittest.TestCase):
    def test_resume_both_arms_and_corrupt_latest(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'data').mkdir()
            source = Tokenizer(models.BPE(vocab={'<|endoftext|>': 0, 'a': 1, 'b': 2}, merges=[]))
            source.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            source.decoder = decoders.ByteLevel()
            source.save(str(root / 'source.json'))
            tokenizer().save(str(root / 'p16.json'))
            tokenizer([('a', 'b')]).save(str(root / 'c16.json'))
            (root / 'arch.json').write_text(json.dumps(ARCH))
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
            original_save = trainer.atomic_save
            for arm in ('p16', 'c16'):
                def run(name, interrupt=False):
                    save = root / name
                    argv = ['trainer', '--data-dir', str(root / 'data'), '--save-dir', str(save),
                            '--tokenizer', str(paths[arm]), '--arch-file', str(paths['arch']),
                            '--e3v2-spec', str(spec), '--e3v2-spec-sha', sha(spec), '--e3v2-arm', arm,
                            '--e3v2-resume', '--e3v2-checkpoint-every', '1', '--e3v2-prefetch',
                            '--e3v2-global-target-ce', '--steps', '6', '--batch-size', '2', '--seq-len', '4',
                            '--grad-accum', '2', '--seed', '1996', '--device', 'cpu', '--mix', 'general=1',
                            '--no-persona-eval', '--log-every', '1', '--val-every', '100', '--ckpt-every', '100',
                            '--warmup', '0', '--qat-start-frac', '0.3333333333']
                    def crash_after_save(payload, path, **kwargs):
                        original_save(payload, path, **kwargs)
                        if interrupt and path.name == 'latest.pt' and payload['step'] == 4:
                            raise Interrupted()
                    with patch.object(sys, 'argv', argv), patch.object(trainer, 'atomic_save', side_effect=crash_after_save), \
                         patch('experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.tokenizer_identity.verify_identity', return_value={}), \
                         contextlib.redirect_stdout(io.StringIO()):
                        trainer.main()
                    return save
                reference = run(arm + '-reference')
                with self.assertRaises(Interrupted):
                    run(arm + '-resume', True)
                save = root / (arm + '-resume')
                latest = save / 'latest.pt'
                original = latest.read_bytes()
                altered = torch.load(latest, weights_only=False)
                altered['e3v2_resume_contract']['seed'] = 42
                torch.save(altered, latest)
                with self.assertRaisesRegex(ValueError, 'checkpoint contract'):
                    run(arm + '-resume')
                latest.write_bytes(original)
                latest.write_bytes(b'partial')
                resumed = run(arm + '-resume')
                refrows = [json.loads(x) for x in (reference / 'progress.jsonl').read_text().splitlines()]
                rows = [json.loads(x) for x in (resumed / 'progress.jsonl').read_text().splitlines()]
                self.assertEqual([x['loss'] for x in refrows], [x['loss'] for x in rows])
                for key in ('document_stream_sha256', 'total_bytes', 'total_real_tokens', 'total_padded_positions'):
                    self.assertEqual([x['e3v2'][key] for x in refrows], [x['e3v2'][key] for x in rows], key)
                a = torch.load(reference / 'final.pt', weights_only=False)['model_state_dict']
                b = torch.load(resumed / 'final.pt', weights_only=False)['model_state_dict']
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]), key)
