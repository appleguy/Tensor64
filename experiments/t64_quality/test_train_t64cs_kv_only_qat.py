"""Tiny synthetic CPU checks for the stock trainer's KV-only QAT contract."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from codesign.two_position_host.numerics import kv_only_qat as kv
from experiments.t64_quality import test_train_t64cs_accum_ramp_v1 as fixture

PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working')
ARCH = {**fixture.ARCH, 'd_model': 128, 'head_dim': 64, 'shared_ffn_hidden': 128,
        'loops': 2, 'kv_share_loops': True}


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


class TrainerKVTest(unittest.TestCase):
    def run_trainer(self, root, name, extra):
        with mock.patch.object(fixture, 'ARCH', ARCH):
            return fixture.run(root, name, extra)

    def test_enabled_pause_resume_matches_uninterrupted_optimizer(self):
        with tempfile.TemporaryDirectory(prefix='b-wza2-kv-stock-', dir=PRIVATE) as tmp:
            root = Path(tmp)
            args = ['--steps', '3', '--kv-only-qat']
            with mock.patch.object(kv, 'kv_ste', wraps=kv.kv_ste) as quantize:
                expected = self.run_trainer(root, 'full', args)
                self.assertGreater(quantize.call_count, 0)
            pause = root / 'pause'
            pause.touch()
            self.run_trainer(root, 'resumed', args + ['--no-resume', '--pause-file', str(pause)])
            checkpoint = load(root / 'resumed/latest.pt')
            self.assertEqual(checkpoint[kv.KEY], kv.ON)
            self.assertEqual(checkpoint['step'], 1)
            self.assertTrue(checkpoint['optimizer']['state'])
            self.assertEqual(set(checkpoint['b_wza2_kv_qat_binding']),
                             {'hook_sha256', 'quantizer_sha256', 'model_sha256', 'hybrid_sha256',
                              'trainer_sha256', 'torch_version', 'training_config', 'arch_config'})
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                self.run_trainer(root, 'resumed', ['--steps', '3'])
            with self.assertRaisesRegex(ValueError, 'binding mismatch'):
                self.run_trainer(root, 'resumed', args + ['--lr', '0.01'])
            pause.unlink()
            resumed = self.run_trainer(root, 'resumed', args + ['--pause-file', str(pause)])
            self.assertEqual([r['loss'] for r in expected], [r['loss'] for r in resumed])
            a, b = (load(root / n / 'latest.pt') for n in ('full', 'resumed'))
            for key, value in a['model_state_dict'].items():
                self.assertTrue(torch.equal(value, b['model_state_dict'][key]), key)
            for key, state in a['optimizer']['state'].items():
                for field, value in state.items():
                    other = b['optimizer']['state'][key][field]
                    self.assertTrue(torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other)
            self.assertEqual(load(root / 'full/final.pt')[kv.KEY], kv.ON)

    def test_default_legacy_and_conflicts_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix='b-wza2-kv-stock-', dir=PRIVATE) as tmp:
            root = Path(tmp)
            with mock.patch.object(kv, 'kv_ste', wraps=kv.kv_ste) as quantize:
                self.run_trainer(root, 'legacy', ['--steps', '1'])
                self.assertEqual(quantize.call_count, 0)
            ck = load(root / 'legacy/latest.pt')
            self.assertNotIn(kv.KEY, ck)
            self.assertNotIn('kv_only_qat', json.loads((root/'legacy/run_meta.json').read_text())['args'])
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                self.run_trainer(root, 'legacy', ['--steps', '2', '--kv-only-qat'])
            for option in (['--compile', 'model'], ['--reset-optimizer'], ['--device', 'cuda'],
                           ['--g2b-sft-from', 'ignored'], ['--no-resume']):
                with self.subTest(option=option), self.assertRaises(SystemExit):
                    self.run_trainer(root, 'legacy', ['--steps', '2', '--kv-only-qat', *option])
            for value in ('future', kv.ON):
                bad = copy.deepcopy(ck)
                bad[kv.KEY] = value
                if value == kv.ON:
                    bad['b_wza2_kv_qat_binding'] = {'hook_sha256': 'wrong'}
                torch.save(bad, root/'legacy/latest.pt')
                with self.assertRaises(ValueError):
                    self.run_trainer(root, 'legacy', ['--steps', '2'] + (['--kv-only-qat'] if value == kv.ON else []))


if __name__ == '__main__':
    unittest.main()
