"""Real training resumes must release temporary checkpoint model tensors."""
import gc
import shutil
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import torch

from experiments.t64_quality import train_t64cs as trainer
from experiments.t64_quality.test_train_t64cs_accum_ramp_v1 import run


def check_resume(tmp_path, reset_optimizer, device):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        original_main = trainer.main

        def run_on_device():
            sys.argv[sys.argv.index('--device') + 1] = device
            original_main()

        args = ['--steps', '3', '--grad-accum', '2', '--ckpt-every', '1', '--keep-ckpts', '3']
        original_atomic_save = trainer.atomic_save

        def retain_step_one(payload, path):
            original_atomic_save(payload, path)
            if Path(path).name == 'latest.pt' and payload['step'] == 1:
                shutil.copyfile(path, tmp_path / 'step_one_resume.pt')

        with mock.patch.object(trainer, 'main', run_on_device), mock.patch.object(trainer, 'atomic_save', retain_step_one):
            reference = run(tmp_path, 'reference', args)
        resumed_dir = tmp_path / 'resumed'
        resumed_dir.mkdir()
        shutil.copyfile(tmp_path / 'step_one_resume.pt', resumed_dir / 'latest.pt')
        original_load, original_save = torch.load, torch.save
        checkpoint_refs, locations, observed_saves = [], [], []

        def tracked_load(path, *pos, **kw):
            checkpoint = original_load(path, *pos, **kw)
            if Path(path) == resumed_dir / 'latest.pt':
                locations.append(kw.get('map_location'))
                checkpoint_refs.extend(weakref.ref(t) for t in checkpoint['model_state_dict'].values())
            return checkpoint

        def checked_save(obj, *pos, **kw):
            gc.collect()
            assert checkpoint_refs, 'resume must actually load the saved model'
            assert all(ref() is None for ref in checkpoint_refs), 'temporary checkpoint tensors survived restoration'
            observed_saves.append(True)
            return original_save(obj, *pos, **kw)

        with mock.patch.object(trainer, 'main', run_on_device), \
             mock.patch.object(trainer.torch, 'load', tracked_load), \
             mock.patch.object(trainer.torch, 'save', checked_save):
            resumed = run(tmp_path, 'resumed', args + (['--reset-optimizer'] if reset_optimizer else []))
        assert observed_saves and locations == ['cpu']
        assert [row['step'] for row in resumed] == [2, 3]
        assert resumed[-1]['tokens_seen'] == reference[-1]['tokens_seen']
        if not reset_optimizer:
            # Optimizer, sampler and RNG resume must retain exact training behavior.
            assert [row['loss'] for row in resumed] == [row['loss'] for row in reference[1:]]
            expected = original_load(tmp_path / 'reference' / 'final.pt', weights_only=False)
            actual = original_load(resumed_dir / 'final.pt', weights_only=False)
            for name, tensor in expected['model_state_dict'].items():
                assert torch.equal(tensor, actual['model_state_dict'][name]), name
    finally:
        torch.set_num_threads(previous_threads)


class ResumeMemoryTests(unittest.TestCase):
    """Set TMPDIR (Mac) or TEMP/TMP (WRX) to admitted visible scratch before running."""

    def check_case(self, reset_optimizer, device):
        with tempfile.TemporaryDirectory(prefix='t64-resume-memory-') as directory:
            check_resume(Path(directory), reset_optimizer, device)

    def test_cpu_restore_optimizer(self):
        self.check_case(False, 'cpu')

    def test_cpu_reset_optimizer(self):
        self.check_case(True, 'cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_restore_optimizer(self):
        self.check_case(False, 'cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_reset_optimizer(self):
        self.check_case(True, 'cuda')


if __name__ == '__main__':
    unittest.main()
