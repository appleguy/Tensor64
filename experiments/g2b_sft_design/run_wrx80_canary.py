"""Run the bounded general-only trainer twice and compare exact resume state.

Requires an explicit CUDA lease and a *staged pending* bundle. This is a
comparison test only, not training admission, a production run or promotion.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
# Must be set before CUDA is first initialized; child training processes inherit it.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import torch

from experiments.g2b_sft_design.stage_wrx80 import digest


def compare(a, b, path='root', *, rtol=1e-4, atol=1e-5):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(path + ': tensor contract changed')
        if a.is_floating_point():
            if not torch.allclose(a, b, rtol=rtol, atol=atol, equal_nan=False):
                raise AssertionError(path + ': tensor values differ')
        elif not torch.equal(a, b):
            raise AssertionError(path + ': integer tensor differs')
    elif isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or not np.array_equal(a, b):
            raise AssertionError(path + ': array differs')
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise AssertionError(path + ': mapping keys differ')
        for k in a:
            compare(a[k], b[k], f'{path}.{k}', rtol=rtol, atol=atol)
    elif isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError(path + ': sequence differs')
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{path}[{i}]', rtol=rtol, atol=atol)
    elif isinstance(a, float):
        if not isinstance(b, float) or not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
            raise AssertionError(path + ': float differs')
    elif type(a) is not type(b) or a != b:
        raise AssertionError(path + ': value differs')


def run(bundle, bundle_sha, out):
    bundle, out = Path(bundle).resolve(strict=True), Path(out).resolve()
    if out.exists():
        raise FileExistsError('use a new diagnostic output directory')
    if digest(bundle) != bundle_sha:
        raise ValueError('pending canary bundle SHA mismatch')
    b = json.loads(bundle.read_text())
    if b.get('stable_chat') != {'shard': 1, 'pending': True}:
        raise ValueError('requires staged pending bundle, never an admitted run bundle')
    schedule = b.get('schedule', {})
    if (schedule.get('batch_size'), schedule.get('micro_batch'), schedule.get('grad_accum'), schedule.get('seq_len')) != (16, 16, 32, 256):
        raise ValueError('canary requires pinned 16x32, 131072-slot update geometry')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('canary requires CUDA_VISIBLE_DEVICES=0 (physical GPU index 0)')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; lease and select WRX80 physical GPU0 before running')
    out.mkdir(parents=True)
    base = [sys.executable, '-m', 'experiments.t64_quality.train_t64cs', '--data-dir', str(out),
        '--tokenizer', b['tokenizer']['path'], '--arch-file', b['architecture']['path'],
        '--g2b-general-canary-bundle', str(bundle), '--g2b-general-canary-bundle-sha', bundle_sha,
        '--device', 'cuda', '--no-persona-eval', '--mix', 'general=1', '--steps', '200',
        '--batch-size', str(schedule['micro_batch']), '--seq-len', str(schedule['seq_len']),
        '--grad-accum', str(schedule['grad_accum']), '--warmup', '100', '--qat-start-frac', '0.85',
        '--lr', '0.002', '--lr-schedule', 'wsd', '--wsd-cooldown-frac', '0.15', '--min-lr-frac', '0.1',
        '--qat-scale', 'q15', '--optimizer', 'adamw', '--log-every', '1', '--val-every', '200',
        '--val-seqs', '2', '--ckpt-every', '200', '--finite-guard', 'abort']
    full, resumed = out / 'continuous', out / 'resumed'
    for directory, extra in [(full, []), (resumed, ['--g2b-general-canary-stop-at', '100']), (resumed, [])]:
        subprocess.run([*base, '--save-dir', str(directory), *extra], check=True)
    a = torch.load(full / 'latest.pt', map_location='cpu', weights_only=False)
    c = torch.load(resumed / 'latest.pt', map_location='cpu', weights_only=False)
    for key in ('step', 'tokens_seen', 'model_state_dict', 'optimizer', 'sampler_state', 'torch_rng', 'cuda_rng'):
        compare(a[key], c[key], key)
    if 'python_rng' in a or 'python_rng' in c:
        compare(a.get('python_rng'), c.get('python_rng'), 'python_rng')
    def losses(directory):
        rows = [json.loads(line) for line in (directory / 'progress.jsonl').read_text().splitlines()]
        return [(row['step'], row['g2b_general_canary_nll']) for row in rows]
    la, lb = losses(full), losses(resumed)
    if [x[0] for x in la] != list(range(1, 201)) or [x[0] for x in lb] != list(range(1, 201)):
        raise AssertionError('incomplete per-step canary losses')
    compare(la, lb, 'per-step-nll')
    (out / 'CANARY_PASS.json').write_text(json.dumps({'status':'PASS', 'diagnostic_only': True,
        'steps': 200, 'stop_at': 100, 'rtol': 1e-4, 'atol': 1e-5,
        'bundle_sha256': bundle_sha}, indent=2) + '\n')
    print('GENERAL-ONLY RESUME CANARY PASS (not production admission)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True); p.add_argument('--bundle-sha', required=True); p.add_argument('--out', required=True)
    a = p.parse_args(); run(a.bundle, a.bundle_sha, a.out)

if __name__ == '__main__':
    main()
