#!/usr/bin/env python3
"""Build, but never execute, unchanged post-training argv for a mapped WSL cache.

This is not admission, a lease, a receipt verifier, a process owner, or proof of
runtime/VRAM fit. The owner must reserve the attempt atomically and run all
source, copy, runtime, notifier and admission gates before using these commands.
"""
import json
from pathlib import Path
import re

from transfer_plan import FINALS

TOKENIZER_SHA = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
GPU = 'GPU-a2f24189-1da3-8b2b-db58-abba5a12904c'


def absolute(value):
    path = Path(value)
    if not path.is_absolute() or any(x in ('.', '..', '') for x in str(value).split('/')[1:]):
        raise ValueError('paths must be normalized and absolute')
    return path


def commands(cache_root, attempt_root, python, arm, attempt):
    cache, attempts, py = map(absolute, (cache_root, attempt_root, python))
    if arm not in FINALS or not re.fullmatch('[a-z0-9]{8,24}', attempt):
        raise ValueError('invalid arm or attempt')
    # Containment is lexical here; the eventual owner must also reject symlinks
    # and exclusively create the attempt directory at the point of use.
    if cache == attempts or cache in attempts.parents or attempts in cache.parents:
        raise ValueError('cache and output roots must be separate')
    output = attempts / attempt / arm
    if output.exists() or output.is_symlink():
        raise FileExistsError('attempt output already exists')
    orig = cache / 'original'
    t = orig / 't'
    e = orig / 'e'
    tok = orig / 'tokenizer' / 'tokenizer.json'
    src = t / 'code-t19v2-e3d0a609'
    ckpt = t / ('out-' + arm + '19') / 'final.pt'
    export = output / 'export'
    panel = [str(py), '-P', '-s', str(t / 'sft_panel_x.py'), '--tokenizer', str(tok),
             '--records', str(e / 'admitted.jsonl'), '--chunk', '6', '--ckpt', str(ckpt),
             '--export', str(export)]
    env = {'CUDA_VISIBLE_DEVICES': GPU, 'PYTHONPATH': str(src),
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    export_cmd = [str(py), '-P', '-s', '-m', 'experiments.g2b_sft_design.export_g3_checkpoint',
                  '--checkpoint', str(ckpt), '--checkpoint-sha', FINALS[arm],
                  '--architecture', str(orig / 'tokenizer' / 'architecture.json'),
                  '--tokenizer', str(tok), '--tokenizer-sha', TOKENIZER_SHA, '--out', str(export)]
    return {'output': str(output), 'environment': env, 'commands': [
        {'name': 'export', 'argv': export_cmd, 'environment_override': {'CUDA_VISIBLE_DEVICES': ''}},
        {'name': 't75', 'argv': panel + ['--sampler', 't75', '--out', str(output / 'panel-t75')]},
        {'name': 'greedy', 'argv': panel + ['--sampler', 'greedy', '--out', str(output / 'panel-greedy')]},
        {'name': 'loop400', 'argv': panel + ['--sampler', 'greedy', '--only-extra', '--extra-questions',
                     str(t / 'loop_eval_questions.jsonl'), '--chunk', '4', '--out', str(output / 'loop400')]},
    ], 'admitted': False}


def paired_commands(cache_root, attempt_root, python, attempt):
    """One job, ordered arms, one GPU; the returned commands do not run."""
    arms = [commands(cache_root, attempt_root, python, arm, attempt)
            for arm in ('sqqwen', 'sqnemo')]
    return {'arms_in_order': arms, 'same_single_gpu': GPU, 'admitted': False}


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache_root'); p.add_argument('attempt_root'); p.add_argument('python')
    p.add_argument('arm', choices=tuple(FINALS)); p.add_argument('attempt')
    a = p.parse_args()
    print(json.dumps(commands(a.cache_root, a.attempt_root, a.python, a.arm, a.attempt), indent=2))
