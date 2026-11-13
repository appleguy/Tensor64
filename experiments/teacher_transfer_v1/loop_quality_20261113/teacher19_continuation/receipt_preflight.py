#!/usr/bin/env python3
"""Read-only original-pair receipt preflight. Never launches export or inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

T = Path('/srv/wrx-windows/T/Tensor64/b-vi34-sqresume')
S = T / 'code-t19v2-e3d0a609'
Q = T / 'seeds/quality-queue-19-v2'
E = Path('/srv/wrx-windows/E/Tensor64/b-vi34-sft')
TOK = Path('/srv/wrx-windows/E/Tensor64/g2b-prod-frozen')
V = T / 'teacher19-verifier-9b332cfc/teacher19_verify_receipt.py'
PY = '/home/tech/t64-venv/bin/python'
PINS = {
    'recipe': 'd1144a9f9d2ec1ca3b045d71b535dc720f3b61a7ba76e3eeb169fbc4f2a9d482',
    'manifest': '627c0553a3f25bcb40f54c87046617c0df243c5acf16bd6e38609cc3d3056f37',
    'verifier': '9b332cfc5a0dea7113a6c1e1d24a6e831e85ddd3e50f27b9e5b7eb700bb87588',
}
ARMS = {
    'sqqwen': ('t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS', '851e808af1e534ab56a90b0465d88604686d301b968edbe9e2c0977d5411dc71'),
    'sqnemo': ('t19v2.sqnemo.seed19.sqnemo19.gpu1.EHZKycWr', 'c4aaf81664f09437cbbba5d42da87e5abadf2ecf22274099d2d49a0beffc6ea1'),
}
BASE = 'd2c5f28b36aac9baace74e9ffd6e8d3e099585b895ad59031da2966c5331d444'
MODULES = ('experiments.g2b_sft_design.sft_open', 'experiments.g2b_sft_design.sft_exec_record', 'experiments.g2b_sft_design.templates', 'experiments.g2b_sft_design.export_g3_checkpoint', 'experiments.t64_quality.t64cs_hybrid')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError('sha256 mismatch: ' + str(path))


def run(*args, env=None):
    return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE, env=env, cwd=T).stdout.strip()


def verify():
    manifest = Q / 'teacher19_v2.manifest'
    for name, path in [('recipe', Q / 'teacher19_v2.sh'), ('manifest', manifest), ('verifier', V)]:
        pinned(path, PINS[name])
    # Check every manifest entry, not merely source files, and fail closed.
    run('sha256sum', '--check', str(manifest))
    cmd = (PY, '-P', '-s', str(V))
    run(*cmd, 'tree', '--root', str(S), '--manifest', str(manifest))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(S), PYTHONDONTWRITEBYTECODE='1')
    run(*cmd, 'imports', '--root', str(S), *MODULES, env=env)
    result = {}
    for arm, (run_id, start_sha) in ARMS.items():
        item = arm + '19'
        out = T / ('out-' + item)
        pinned(out / 'execution_start.json', start_sha)
        cfg = dict(seed=19, epochs=1, batch=32, micro=16, lr=5e-5, warmup=8,
                   compile=True, device='cuda:0', base_sha=BASE, out='out-' + item)
        inputs = {'base': E / 'out-C1/final.pt', 'tokenizer': TOK / 'tokenizer.json',
                  'records': E / ('sq-' + arm[2:] + '.jsonl'), 'extra_records': E / 's4_replay3k.jsonl'}
        args = []
        for name, path in inputs.items():
            args += ['--expect-input', name + '=' + str(path)]
        final = run(*cmd, 'receipt', '--out', 'out-' + item, '--run-id', run_id,
                    '--root', str(S), '--manifest', str(manifest), '--expect-config', json.dumps(cfg), *args)
        if len(final) != 64 or any(c not in '0123456789abcdef' for c in final):
            raise ValueError('invalid final SHA for ' + arm)
        result[arm] = {'run_id': run_id, 'start_sha256': start_sha, 'final_sha256': final}
    return {'recipe_sha256': PINS['recipe'], 'manifest_sha256': PINS['manifest'],
            'verifier_sha256': PINS['verifier'], 'arms': result}


if __name__ == '__main__':
    print(json.dumps(verify(), sort_keys=True))
