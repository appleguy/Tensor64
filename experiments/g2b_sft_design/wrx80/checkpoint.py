"""Read-only runbook checkpoint gate; never launch or repair a run."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def check(path, stable, seed, step, phase, branch=None, origin=None):
    path = Path(path)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if (ck.get('g2b_production_bundle_sha256') != stable
            or ck.get('g2b_production_update_contract', {}).get('seed') != seed
            or ck.get('step') != step or ck.get('sampler_state', {}).get('phase') != phase
            or (branch is not None and ck.get('g2b_branch_bundle_sha256') != branch)
            or (origin is not None and ck.get('g2b_sft_main_sha256') != origin)):
        raise ValueError('checkpoint does not match frozen run, phase, or boundary')
    if phase == 'stable' and not ck.get('g2b_production_boundaries', {}).get('branch_saved'):
        raise ValueError('checkpoint is not a branch hold')
    if phase in ('decay', 'sft') and ck.get('qat_enabled') is not True:
        raise ValueError('checkpoint is not QAT enabled')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {'path': str(path.resolve()), 'sha256': h.hexdigest(), 'step': step, 'phase': phase}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--path', required=True); p.add_argument('--stable', required=True)
    p.add_argument('--seed', required=True, type=int); p.add_argument('--step', required=True, type=int)
    p.add_argument('--phase', required=True, choices=['stable', 'decay', 'sft'])
    p.add_argument('--branch'); p.add_argument('--origin')
    a = p.parse_args()
    print(json.dumps(check(a.path, a.stable, a.seed, a.step, a.phase, a.branch, a.origin)))


if __name__ == '__main__':
    main()
