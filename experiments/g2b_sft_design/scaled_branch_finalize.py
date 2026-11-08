"""Freeze a supply-scaled SFT plan against an admitted branch and stable hold.

No training or launch is performed. The output is a new hash-pinned branch
bundle; source admissions and the original hold checkpoint remain immutable.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch

from experiments.g2b_sft_design.chat_rights_receipt import sha
from experiments.g2b_sft_design.production_replay import load_bundle, load_branch_bundle, ProductionReplay
from experiments.g2b_sft_design.chat_scaled_plan import plan_branch, checkpoint_selection
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.g2b_sft_design.production_bundle import ref, write_new



def finalize(stable_path, stable_sha, draft_path, draft_sha, hold_path, hold_sha, tokenizer_path, seed, out):
    stable_path, draft_path, hold_path, tokenizer_path = (Path(p).resolve(strict=True) for p in
                                                          (stable_path, draft_path, hold_path, tokenizer_path))
    if sha(stable_path) != stable_sha or sha(draft_path) != draft_sha or sha(hold_path) != hold_sha:
        raise ValueError('stable, draft branch or hold checkpoint hash mismatch')
    stable = load_bundle(stable_path, stable_sha, tokenizer_path)
    branch = load_branch_bundle(draft_path, draft_sha, stable, allow_unplanned=True)
    if type(seed) is not int or seed not in stable['schedule']['seeds']:
        raise ValueError('branch seed is not frozen in the stable bundle')
    ck = torch.load(hold_path, map_location='cpu', weights_only=False)
    state = ck.get('sampler_state', {})
    contract = ck.get('g2b_production_update_contract', {})
    boundary = ck.get('g2b_production_boundaries', {})
    if (ck.get('g2b_production_bundle_sha256') != stable_sha
            or ck.get('step') != stable['schedule']['branch_step']
            or state.get('phase') != 'stable' or not boundary.get('branch_saved')
            or boundary.get('branch_step') != stable['schedule']['branch_step']
            or contract.get('seed') != seed or contract.get('steps') != stable['schedule']['updates']
            or ck.get('g2b_branch_bundle_sha256') is not None):
        raise ValueError('checkpoint is not the matching stable branch hold')
    tokenizer = load_tokenizer(tokenizer_path)
    replay = ProductionReplay(stable, tokenizer, stable['schedule']['seq_len'], seed=seed, left_len=state['left_len'])
    replay.set_state(state)
    plan, limits = plan_branch(replay, branch['sft'], branch['sft_store'], branch['decay_store'], tokenizer)
    payload = json.loads(draft_path.read_text())
    if 'scaled_sft' in payload:
        raise ValueError('branch is already finalized for scaled SFT')
    for phase in ('decay', 'sft'):
        for name in ('manifest', 'rights', 'leakage', 'chat_store'):
            item = payload[phase][name]
            item['path'] = str((draft_path.parent / item['path']).resolve(strict=True))
    payload['scaled_sft'] = {'schema': 't64-g2b-scaled-branch-v1', 'hold_checkpoint_sha256': hold_sha,
                             'draft_branch_sha256': draft_sha, 'seed': seed,
                             'decay_limits_hex': limits.tobytes().hex(), 'plan': plan,
                             'checkpoint_selection': checkpoint_selection(plan['updates'])}
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    candidate = out / '.branch.candidate.json'
    write_new(candidate, payload)
    try:
        load_branch_bundle(candidate, sha(candidate), stable)
        candidate.rename(out / 'branch-bundle.json')
    except BaseException:
        candidate.unlink(missing_ok=True)
        raise
    return {**ref(out / 'branch-bundle.json'), 'sft_status': plan['status'],
            'sft_updates': plan['updates'], 'sft_warmup': plan['warmup']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('stable', 'stable-sha', 'draft', 'draft-sha', 'hold', 'hold-sha', 'tokenizer', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--seed', required=True, type=int)
    a = parser.parse_args()
    print(json.dumps(finalize(a.stable, a.stable_sha, a.draft, a.draft_sha, a.hold, a.hold_sha,
                              a.tokenizer, a.seed, a.out), sort_keys=True))


if __name__ == '__main__':
    main()
