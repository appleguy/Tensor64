"""Prepare a pending G2-B bundle and finalize it only with screened shard 1.

Neither command grants launch authority. All paths in the generated bundle are
absolute: stage identical bytes and rewrite/re-pin the bundle for another host.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from experiments.g2b_sft_design.chat_rights_receipt import sha
from experiments.g2b_sft_design.production_p2_binding import TOKENIZER, open_production_p2
from experiments.g2b_sft_design.production_replay import load_bundle, receipt_dev_sha, MICRO_BATCH_NOTE
from experiments.g2b_sft_design.capacity_projection import general_capacity, scenario, conservative_plan, bind_stable_record_bounds

SCHEDULE = {'seeds': [1996, 1997], 'updates': 22900, 'branch_step': 19465,
    'batch_size': 16, 'micro_batch': 16, 'seq_len': 256, 'grad_accum': 32,
    'memory_note': MICRO_BATCH_NOTE, 'warmup': 100,
    'lr': 0.002, 'min_lr_frac': 0.1, 'wsd_cooldown_frac': 0.15,
    'qat_bits': 4, 'qat_scale': 'q15', 'unique_target': 5000000}
RULES = {'schema': 't64-g2b-branch-rules-v1', 'phases': ['decay', 'sft'],
         'role': 'TRAIN', 'max_cumulative_chat_uses': 4,
         'rights_and_independent_leakage_required': True}


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha(path)}


def write_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write('\n')


def validate_trainer_config(bundle, arch_path):
    # Use the actual trainer's validation functions, not a second geometry or
    # hyperparameter gate. The bundle seed list, not a hardcoded seed, governs.
    from experiments.t64_quality.train_t64cs import validate_g2b_production_arch, validate_g2b_production_schedule
    schedule = bundle['schedule']
    args = SimpleNamespace(g2b_sft_from=None, seed=schedule['seeds'][0], steps=schedule['updates'],
        batch_size=schedule['batch_size'], seq_len=schedule['seq_len'], grad_accum=schedule['grad_accum'],
        warmup=schedule['warmup'], lr=schedule['lr'], lr_schedule='wsd',
        wsd_cooldown_frac=schedule['wsd_cooldown_frac'], min_lr_frac=schedule['min_lr_frac'],
        qat_bits=schedule['qat_bits'], qat_scale=schedule['qat_scale'], optimizer='adamw',
        weight_decay=0.1, engram_lr_mult=5.0, aux_coef=0.01)
    class Parser:
        def error(self, msg):
            raise ValueError(msg)
    for seed in schedule['seeds']:
        args.seed = seed
        validate_g2b_production_schedule(args, Parser(), schedule['seeds'], schedule)
    validate_g2b_production_arch(json.loads(Path(arch_path).read_text()), 16384)


def prepare(root, store, store_sha, audit, tokenizer, arch, out, seeds=None):
    root, out = Path(root).resolve(strict=True), Path(out).resolve()
    store, audit, tokenizer, arch = (Path(p).resolve(strict=True) for p in (store, audit, tokenizer, arch))
    if sha(tokenizer) != TOKENIZER:
        raise ValueError('candidate tokenizer hash mismatch')
    audit_ref = ref(audit)
    open_production_p2(root=root, tokenizer=tokenizer, store=store, store_sha256=store_sha,
                       audit=audit, audit_sha256=audit_ref['sha256'])
    schedule = dict(SCHEDULE, seeds=list(SCHEDULE['seeds'] if seeds is None else seeds))
    if not schedule['seeds'] or any(type(x) is not int or x < 0 or x >= 2**32 for x in schedule['seeds']) or len(set(schedule['seeds'])) != len(schedule['seeds']):
        raise ValueError('invalid seed list')
    validate_trainer_config({'schedule': schedule}, arch)
    out.mkdir(parents=True, exist_ok=False)
    arch_copy = out / 'architecture.json'
    arch_copy.write_bytes(arch.read_bytes())
    rule = out / 'branch-rules.json'
    write_new(rule, RULES)
    pending = {'schema': 't64-g2b-production-bundle-v1', 'status': 'UNCLEAN', 'schedule': schedule,
        'architecture': ref(arch_copy), 'branch_rules': ref(rule), 'tokenizer': ref(tokenizer),
        'p2': {'root': str(root), 'store': {'path': str(store), 'sha256': store_sha}, 'audit': audit_ref},
        'stable_chat': {'shard': 1, 'pending': True}}
    write_new(out / 'pending-bundle.json', pending)
    return ref(out / 'pending-bundle.json')


def bind_trajectory(bundle, out):
    source = Path(__file__).with_name('trajectory_bound.json')
    target = Path(out) / 'trajectory-bound.json'
    shutil.copyfile(source, target)
    bundle['trajectory_bound'] = ref(target)


def freeze_capacity(bundle, bound, future_chat_unique_labels=None, *, sft_policy="chat-scaled"):
    windows, labels = general_capacity(bound['store'].lengths(), bundle['schedule']['seq_len'])
    plan = conservative_plan(windows, labels, future_chat_unique_labels, stable_general_only=bundle['stable_chat'] == 'none')
    bind_stable_record_bounds(plan, bound.get('manifest', {'records': []}), bound.get('chat_store'))
    bundle['schedule'] = dict(bundle['schedule'], updates=plan['main_updates'], branch_step=plan['branch_step'])
    bundle['reduced_data_exposure'] = plan['reduced_data_exposure']
    if sft_policy not in {'fixed-1280', 'chat-scaled'}:
        raise ValueError('unsupported SFT policy')
    bundle['sft_policy'] = sft_policy
    bundle['capacity_preflight'] = plan
    return plan


def finalize(pending_path, pending_sha, manifest, manifest_sha, out, *, sft_policy="chat-scaled"):
    from experiments.g2b_sft_design import chat_leakage_receipt, chat_rights_receipt
    from experiments.g2b_sft_design.chat_token_store import build_manifest_chat_store
    pending_path, manifest, out = Path(pending_path).resolve(strict=True), Path(manifest).resolve(strict=True), Path(out).resolve()
    if sha(pending_path) != pending_sha or sha(manifest) != manifest_sha:
        raise ValueError('pending bundle or manifest hash mismatch')
    bundle = json.loads(pending_path.read_text())
    if bundle.get('stable_chat') != {'shard': 1, 'pending': True}:
        raise ValueError('bundle is not a pending shard-1 bundle')
    tok = bundle['tokenizer']
    if sha(tok['path']) != tok['sha256'] or tok['sha256'] != TOKENIZER:
        raise ValueError('candidate tokenizer changed')
    out.mkdir(parents=True, exist_ok=False)
    screened, leakage, rights = out / 'stable-screened.json', out / 'leakage.json', out / 'rights.json'
    root = bundle['p2']['root']
    args = ['production_bundle', 'finalize', '--pending', str(pending_path), '--pending-sha', pending_sha,
            '--manifest', str(manifest), '--manifest-sha', manifest_sha, '--out', str(out)]
    lr = chat_leakage_receipt.build(manifest, manifest_sha, screened, leakage, root, args)
    if lr['status'] != 'PASS':
        raise ValueError('leakage screening did not produce an accepted nonempty manifest')
    rr = chat_rights_receipt.build(screened, lr['manifest_sha256'], root, args)
    write_new(rights, rr)
    if rr['status'] != 'PASS':
        raise ValueError('stable chat rights receipt failed')
    chat = out / 'stable-chat.sqlite'
    result = build_manifest_chat_store(screened, lr['manifest_sha256'], tok['path'], TOKENIZER,
        receipt_dev_sha(root), bundle['schedule']['seq_len'], chat)
    bundle['stable_chat'] = {'shard': 1, 'manifest': ref(screened), 'rights': ref(rights),
                             'leakage': ref(leakage), 'chat_store': {'path': str(chat), 'sha256': result['store_sha256']}}
    validate_trainer_config(bundle, bundle['architecture']['path'])
    candidate = out / '.bundle.candidate.json'
    write_new(candidate, bundle)
    try:
        bound = load_bundle(candidate, sha(candidate), tok['path'], allow_unplanned=True)
        freeze_capacity(bundle, bound, sft_policy=sft_policy)
        bind_trajectory(bundle, out)
        validate_trainer_config(bundle, bundle['architecture']['path'])
        candidate.unlink()
        write_new(candidate, bundle)
        load_bundle(candidate, sha(candidate), tok['path'])
        candidate.rename(out / 'bundle.json')
    except BaseException:
        candidate.unlink(missing_ok=True)
        raise
    return ref(out / 'bundle.json')


def finalize_general_only(pending_path, pending_sha, out, future_chat_unique_labels=None, *, sft_policy="chat-scaled"):
    """Build the conditional fallback; no shard, chat store or admission is implied."""
    pending_path, out = Path(pending_path).resolve(strict=True), Path(out).resolve()
    if sha(pending_path) != pending_sha:
        raise ValueError('pending bundle hash mismatch')
    bundle = json.loads(pending_path.read_text())
    if bundle.get('stable_chat') != {'shard': 1, 'pending': True}:
        raise ValueError('bundle is not a pending shard-1 bundle')
    tok = bundle['tokenizer']
    if sha(tok['path']) != tok['sha256'] or tok['sha256'] != TOKENIZER:
        raise ValueError('candidate tokenizer changed')
    bundle['stable_chat'] = 'none'
    bundle['fallback_decay_chat_ratio'] = [61, 120]
    validate_trainer_config(bundle, bundle['architecture']['path'])
    out.mkdir(parents=True, exist_ok=False)
    candidate = out / '.bundle.candidate.json'
    write_new(candidate, bundle)
    try:
        bound = load_bundle(candidate, sha(candidate), tok['path'], allow_unplanned=True)
        freeze_capacity(bundle, bound, future_chat_unique_labels, sft_policy=sft_policy)
        bind_trajectory(bundle, out)
        validate_trainer_config(bundle, bundle['architecture']['path'])
        candidate.unlink()
        write_new(candidate, bundle)
        load_bundle(candidate, sha(candidate), tok['path'])
        candidate.rename(out / 'bundle.json')
    except BaseException:
        candidate.unlink(missing_ok=True)
        raise
    return {**ref(out / 'bundle.json'), 'capacity_preflight': bundle['capacity_preflight']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    for n in ('root', 'store', 'store-sha', 'audit', 'tokenizer', 'arch', 'out'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--seed', type=int, action='append', help='repeat to override candidate seed list')
    f = sub.add_parser('finalize')
    for n in ('pending', 'pending-sha', 'manifest', 'manifest-sha', 'out'):
        f.add_argument('--' + n, required=True)
    n = sub.add_parser('finalize-general-only')
    for name in ('pending', 'pending-sha', 'out'):
        n.add_argument('--' + name, required=True)
    f.add_argument('--sft-policy', choices=['chat-scaled', 'fixed-1280'], default='chat-scaled')
    n.add_argument('--sft-policy', choices=['chat-scaled', 'fixed-1280'], default='chat-scaled')
    n.add_argument('--future-chat-unique-labels', type=int, help='illustrative count only; not admission')
    a = parser.parse_args()
    if a.cmd == 'prepare':
        result = prepare(a.root, a.store, a.store_sha, a.audit, a.tokenizer, a.arch, a.out, a.seed)
    elif a.cmd == 'finalize':
        result = finalize(a.pending, a.pending_sha, a.manifest, a.manifest_sha, a.out, sft_policy=a.sft_policy)
    else:
        result = finalize_general_only(a.pending, a.pending_sha, a.out, a.future_chat_unique_labels, sft_policy=a.sft_policy)
    print(json.dumps(result, sort_keys=True))

if __name__ == '__main__':
    main()
