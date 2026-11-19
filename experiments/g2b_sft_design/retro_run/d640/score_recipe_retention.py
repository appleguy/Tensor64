"""Teacher-forced loss on the incumbent recipe's untouched validation split."""
import argparse
import json
import math
from pathlib import Path

import torch

from experiments.g2b_sft_design.retro_run.d640.audit_incumbent_ce_geometry import RECORDS, TOKENIZER
from experiments.g2b_sft_design.retro_run.d640.profile_matched_pair import queue_guard
from experiments.g2b_sft_design.sft_open import evaluate, load_documents, pack_documents, split, trusted_base_identity
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
from experiments.t64_quality.t64cs_hybrid import build_model

PARENT = '38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3'


def heldout(records, tokenizer, left_len):
    documents = load_documents(records, tokenizer, 512, objective='instruction')
    _, validation = split(documents, .05)
    windows, _ = pack_documents(validation, {}, 512, left_len, 'val')
    labels = sum(w['labels'] for w in windows)
    if not validation or not windows or not labels:
        raise ValueError('empty recipe validation split')
    return windows, len(validation), labels


def receipt_sha(path, receipt):
    value = json.loads(receipt.read_text(encoding='utf8'))['sha256']
    return trusted_base_identity(path, value, receipt)


def checkpoint_identity(path):
    """Bind an unhashed job-40 checkpoint without inventing a digest."""
    st = path.stat()
    return {'path': str(path.resolve()), 'st_dev': st.st_dev, 'st_ino': st.st_ino,
            'st_size': st.st_size, 'st_mtime_ns': st.st_mtime_ns, 'st_ctime_ns': st.st_ctime_ns,
            'sha256': None, 'sha_status': 'deferred to managed reader'}


def rebind(key, path, receipt, identities):
    """Re-check one input after loading: by receipt when it has one, else by its deferred identity."""
    if receipt:
        return receipt_sha(path, receipt)
    if key not in identities or checkpoint_identity(path) != identities[key]:
        raise ValueError('unreceipted input has no matching deferred identity: ' + key)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'control', 'story', 'records', 'tokenizer'):
        ap.add_argument('--' + key, type=Path, required=True)
        ap.add_argument('--' + key + '-receipt', type=Path, required=key not in ('control', 'story'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=511)
    ap.add_argument('--batch', type=int, default=4)
    args = ap.parse_args()
    queue_guard()
    if torch.cuda.device_count() != 1 or '3090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('only the admitted single 3090 is permitted')
    torch.set_num_threads(8)
    sources = {key: getattr(args, key) for key in ('parent', 'control', 'story', 'records', 'tokenizer')}
    receipts = {key: getattr(args, key + '_receipt') for key in sources}
    identities = {key: checkpoint_identity(sources[key]) for key in ('control', 'story')}
    shas = {key: receipt_sha(sources[key], receipts[key]) for key in ('parent', 'records', 'tokenizer')}
    shas.update({key: receipt_sha(sources[key], receipts[key]) if receipts[key] else None
                 for key in ('control', 'story')})
    if (shas['parent'], shas['records'], shas['tokenizer']) != (PARENT, RECORDS, TOKENIZER):
        raise ValueError('parent, incumbent records or tokenizer receipt mismatch')
    tok = load_tokenizer(args.tokenizer)
    apply_qat_bits(4)
    losses, geometry, arch = {}, None, None
    for arm in ('parent', 'control', 'story'):
        ck = torch.load(sources[arm], map_location='cpu', weights_only=False)
        rebind(arm, sources[arm], receipts[arm], identities)
        if arm == 'parent':
            arch = ck['arch_config']
            cfg = arch.get('engram_v2')
            left_len = max(2, max(cfg.get('orders', (2, 3))) - 1) if cfg else 2
            windows, n_records, labels = heldout(args.records, tok, left_len)
            geometry = {'records': n_records, 'windows': len(windows), 'labels': labels, 'left_len': left_len}
        elif (ck['arch_config'] != arch or ck.get('sft_parent_sha256') != PARENT or
              ck.get('sft_steps') != args.steps):
            raise ValueError('continued checkpoint parent, architecture or step mismatch')
        model = build_model(arch).to('cuda:0')
        model.load_state_dict(ck['model_state_dict'], strict=True)
        del ck
        model.enable_qat(True)
        model.set_qat_scale('q15')
        model.moe_dispatch = 'static'
        for block in model.blocks:
            if block.experts is not None:
                block.experts.dispatch_mode = 'static'
        loss = evaluate(model, model, windows, left_len, torch.device('cuda:0'), bs=args.batch)
        if not math.isfinite(loss):
            raise ValueError('nonfinite held-out loss')
        losses[arm] = loss
        del model
        torch.cuda.empty_cache()
    for key in sources:
        if key in identities and checkpoint_identity(sources[key]) != identities[key]:
            raise ValueError('checkpoint identity changed during scoring: ' + key)
        if receipts[key] and receipt_sha(sources[key], receipts[key]) != shas[key]:
            raise ValueError('input identity changed during scoring: ' + key)
    result = {'checkpoint_sha256': {k: shas[k] for k in ('parent', 'control', 'story')},
              'checkpoint_identity': identities,
              'records_sha256': shas['records'], 'tokenizer_sha256': shas['tokenizer'],
              'split': 'incumbent pair_id hash < 50/1000; packed after split',
              'geometry': geometry, 'loss_nats_per_label': losses,
              'delta_to_parent': {arm: losses[arm] - losses['parent'] for arm in ('control', 'story')}}
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
