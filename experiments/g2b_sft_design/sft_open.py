#!/usr/bin/env python3
"""Open chat SFT for the G2-B P16 path or the D640 8K path (--d640).

Why not the production --g2b-sft-from path: it is bundle-pinned (512 windows/update, 4-epoch cap, min-16-update
schedule), which turns 1,676 records into 13 updates. This script is the owner-waived branch: smaller batches, N epochs.

Reuses the production model, q15 INT4 QAT (on from step 0, as in production SFT), AdamW groups and bf16 autocast.
Targets come from templates.chat(): assistant text and the final assistant EOS are supervised; user/system/markers masked.
Pair-aware (pair_id) hold-out reports validation CE per epoch. The legacy path uses complete 256-token windows;
D640 uses 512-token sequence-packed windows with trainer-style left context and preserves truncated-completion masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast
from experiments.g2b_sft_design.templates import EOS, PAD, IGNORE, chat, document, load_tokenizer
from experiments.g2b_sft_design import sft_exec_record

SEQ = 256
_REC = None  # sft_exec_record.Recorder when --execution-record is set


def validate_sft_pad_abi(cfg):
    # load_tokenizer pins the G2-B/D640 control IDs. A previously masked
    # checkpoint with the old default must not silently treat EOS as PAD.
    if cfg.mask_padding_in_routing and cfg.routing_pad_id != PAD:
        raise ValueError(f"G2-B/D640 routing mask requires PAD ID {PAD}, not {cfg.routing_pad_id}")


def sha16(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def trusted_base_identity(path, sha, receipt_path):
    """Use an existing content receipt only while the source metadata matches."""
    receipt = json.loads(Path(receipt_path).read_text(encoding='utf8'))
    if Path(receipt['path']).resolve() != Path(path).resolve() or receipt['sha256'] != sha:
        raise ValueError('base receipt path or SHA mismatch')
    stat = Path(path).stat()
    for field in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'):
        if getattr(stat, field) != receipt['stat'][field]:
            raise ValueError('base receipt metadata mismatch: ' + field)
    return sha


def check_record_objective(turns, objective):
    """Do not count empty-user corpus continuation as instruction SFT."""
    if objective not in ('instruction', 'continuation'):
        raise ValueError('unknown record objective')
    dialogue = turns[1:] if turns and turns[0][0] == 'system' else turns
    if (not dialogue or len(dialogue) % 2 or
            any(role != ('user' if i % 2 == 0 else 'assistant')
                for i, (role, _) in enumerate(dialogue))):
        raise ValueError('record objective needs alternating user/assistant turns')
    users = [text for role, text in dialogue if role == 'user']
    if any(not isinstance(text, str) for text in users):
        raise ValueError('user turn is not text')
    def visible(text):
        return any(not ch.isspace() and not unicodedata.category(ch).startswith('C') for ch in text)
    if objective == 'instruction' and not all(map(visible, users)):
        raise ValueError('empty user turn for instruction objective; use explicit continuation for corpus-only work')
    if objective == 'continuation' and (len(turns) != 2 or any(map(visible, users))):
        raise ValueError('continuation objective requires exactly one empty-user/assistant pair')


def load_raw_story_documents(path, tok):
    """Complete raw stories, not empty-user chat. Every document learns EOS."""
    docs, seen = [], set()
    for line in Path(path).read_text(encoding='utf8').splitlines():
        r = json.loads(line)
        story = r['text']
        digest = r['record_id']
        if (not isinstance(story, str) or not story.strip()
                or hashlib.sha256(story.encode()).hexdigest() != digest or digest in seen):
            raise ValueError('raw story is empty, misbound or repeated')
        seen.add(digest)
        x, y = document(tok, story)
        if len(x) < 2 or any(t < 9 for t in x[1:]):
            raise ValueError('raw story has no lexical tokens or contains control IDs')
        docs.append(dict(id=digest, group=digest, x=x, y=y, labels=len(y), tokens=len(x)))
    if not docs:
        raise ValueError('empty raw story set')
    return docs


def load_documents(path, tok, seq=SEQ, max_tokens=None, *, objective=None):
    rows = [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]
    return load_document_rows(rows, tok, max_tokens=max_tokens, objective=objective, source=str(path))


def load_document_rows(rows, tok, max_tokens=None, *, objective=None, source='<memory>'):
    accepted = [r for r in rows if r.get('accepted_for_training') is not False]
    if objective is not None:
        if not accepted:
            raise ValueError(f'{source}: zero accepted records for {objective}')
        for r in accepted:
            try:
                check_record_objective(r['turns'], objective)
            except ValueError as exc:
                raise ValueError(f"{source}: record {r['record_id']}: {exc}") from None
    out = []
    for r in accepted:
        x, y = chat(tok, [(role, text) for role, text in r['turns']], max_tokens=max_tokens)
        if r.get('completion_finished') is False:
            y[-1] = IGNORE  # preserve the truncated stream; never teach an invented EOS
        out.append({'id': r['record_id'], 'group': r.get('pair_id') or r['record_id'], 'x': x, 'y': y,
                    'labels': sum(t != IGNORE for t in y), 'tokens': len(x)})
    return out


def load_windows(path, tok, seq=SEQ, *, objective=None):
    out = []
    for w in load_documents(path, tok, seq, max_tokens=seq, objective=objective):
        n = len(w['x'])
        out.append({**w, 'x': w['x'] + [PAD] * (seq - n), 'y': w['y'] + [IGNORE] * (seq - n)})
    return out


def pack_documents(docs, kd, seq, left_len, tag):
    """Pack complete chat documents into trainer-style contiguous seq_len windows with left history."""
    stream_x, stream_y, stream_kd = [], [], []
    for doc in docs:
        offset = len(stream_x)
        stream_x.extend(doc['x']); stream_y.extend(doc['y'])
        for y_idx, ids, probs in kd.get(doc['id'], ()):
            if y_idx < len(doc['y']) and doc['y'][y_idx] != IGNORE:
                stream_kd.append((offset + y_idx, ids, probs))
        stream_x.append(EOS); stream_y.append(IGNORE)
    windows, packed_kd, cursor = [], {}, 0
    for start in range(0, len(stream_x), seq):
        end = min(start + seq, len(stream_x))
        x, y = stream_x[start:end], stream_y[start:end]
        labels = sum(t != IGNORE for t in y)
        if not labels:
            continue
        history = stream_x[max(0, start - left_len):start]
        left = [PAD] * (left_len - len(history)) + history
        wid = f'pack-{tag}-{len(windows):06d}'
        windows.append({'id': wid, 'group': wid, 'x': x + [PAD] * (seq - len(x)),
                        'y': y + [IGNORE] * (seq - len(y)), 'left': left,
                        'labels': labels, 'tokens': len(x)})
        while cursor < len(stream_kd) and stream_kd[cursor][0] < start:
            cursor += 1
        rows = []
        while cursor < len(stream_kd) and stream_kd[cursor][0] < end:
            pos, ids, probs = stream_kd[cursor]
            if y[pos - start] != IGNORE:
                rows.append([pos - start, ids, probs])
            cursor += 1
        if rows:
            packed_kd[wid] = rows
    return windows, packed_kd


def split(windows, holdout_frac):
    train, val = [], []
    for w in windows:
        (val if (sha16(w['group']) % 1000) < holdout_frac * 1000 else train).append(w)
    return train, val


def batches(ws, bs, rng):
    order = list(ws)
    rng.shuffle(order)
    for i in range(0, len(order) - bs + 1, bs):
        yield order[i:i + bs]


def tensors(batch, left_len, device):
    x = torch.tensor([w['x'] for w in batch], dtype=torch.long, device=device)
    y = torch.tensor([w['y'] for w in batch], dtype=torch.long, device=device)
    left = torch.tensor([w.get('left', [PAD] * left_len) for w in batch], dtype=torch.long, device=device)
    return x, y, left


def load_kd(path):
    import gzip
    out = {}
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for l in f:
            r = json.loads(l)
            out[r['id']] = r['kd']
    return out


def kd_targets(mb, kd, device, keep=24):
    """Sparse teacher targets for a micro-batch: (rows, cols, ids [N,keep], probs [N,keep]) restricted to supervised y."""
    rows, cols, ids, probs = [], [], [], []
    keep = max(keep, max((len(tids) for w in mb for _, tids, _ in kd.get(w['id'], ())), default=0))
    for b, w in enumerate(mb):
        for y_idx, tid, p in kd.get(w['id'], ()):
            if w['y'][y_idx] == IGNORE:
                continue
            m = sum(p)
            if m <= 0:
                continue
            rows.append(b); cols.append(y_idx)
            ids.append(tid + [0] * (keep - len(tid))); probs.append([x / m for x in p] + [0.0] * (keep - len(p)))
    if not rows:
        return None
    t = lambda v, dt: torch.tensor(v, dtype=dt, device=device)
    return t(rows, torch.long), t(cols, torch.long), t(ids, torch.long), t(probs, torch.float32)


def lr_at(step, total, warmup, peak, floor_frac, cooldown_frac):
    if step < warmup:
        return peak * (step + 1) / warmup
    cool_start = int(total * (1 - cooldown_frac))
    if step < cool_start:
        return peak
    t = (step - cool_start) / max(1, total - cool_start)
    return peak * (1 - t * (1 - floor_frac))


@torch.no_grad()
def evaluate(model, fwd, ws, left_len, device, bs=16):
    model.eval()
    nll, n = 0.0, 0
    for i in range(0, len(ws), bs):
        x, y, left = tensors(ws[i:i + bs], left_len, device)
        with bf16_autocast(device):
            logits, _ = fwd(x, left_ctx=left)
        nll += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE, reduction='sum').item()
        n += int((y != IGNORE).sum())
    model.train()
    return nll / max(n, 1)


def _train():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--base-sha', required=True)
    ap.add_argument('--base-receipt', type=Path,
                    help='prior trusted SHA and matching stat identity; avoids rehashing base')
    ap.add_argument('--d640', action='store_true', help='D640 8K checkpoint contract; implies sequence packing and 512-token windows')
    ap.add_argument('--seq-len', type=int, default=SEQ)
    ap.add_argument('--sequence-pack', action='store_true', help='pack records into contiguous trainer-style windows')
    ap.add_argument('--threads', type=int, default=0, help='CPU thread count (D640 defaults to 8)')
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--matched-story', type=Path)
    ap.add_argument('--matched-control', type=Path)
    ap.add_argument('--matched-incumbent', type=Path)
    ap.add_argument('--matched-arm', choices=('story', 'control'))
    ap.add_argument('--matched-code-commit')
    ap.add_argument('--record-objective', choices=('instruction', 'continuation', 'raw-story'),
                    help='defaults to instruction for D640; explicit continuation admits only empty-user pairs')
    ap.add_argument('--story-validation', type=Path, help='explicit complete holdout for raw-story only')
    ap.add_argument('--extra-records', type=Path, default=None, help='extra records, always train (val stays that of --records)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--max-updates', type=int, default=None,
                    help='optional exact update budget, no larger than complete epochs')
    ap.add_argument('--batch', type=int, default=32, help='windows per update (micro-batch x accum)')
    ap.add_argument('--micro', type=int, default=16)
    ap.add_argument('--eval-batch', type=int, default=16, help='validation windows per forward pass')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=8)
    ap.add_argument('--cooldown-frac', type=float, default=0.10)
    ap.add_argument('--min-lr-frac', type=float, default=0.1)
    ap.add_argument('--weight-decay', type=float, default=0.1)
    ap.add_argument('--engram-lr-mult', type=float, default=5.0)
    ap.add_argument('--aux-coef', type=float, default=0.01)
    ap.add_argument('--holdout-frac', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=1996)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--profile', action='store_true', help='torch profiler over updates 3-4')
    ap.add_argument('--kd-cache', type=Path, default=None, help='teacher top-k first-student-token cache (build_records.py)')
    ap.add_argument('--kd-weight', type=float, default=0.5, help='loss = (1-w)*CE + w*KD on aligned positions')
    ap.add_argument('--smoke', action='store_true', help='tiny random model on CPU; no base checkpoint')
    ap.add_argument('--execution-record', action='store_true', help='opt-in: write execution_start.json/execution_batches.jsonl/execution_record.json '
                    'into --out (fresh dir only; see sft_exec_record.py). Future runs only; no historical authentication.')
    ap.add_argument('--run-id', default=None, help='execution-record run id (default random)')
    a = ap.parse_args()
    if a.d640:
        a.record_objective = a.record_objective or 'instruction'
        if a.seq_len != 512:
            ap.error('--d640 requires --seq-len 512')
        a.sequence_pack = True
        if a.threads <= 0:
            a.threads = 8
    if a.record_objective == 'raw-story':
        if not a.d640 or not a.story_validation or a.extra_records or a.kd_cache or not a.execution_record:
            ap.error('raw-story requires D640, explicit story validation, execution recording, and no extra records or KD')
    elif a.story_validation:
        ap.error('--story-validation is exclusive to raw-story')
    if a.eval_batch < 1:
        ap.error('--eval-batch must be positive')
    matched = (a.matched_story, a.matched_control, a.matched_incumbent, a.matched_arm, a.matched_code_commit)
    if any(matched) and not all(matched):
        ap.error('all matched pair arguments are required')
    if all(matched) and (not a.d640 or a.record_objective != 'instruction' or
                         a.holdout_frac != .05 or a.seed != 1997 or a.extra_records or
                         a.kd_cache or a.execution_record or a.epochs != 1):
        ap.error('matched pair requires D640 instruction, holdout .05, seed 1997, one epoch and no extra inputs')
    if all(matched) and (len(a.matched_code_commit) != 40 or
                         any(c not in '0123456789abcdef' for c in a.matched_code_commit)):
        ap.error('matched-code-commit must be a full lowercase git commit SHA')
    if a.sequence_pack and a.seq_len < 2:
        ap.error('--seq-len must be at least 2')
    global _REC
    if a.execution_record:
        if a.base_receipt is not None:
            ap.error('--execution-record currently rehashes inputs; cannot combine with --base-receipt')
        sft_exec_record.check_fresh(a.out)
        _REC = sft_exec_record.Recorder(a.out, a.run_id)
    device = torch.device(a.device)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    random.seed(a.seed); torch.manual_seed(a.seed)
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    if a.d640:
        from experiments.t64_quality.train_t64cs_d640 import param_groups
    else:
        from experiments.t64_quality.train_t64cs import param_groups
    input_paths = {'tokenizer': a.tokenizer, 'records': a.records, 'extra_records': a.extra_records, 'kd_cache': a.kd_cache}
    if a.story_validation:
        input_paths['story_validation'] = a.story_validation
    if not a.smoke:
        input_paths['base'] = a.base
    input_ids = {k: sft_exec_record.input_identity(p) for k, p in input_paths.items()} if _REC is not None else {}
    tok = load_tokenizer(a.tokenizer)
    kd_cache = load_kd(a.kd_cache) if a.kd_cache else None
    def load(path):
        objective = {"objective": a.record_objective} if a.record_objective else {}
        if a.sequence_pack:
            return load_documents(path, tok, a.seq_len, **objective)
        if a.seq_len == SEQ:
            return load_windows(path, tok, **objective)
        return load_windows(path, tok, a.seq_len, **objective)
    if a.record_objective == 'raw-story':
        train = load_raw_story_documents(a.records, tok)
        val = load_raw_story_documents(a.story_validation, tok)
        if {w['id'] for w in train} & {w['id'] for w in val}:
            raise ValueError('raw story split overlap')
        source_records = len(train)
    else:
        if all(matched):
            from experiments.g2b_sft_design.retro_run.d640.audit_frozen_story_pair import build_memory_pair
            pair, pair_audit = build_memory_pair(a.matched_story, a.matched_control,
                                                  a.matched_incumbent, tok, a.batch, a.seed)
            if a.records.resolve() != getattr(a, 'matched_' + a.matched_arm).resolve():
                raise ValueError('records path must match selected frozen arm')
            if a.max_updates is None or a.max_updates > pair_audit['story_steps']:
                raise ValueError('matched run update budget exceeds common audited budget')
            a.out.mkdir(parents=True, exist_ok=True)
            manifest = {'audit': pair_audit, 'arm': a.matched_arm, 'code_commit': a.matched_code_commit,
                        'selected_record_ids': {k: [r['record_id'] for r in v] for k, v in pair.items()}}
            with (a.out / 'matched_manifest.json').open('x', encoding='utf8') as stream:
                json.dump(manifest, stream, indent=2, sort_keys=True)
                stream.write('\n')
            windows = load_document_rows(pair[a.matched_arm], tok, objective='instruction')
        else:
            windows = load(a.records)
        source_records = len(windows)
        train, val = split(windows, a.holdout_frac)
    n_main = len(train)
    if a.extra_records:
        train += load(a.extra_records)
    extra_ids = {id(w) for w in train[n_main:]}
    if a.smoke:
        cfg = T64CSConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=a.seq_len,
                          n_physical_layers=1, loops=1, shared_ffn_hidden=64, num_experts=2, expert_ffn_hidden=64, top_k=1,
                          use_engram=False, core_resident=False, n_groups=1,
                          engram_v2=dict(orders=[2, 3], heads=2, d_head=8, rows=[101, 211], table_bits=8, seed=0) if a.d640 else None,
                          moe_route_source='prev_token_early' if a.d640 else 'current')
        ck = None
        base_digest = None
    else:
        base_digest = (input_ids['base']['sha256'] if _REC is not None else
                       trusted_base_identity(a.base, a.base_sha, a.base_receipt) if a.base_receipt else
                       sft_exec_record.file_sha(a.base))
        if base_digest != a.base_sha:
            raise ValueError('base checkpoint SHA mismatch')
        ck = torch.load(a.base, map_location='cpu', weights_only=False)
        if a.base_receipt is not None:
            trusted_base_identity(a.base, a.base_sha, a.base_receipt)
        cfg = T64CSConfig(**ck['arch_config'])
        if a.d640 and (cfg.vocab_size, cfg.d_model, cfg.max_seq_len, cfg.n_physical_layers, cfg.loops, cfg.num_experts) not in ((8192, 640, 512, 2, 2, 10), (4096, 640, 512, 2, 2, 10)):
            raise ValueError('base checkpoint is not the supported D640 8K geometry')
        if a.d640 and (not cfg.use_moe or not cfg.engram_v2 or cfg.moe_route_source != 'prev_token_early' or ck.get('qat_scale') != 'q15'):
            raise ValueError('base checkpoint lacks D640 MoE/EngramV2/prev-token/q15 contract')
    if a.d640 and tok.get_vocab_size() not in (4096, 8192):
        raise ValueError('D640 requires an 8K (frozen or LFM3) or LFM3 4K tokenizer')
    validate_sft_pad_abi(cfg)
    apply_qat_bits(4)
    model = T64CSHybrid(cfg).to(device)
    model.set_qat_scale('q15')
    model.moe_dispatch = 'static'
    for blk in model.blocks:
        if blk.experts is not None:
            blk.experts.dispatch_mode = 'static'
    if ck is not None:
        model.load_state_dict(ck['model_state_dict'], strict=True)
    model.enable_qat(True)
    if a.d640:
        names = [(n, p.requires_grad) for n, p in model.named_parameters()]
        if not model.qat_enabled or not any('experts' in n and rg for n, rg in names) or not any('engram' in n.lower() and rg for n, rg in names):
            raise ValueError('D640 QAT, MoE experts, and EngramV2 must all be trainable')
    model.train()
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
    if a.sequence_pack:
        train, kd_train = pack_documents(train, kd_cache or {}, a.seq_len, left_len, 'train')
        val, _ = pack_documents(val, {}, a.seq_len, left_len, 'val')
        kd = kd_train if kd_cache is not None else None
        extra_ids = set()
    else:
        kd = kd_cache
    fwd = torch.compile(model) if a.compile else model
    opt = torch.optim.AdamW(param_groups(model, a.weight_decay, a.engram_lr_mult), lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=device.type == 'cuda')
    for g in opt.param_groups:
        g['_mult'] = g['lr_mult']
    accum = max(1, a.batch // a.micro)
    per_epoch = len(train) // a.batch
    total = per_epoch * a.epochs
    if total <= 0:
        raise ValueError('not enough packed windows for one update; lower --batch or add records')
    if a.max_updates is not None:
        if not 1 <= a.max_updates <= total:
            raise ValueError('max-updates must be between 1 and the available epoch updates')
        total = a.max_updates
    a.out.mkdir(parents=True, exist_ok=True)
    if _REC is not None:
        for k, p in input_paths.items():
            sft_exec_record.verify_input(p, input_ids[k])
        inputs = dict(input_ids)
        inputs['base'] = dict(input_ids.get('base') or {}, sha256_verified=base_digest, claimed=a.base_sha, smoke=bool(a.smoke))
        inputs.update(windows=source_records, train=len(train), val=len(val))
        cfg_rec = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
        _REC.start(sys.argv[:], cfg_rec, inputs, sft_exec_record.source_identities(Path(__file__).resolve().parents[2]),
                   sft_exec_record.runtime_identity(device), train, extra_ids)
    log = open(a.out / 'sft_log.jsonl', 'a', encoding='utf8')
    meta = {'records': source_records, 'train': len(train), 'val': len(val), 'seq_len': a.seq_len,
            'packed': a.sequence_pack, 'epochs': a.epochs, 'updates': total, 'batch': a.batch,
            'labels_train': sum(w['labels'] for w in train), 'lr': a.lr, 'base_sha': a.base_sha}
    if a.record_objective is not None:
        meta['record_objective'] = a.record_objective
    print(json.dumps(meta), flush=True)
    log.write(json.dumps({'meta': meta}) + '\n')
    rng = random.Random(a.seed)
    # The rematched control deliberately excludes the incumbent holdout.
    # An empty validation set is unavailable, not a perfect loss of zero.
    val0 = evaluate(model, fwd, val, left_len, device, bs=a.eval_batch) if val or not all(matched) else None
    print('epoch0 val_ce', val0, flush=True)
    log.write(json.dumps({'epoch': 0, 'val_ce': val0}) + '\n')
    step, t_run = 0, time.time()
    prof = None
    for epoch in range(1, a.epochs + 1):
        if _REC is not None:
            _REC.epoch_begin(epoch)
        for batch in batches(train, a.batch, rng):
            if _REC is not None:
                _REC.attempt(step, epoch, batch)
            lr = lr_at(step, total, a.warmup, a.lr, a.min_lr_frac, a.cooldown_frac)
            for g in opt.param_groups:
                g['lr'] = lr * g['_mult']
            if a.profile and step == 3:
                prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if device.type == 'cuda' else [])); prof.__enter__()
            t0 = time.time()
            nlab = sum(w['labels'] for w in batch)
            nkd = sum(1 for w in batch for r in (kd.get(w['id'], ()) if kd else ()) if w['y'][r[0]] != IGNORE) if kd else 0
            kd_tot = 0.0
            tot_nll = 0.0
            for i in range(0, a.batch, a.micro):
                mb = batch[i:i + a.micro]
                x, y, left = tensors(mb, left_len, device)
                with bf16_autocast(device):
                    logits, aux = fwd(x, left_ctx=left)
                nll_sum = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE, reduction='sum')
                loss = nll_sum / nlab + a.aux_coef * aux / accum  # global-target CE over the update's labelled tokens
                if kd is not None and nkd:
                    tg = kd_targets(mb, kd, device)
                    loss = (1 - a.kd_weight) * nll_sum / nlab + a.aux_coef * aux / accum
                    if tg is not None:
                        rr, cc, ii, pp = tg
                        lp = F.log_softmax(logits.float()[rr, cc], dim=-1).gather(1, ii)
                        kd_sum = -(pp * lp).sum()
                        kd_tot += kd_sum.item()
                        loss = (1 - a.kd_weight) * nll_sum / nlab + a.kd_weight * kd_sum / nkd + a.aux_coef * aux / accum
                loss.backward()
                tot_nll += nll_sum.item()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                raise FloatingPointError('non-finite gradient at update %d' % step)
            opt.step(); opt.zero_grad(set_to_none=True)
            if _REC is not None:
                _REC.complete(step)
            step += 1
            if prof is not None and step == 5:
                prof.__exit__(None, None, None)
                prof.export_chrome_trace(str(a.out / 'profile_trace.json'))
                (a.out / 'profile_top.txt').write_text(prof.key_averages().table(sort_by='cuda_time_total' if device.type == 'cuda' else 'cpu_time_total', row_limit=25))
                prof = None
            rec = {'step': step, 'epoch': epoch, 'lr': lr, 'train_ce': tot_nll / nlab, 'kd_ce': (kd_tot / nkd if nkd else None), 'kd_pos': nkd, 'gnorm': float(gn), 'sec': round(time.time() - t0, 2),
                   'tok_s': round(sum(w['tokens'] for w in batch) / max(time.time() - t0, 1e-9), 1)}
            log.write(json.dumps(rec) + '\n'); log.flush()
            if step % 5 == 0 or step == total:
                print(json.dumps(rec), flush=True)
            if step == total:
                break
        v = evaluate(model, fwd, val, left_len, device, bs=a.eval_batch) if val or not all(matched) else None
        print('epoch', epoch, 'val_ce', v, flush=True)
        log.write(json.dumps({'epoch': epoch, 'val_ce': v}) + '\n'); log.flush()
        if epoch < a.epochs and step < total:  # one rolling checkpoint: E: has little free space
            torch.save({'model_state_dict': model.state_dict(), 'step': step, 'epoch': epoch, 'sft_meta': meta,
                        'arch_config': ck.get('arch_config') if ck else None}, a.out / 'latest.pt')
        if step == total:
            break
    out = ck if ck is not None else {}
    out = {k: v for k, v in out.items() if k not in ('optimizer', 'model_state_dict')}
    out.update({'model_state_dict': model.state_dict(), 'sft_meta': meta, 'sft_parent_sha256': a.base_sha,
                'sft_steps': step, 'step': int(ck.get('step', 0) if ck else 0) + step,
                'qat_enabled': model.qat_enabled, 'qat_scale': 'q15'})
    if _REC is not None:
        out.update(_REC.binding())
    torch.save(out, a.out / 'final.pt')
    if _REC is not None:
        _REC.finish(total)
    print('done', round(time.time() - t_run, 1), 's')


def main():
    # Scope the recorder to this invocation, including direct Python callers.
    global _REC
    _REC = None
    try:
        _train()
    except BaseException as e:
        if _REC is not None:
            _REC.fail(e)
        raise
    finally:
        _REC = None


if __name__ == '__main__':
    main()
