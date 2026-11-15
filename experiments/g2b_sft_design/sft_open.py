#!/usr/bin/env python3
"""Open (owner-waived) chat SFT from the G2-B seed-1996 base for b-vi34.

Why not the production --g2b-sft-from path: it is bundle-pinned (512 windows/update, 4-epoch cap, min-16-update
schedule), which turns 1,676 records into 13 updates. This script is the owner-waived branch: smaller batches, N epochs.

Reuses the production model, q15 INT4 QAT (on from step 0, as in production SFT), AdamW groups and bf16 autocast.
Targets come from templates.chat(): assistant text and the final assistant EOS are supervised; user/system/markers masked.
Pair-aware (pair_id) hold-out reports validation CE per epoch. Each record is one complete window padded to 256
(x pad id = PAD, y = -100, left context = [PAD]*left_len), never truncated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast
from experiments.g2b_sft_design.templates import PAD, IGNORE, chat, load_tokenizer
from experiments.g2b_sft_design import sft_exec_record

SEQ = 256
_REC = None  # sft_exec_record.Recorder when --execution-record is set


def sha16(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def load_windows(path, tok, seq=SEQ):
    rows = [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]
    out = []
    for r in rows:
        if r.get('accepted_for_training') is False:
            continue
        x, y = chat(tok, [(role, text) for role, text in r['turns']], max_tokens=seq)
        n = len(x)
        out.append({'id': r['record_id'], 'group': r.get('pair_id') or r['record_id'], 'x': x + [PAD] * (seq - n),
                    'y': y + [IGNORE] * (seq - n), 'labels': sum(1 for t in y if t != IGNORE), 'tokens': n})
    return out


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
    left = torch.full((len(batch), left_len), PAD, dtype=torch.long, device=device)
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
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--extra-records', type=Path, default=None, help='extra records, always train (val stays that of --records)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch', type=int, default=32, help='windows per update (micro-batch x accum)')
    ap.add_argument('--micro', type=int, default=16)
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
    ap.add_argument('--kd-cache', type=Path, default=None, help='Qwen->P16 first-token KD cache (kd_cache_qwen.py)')
    ap.add_argument('--kd-weight', type=float, default=0.5, help='loss = (1-w)*CE + w*KD on aligned positions')
    ap.add_argument('--smoke', action='store_true', help='tiny random model on CPU; no base checkpoint')
    ap.add_argument('--execution-record', action='store_true', help='opt-in: write execution_start.json/execution_batches.jsonl/execution_record.json '
                    'into --out (fresh dir only; see sft_exec_record.py). Future runs only; no historical authentication.')
    ap.add_argument('--run-id', default=None, help='execution-record run id (default random)')
    a = ap.parse_args()
    global _REC
    if a.execution_record:
        sft_exec_record.check_fresh(a.out)
        _REC = sft_exec_record.Recorder(a.out, a.run_id)
    device = torch.device(a.device)
    random.seed(a.seed); torch.manual_seed(a.seed)
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, bf16_autocast
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.train_t64cs import param_groups
    input_paths = {'tokenizer': a.tokenizer, 'records': a.records, 'extra_records': a.extra_records, 'kd_cache': a.kd_cache}
    if not a.smoke:
        input_paths['base'] = a.base
    input_ids = {k: sft_exec_record.input_identity(p) for k, p in input_paths.items()} if _REC is not None else {}
    tok = load_tokenizer(a.tokenizer)
    kd = load_kd(a.kd_cache) if a.kd_cache else None
    windows = load_windows(a.records, tok)
    train, val = split(windows, a.holdout_frac)
    n_main = len(train)
    if a.extra_records:
        train += load_windows(a.extra_records, tok)
    extra_ids = {id(w) for w in train[n_main:]}
    if a.smoke:
        cfg = T64CSConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=SEQ,
                          n_physical_layers=1, loops=1, shared_ffn_hidden=64, num_experts=2, expert_ffn_hidden=64, top_k=1,
                          use_engram=False, core_resident=False, n_groups=1)
        ck = None
        base_digest = None
    else:
        base_digest = input_ids['base']['sha256'] if _REC is not None else sft_exec_record.file_sha(a.base)
        if base_digest != a.base_sha:
            raise ValueError('base checkpoint SHA mismatch')
        ck = torch.load(a.base, map_location='cpu', weights_only=False)
        cfg = T64CSConfig(**ck['arch_config'])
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
    model.train()
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
    fwd = torch.compile(model) if a.compile else model
    opt = torch.optim.AdamW(param_groups(model, a.weight_decay, a.engram_lr_mult), lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=device.type == 'cuda')
    for g in opt.param_groups:
        g['_mult'] = g['lr_mult']
    accum = max(1, a.batch // a.micro)
    per_epoch = len(train) // a.batch
    total = per_epoch * a.epochs
    a.out.mkdir(parents=True, exist_ok=True)
    if _REC is not None:
        for k, p in input_paths.items():
            sft_exec_record.verify_input(p, input_ids[k])
        inputs = dict(input_ids)
        inputs['base'] = dict(input_ids.get('base') or {}, sha256_verified=base_digest, claimed=a.base_sha, smoke=bool(a.smoke))
        inputs.update(windows=len(windows), train=len(train), val=len(val))
        cfg_rec = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
        _REC.start(sys.argv[:], cfg_rec, inputs, sft_exec_record.source_identities(Path(__file__).resolve().parents[2]),
                   sft_exec_record.runtime_identity(device), train, extra_ids)
    log = open(a.out / 'sft_log.jsonl', 'a', encoding='utf8')
    meta = {'records': len(windows), 'train': len(train), 'val': len(val), 'epochs': a.epochs, 'updates': total,
            'batch': a.batch, 'labels_train': sum(w['labels'] for w in train), 'lr': a.lr, 'base_sha': a.base_sha}
    print(json.dumps(meta), flush=True)
    log.write(json.dumps({'meta': meta}) + '\n')
    rng = random.Random(a.seed)
    val0 = evaluate(model, fwd, val, left_len, device)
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
        v = evaluate(model, fwd, val, left_len, device)
        print('epoch', epoch, 'val_ce', v, flush=True)
        log.write(json.dumps({'epoch': epoch, 'val_ce': v}) + '\n'); log.flush()
        if epoch < a.epochs:  # one rolling checkpoint: E: has little free space
            torch.save({'model_state_dict': model.state_dict(), 'step': step, 'epoch': epoch, 'sft_meta': meta,
                        'arch_config': ck.get('arch_config') if ck else None}, a.out / 'latest.pt')
    out = ck if ck is not None else {}
    out = {k: v for k, v in out.items() if k not in ('optimizer', 'model_state_dict')}
    out.update({'model_state_dict': model.state_dict(), 'sft_meta': meta, 'sft_parent_sha256': a.base_sha, 'step': step})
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
