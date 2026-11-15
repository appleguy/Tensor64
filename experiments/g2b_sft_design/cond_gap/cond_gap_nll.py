#!/usr/bin/env python3
"""Prompt-conditioning gap (b-913l.3, t64-cond-gap): teacher-forced NLL of reference answers under own / mismatched / empty question.

gap = NLL(mismatched) - NLL(own) in nats/token; bootstrap 95% CI over items. Same exported-G3 integer path, loader, tokenizer and
prompt template as fixed95_ce.py / sft_panel.py (answer + EOS scored; EOS reported separately). Runs on CPU (--device cpu).
usage: cond_gap_nll.py --ckpt F --export DIR --tokenizer F --heldout JSONL[id,question,answer] --train JSONL --out DIR"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.g2b_sft_design.sft_open import SEQ
from experiments.g2b_sft_design.templates import EOS, PAD, load_tokenizer, text_ids


def derangement(n, seed=0):
    rng = random.Random(seed)
    while True:
        p = list(range(n)); rng.shuffle(p)
        if all(i != j for i, j in enumerate(p)):
            return p


def build_ids(prompt, answer):
    if len(prompt) + len(answer) + 1 > SEQ:
        answer = answer[:SEQ - len(prompt) - 1]
    return prompt + answer + [EOS], len(prompt), len(answer)


@torch.no_grad()
def nll_batch(logits_fn, jobs):
    """jobs: [(ids, first, n_ans)]; one forward padded to the batch's longest row, not SEQ.
    Causal model: right padding leaves real positions unchanged."""
    T = max(len(ids) for ids, _, _ in jobs)
    logits = logits_fn([ids + [PAD] * (T - len(ids)) for ids, _, _ in jobs]).float()
    out = []
    for b, (ids, first, n_ans) in enumerate(jobs):
        lp = F.log_softmax(logits[b, first - 1:len(ids) - 1], dim=-1)
        x = -lp.gather(1, torch.tensor(ids[first:])[:, None])[:, 0]
        out.append((float(x[:n_ans].sum()), float(x[n_ans:].sum()), n_ans))
    return out


def score_set(logits_fn, tok, items, prompt_ids, log, batch=24):
    perm = derangement(len(items), 0)
    jobs, keys, out = [], [], []
    for i, it in enumerate(items):
        ans = text_ids(tok, it['answer'])
        out.append({'id': it['id'], 'mismatch_id': items[perm[i]]['id']})
        for name, q in (('own', it['question']), ('mis', items[perm[i]]['question']), ('empty', '')):
            jobs.append(build_ids(prompt_ids(tok, [('user', q)]), ans)); keys.append((i, name))
    order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][0]))  # similar lengths share a batch
    for s in range(0, len(order), batch):
        sel = order[s:s + batch]
        for j, (a, e, n) in zip(sel, nll_batch(logits_fn, [jobs[j] for j in sel])):
            i, name = keys[j]
            out[i][name] = {'ans_nats': a, 'eos_nats': e, 'n': n}
        log(f'{min(s + batch, len(jobs))}/{len(jobs)} sequences')
    return out


def boot(xs, w=None, reps=2000, seed=0):
    rng = random.Random(seed); n = len(xs)
    def stat(idx):
        if w is None:
            return sum(xs[i] for i in idx) / len(idx)
        return sum(xs[i] * w[i] for i in idx) / sum(w[i] for i in idx)
    full = stat(range(n))
    bs = sorted(stat([rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return {'mean': full, 'lo': bs[int(.025 * reps)], 'hi': bs[int(.975 * reps) - 1]}


def summarize(rows):
    own = [r['own']['ans_nats'] / r['own']['n'] for r in rows]
    s = {'items': len(rows)}
    for k in ('own', 'mis', 'empty'):
        s[f'nll_{k}'] = boot([r[k]['ans_nats'] / r[k]['n'] for r in rows])
        s[f'eos_{k}'] = sum(r[k]['eos_nats'] for r in rows) / len(rows)
    for k in ('mis', 'empty'):
        d = [r[k]['ans_nats'] / r[k]['n'] - o for r, o in zip(rows, own)]
        s[f'gap_{k}'] = boot(d)  # per-item mean of per-token gap
        s[f'gap_{k}_frac_items_positive'] = sum(x > 0 for x in d) / len(d)
        s[f'gap_{k}_token_weighted'] = boot(d, w=[r['own']['n'] for r in rows])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True); ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True); ap.add_argument('--heldout', type=Path, required=True)
    ap.add_argument('--train', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=16); ap.add_argument('--batch', type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
    from codesign.numerics_v1.g3_rope import exported_rope_context
    from codesign.numerics_v1.shared_qat_integration import shared_c_qat
    from experiments.g2b_sft_design.sft_panel import prompt_ids
    from experiments.t64_quality.t64cs_hybrid import build_model
    tok = load_tokenizer(a.tokenizer)
    load = lambda p: [json.loads(l) for l in p.read_text(encoding='utf8').splitlines() if l.strip()]
    sets = {'heldout': load(a.heldout), 'train': load(a.train)}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = build_model(ck['arch_config']).to(a.device)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval(); model.enable_qat(True); model.set_qat_scale('q15'); model.moe_dispatch = 'static'
    for blk in model.blocks:
        if blk.experts is not None:
            blk.experts.dispatch_mode = 'static'
    cfg = model.cfg
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2

    def logits_fn(batch_ids):
        x = torch.tensor(batch_ids, device=a.device); left = torch.full((len(batch_ids), left_len), PAD, device=a.device)
        return model(x, left_ctx=left)[0].cpu()
    log = lambda m: print(m, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {'ckpt': str(a.ckpt)}
    with exported_rope_context(model, a.export), shared_c_qat(
            model, g3_attention=True, g3_ops=True, g3_head=True, g3_engram_epilogue=model.engram is not None, g3_router=True,
            _linear=linear_batched_fp64_ste, _device=a.device.split(':')[0]):
        for name, items in sets.items():
            log(name)
            rows = score_set(logits_fn, tok, items, prompt_ids, log, a.batch)
            (a.out / f'{name}_rows.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
            summary[name] = summarize(rows)
            (a.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
