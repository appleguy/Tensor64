#!/usr/bin/env python3
"""Teacher-forced CE and bits/byte of a b-vi34 SFT checkpoint on the fixed-95 reference answers (t-tok-sonnet, b-tox).

Same exported-G3 integer path as sft_panel.py. Per reference variant (neutral, ultra): mean answer nats/token, bits/byte over
the UTF-8 answer text (EOS reported separately, not in bits/byte), per-row nats for paired bootstrap across arms.
Run on WRX80 per arm/seed: fixed95_ce.py --ckpt out-X/final.pt --export exp-X --tokenizer TOK --references references.jsonl --out DIR
References are model-written (not independent human gold): this is a likelihood diagnostic, not a quality verdict."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.g2b_sft_design.sft_open import SEQ
from experiments.g2b_sft_design.templates import EOS, PAD, load_tokenizer, text_ids

VARIANTS = ('neutral_reference', 'ultra_reference')


def build_ids(prompt, answer):
    """prompt ids (ending in ASSISTANT marker) + answer ids + EOS; returns ids, index of first answer token, answer len."""
    if len(prompt) + len(answer) + 1 > SEQ:
        answer = answer[:SEQ - len(prompt) - 1]
    return prompt + answer + [EOS], len(prompt), len(answer)


@torch.no_grad()
def row_nll(logits_fn, ids, first, n_ans):
    """Sum of nats over the answer tokens and over EOS. logits_fn(padded_ids) -> [SEQ, V]."""
    logits = logits_fn(ids + [PAD] * (SEQ - len(ids))).float()
    lp = F.log_softmax(logits[first - 1:len(ids) - 1], dim=-1)
    tgt = torch.tensor(ids[first:], device=lp.device)
    nll = -lp.gather(1, tgt[:, None])[:, 0]
    return float(nll[:n_ans].sum()), float(nll[n_ans:].sum())


def score(logits_fn, tok, rows, prompt_ids):
    out = []
    for r in rows:
        rec = {'id': r['id']}
        prompt = prompt_ids(tok, [('user', r['question'])])
        for v in VARIANTS:
            ids, first, n = build_ids(prompt, text_ids(tok, r[v]))
            a, e = row_nll(logits_fn, ids, first, n)
            rec[v] = {'answer_nats': a, 'eos_nats': e, 'tokens': n, 'bytes': len(r[v].encode('utf8'))}
        out.append(rec)
    return out


def summarize(rows):
    s = {}
    for v in VARIANTS:
        nats = sum(r[v]['answer_nats'] for r in rows); tok = sum(r[v]['tokens'] for r in rows); by = sum(r[v]['bytes'] for r in rows)
        s[v] = {'nats_per_token': nats / tok, 'bits_per_byte': nats / math.log(2) / by,
                'eos_nats_mean': sum(r[v]['eos_nats'] for r in rows) / len(rows), 'rows': len(rows)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True); ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True); ap.add_argument('--references', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    from codesign.numerics_v1.g3_cuda_qat import g3_cuda_qat
    from experiments.g2b_sft_design.sft_panel import prompt_ids
    from experiments.t64_quality.t64cs_hybrid import build_model
    tok = load_tokenizer(a.tokenizer)
    rows = [json.loads(l) for l in a.references.read_text(encoding='utf8').splitlines() if l.strip()]
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = build_model(ck['arch_config']).to(a.device)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval(); model.enable_qat(True); model.set_qat_scale('q15'); model.moe_dispatch = 'static'
    for blk in model.blocks:
        if blk.experts is not None:
            blk.experts.dispatch_mode = 'static'
    cfg = model.cfg
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2

    def logits_fn(ids):
        x = torch.tensor([ids], device=a.device); left = torch.full((1, left_len), PAD, device=a.device)
        return model(x, left_ctx=left)[0][0]
    with g3_cuda_qat(model, a.export):
        res = score(logits_fn, tok, rows, prompt_ids)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'rows.jsonl').write_text('\n'.join(json.dumps(r) for r in res) + '\n')
    (a.out / 'summary.json').write_text(json.dumps(summarize(res), indent=1))
    print(json.dumps(summarize(res), indent=1))


if __name__ == '__main__':
    main()
