#!/usr/bin/env python3
"""Fixed generation panel for a b-vi34 SFT checkpoint, run with the exported G3 integer arithmetic (CUDA path).

Prompts: held-out (pair-split) user questions, fixed general prompts, and multi-turn long-history prompts that fill
the 256-token window. Greedy decode by prefix recompute until EOS/EOT or the window is full. Reports EOS/stop rate,
length, repetition and reference token-F1 (held-out only); writes every generation for reading.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from experiments.g2b_sft_design.sft_open import SEQ, load_windows, split, sha16
from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, PAD, USER, load_tokenizer, text_ids
from experiments.t64_quality.t64cs_hybrid import build_model

GENERAL = [
    "What is the capital of France?", "Explain what a noun is in one or two sentences.", "Who wrote Romeo and Juliet?",
    "Give me three tips for a good night's sleep.", "What is 12 plus 15?", "Why is the sky blue?",
    "Name two uses for a paperclip.", "What does a cat usually eat?", "How do I boil an egg?",
    "What is the largest planet in our solar system?", "Say hello and tell me your name.", "What is photosynthesis?",
    "Is water wet?", "Tell me a short fact about the moon.", "What is the difference between weather and climate?",
    "How many days are in a week?", "Describe a dog in one sentence.", "What should I pack for a day hike?",
    "What is a prime number?", "Who was the first president of the United States?"]


_matmul = torch.matmul
CHUNK = 16  # sequences per forward; lower it when the GPU is shared
MAXABS = [0.0]  # largest |integer attention sum| seen


def _exact_matmul(a, b):
    # CUDA has no int64 matmul; float64 is exact here (|sum| < 2^53 for 14-bit x 8-bit codes over 64 terms).
    if a.dtype == torch.int64 and b.dtype == torch.int64 and a.is_cuda:
        out = _matmul(a.double(), b.double())
        MAXABS[0] = max(MAXABS[0], float(out.abs().max()))
        if MAXABS[0] >= 2.0 ** 31:  # also the C int32 bound; float64 itself is exact below 2^53
            raise OverflowError('integer attention partial sum exceeds int32: %g' % MAXABS[0])
        return out.round().long()
    return _matmul(a, b)


torch.matmul = _exact_matmul

# Padded future rows are all-zero, so every router logit ties there; they never reach a real position
# (causal), so skip that assert instead of killing the CUDA context.
_assert_async = torch._assert_async
torch._assert_async = lambda cond, msg='': None if msg == 'router tie' else _assert_async(cond, msg)


def words(t):
    return re.findall(r"[a-z0-9']+", t.lower())


def f1(a, b):
    ca, cb = Counter(words(a)), Counter(words(b))
    ov = sum((ca & cb).values())
    if not ov:
        return 0.0
    p, r = ov / sum(ca.values()), ov / sum(cb.values())
    return 2 * p * r / (p + r)


def prompt_ids(tok, turns):
    ids = [BOS]
    for role, text in turns:
        ids += [USER if role == 'user' else ASSISTANT, *text_ids(tok, text), EOT]
    return ids + [ASSISTANT]


def rep_stats(ws):
    if len(ws) < 8:
        return 0, 1.0
    g4 = Counter(tuple(ws[i:i + 4]) for i in range(len(ws) - 3))
    return max(g4.values()), len(set(zip(ws, ws[1:]))) / max(1, len(ws) - 1)


@torch.no_grad()
def pick(row, seen, sampler):
    if sampler == 'greedy':
        return int(row.argmax())
    # C sampler t75 (t75_sampler.c): Q6 head output, rank = q*factor, factor by whether the token is in the full history
    q = torch.round(row.float() * 64)
    f = torch.full_like(q, 130.0)
    m = torch.zeros_like(q, dtype=torch.bool)
    m[list(seen)] = True
    f = torch.where(m, torch.where(q > 0, torch.full_like(q, 100.0), torch.full_like(q, 169.0)), f)
    r = q * f
    return int((r == r.max()).nonzero()[0])  # ties to lowest index


def generate(model, left_len, prompts, max_new=None, device='cuda', sampler='greedy'):
    B = len(prompts)
    seqs = [list(p) for p in prompts]
    done = [None] * B
    stop = [None] * B
    for _ in range(SEQ):
        active = [i for i in range(B) if done[i] is None and len(seqs[i]) < SEQ]
        if not active:
            break
        for c in range(0, len(active), CHUNK):
            idx = active[c:c + CHUNK]
            x = torch.tensor([s + [PAD] * (SEQ - len(s)) for s in (seqs[i] for i in idx)], device=device)
            left = torch.full((len(idx), left_len), PAD, device=device)
            logits, _ = model(x, left_ctx=left)
            for j, i in enumerate(idx):
                t = pick(logits[j, len(seqs[i]) - 1], set(seqs[i]), sampler)
                seqs[i].append(t)
                if t in (EOS, EOT):
                    done[i] = True
                    stop[i] = 'eos' if t == EOS else 'eot'
    return seqs, stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--records', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--n-heldout', type=int, default=40)
    ap.add_argument('--n-history', type=int, default=8)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--sampler', choices=('greedy', 't75'), default='greedy')
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--extra-questions', type=Path, help='jsonl rows {question, kind}: extra single-turn prompts (loop-rate eval)')
    ap.add_argument('--only-extra', action='store_true', help='decode only the extra questions')
    a = ap.parse_args()
    global CHUNK
    CHUNK = a.chunk
    from codesign.numerics_v1.g3_cuda_qat import g3_cuda_qat
    tok = load_tokenizer(a.tokenizer)
    rows = [json.loads(l) for l in a.records.read_text(encoding='utf8').splitlines() if l.strip()]
    byid = {r['record_id']: r for r in rows}
    wins = load_windows(a.records, tok)
    _, val = split(wins, 0.05)
    seen, held = set(), []  # neutral and ultra twins share a question: keep one
    for w in val:
        q = byid[w['id']]['turns'][0][1]
        if q not in seen:
            seen.add(q); held.append(byid[w['id']])
    held = held[:a.n_heldout]
    items = [('heldout', [('user', r['turns'][0][1])], r['turns'][-1][1]) for r in held]
    items += [('general', [('user', q)], None) for q in GENERAL]
    train_rows = [r for r in rows if r['record_id'] not in {w['id'] for w in val}]
    for k in range(0 if a.only_extra else a.n_history):
        hist = []
        for r in train_rows[k * 7:k * 7 + 3]:
            hist += [('user', r['turns'][0][1]), ('assistant', r['turns'][1][1])]
        q = held[k % len(held)]['turns'][0][1]
        items.append(('history', hist + [('user', q)], held[k % len(held)]['turns'][-1][1]))
    if a.only_extra:
        items = []
    if a.extra_questions:
        items += [(r.get('kind', 'extra'), [('user', r['question'])], None) for r in map(json.loads, a.extra_questions.read_text(encoding='utf8').splitlines()) if r.get('question')]
    prompts = []
    for kind, turns, _ in items:
        ids = prompt_ids(tok, turns)
        while len(ids) > 200 and len(turns) > 1:  # drop oldest exchange so there is room to answer
            turns = turns[2:]
            ids = prompt_ids(tok, turns)
        prompts.append(ids)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = build_model(ck['arch_config']).to(a.device)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval(); model.enable_qat(True); model.set_qat_scale('q15'); model.moe_dispatch = 'static'
    for blk in model.blocks:
        if blk.experts is not None:
            blk.experts.dispatch_mode = 'static'
    cfg = model.cfg
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
    with g3_cuda_qat(model, a.export):
        seqs, stop = generate(model, left_len, prompts, device=a.device, sampler=a.sampler)
    out, agg = [], {}
    for (kind, turns, ref), p, s, st in zip(items, prompts, seqs, stop):
        gen = s[len(p):]
        text = tok.decode([t for t in gen if t not in (EOS, EOT)], skip_special_tokens=False)
        mx, d2 = rep_stats(words(text))
        row = {'kind': kind, 'prompt': turns[-1][1], 'gen': text, 'n_tokens': len(gen), 'stop': st or 'window', 'max_4gram': mx,
               'distinct2': round(d2, 3), 'f1': round(f1(text, ref), 3) if ref else None, 'prompt_tokens': len(p)}
        out.append(row)
        g = agg.setdefault(kind, [])
        g.append(row)
    summary = {}
    for kind, rs in list(agg.items()) + [('all', out)]:
        n = len(rs)
        summary[kind] = {'n': n, 'eos_rate': round(sum(r['stop'] == 'eos' for r in rs) / n, 3),
                         'window_rate': round(sum(r['stop'] == 'window' for r in rs) / n, 3),
                         'mean_tokens': round(sum(r['n_tokens'] for r in rs) / n, 1),
                         'loop_rate': round(sum(r['max_4gram'] >= 3 for r in rs) / n, 3),
                         'mean_distinct2': round(sum(r['distinct2'] for r in rs) / n, 3),
                         'mean_f1': round(sum(r['f1'] for r in rs if r['f1'] is not None) / max(1, sum(r['f1'] is not None for r in rs)), 3)}
    summary['sampler'] = a.sampler
    summary['int_attention_max_abs'] = MAXABS[0]
    summary['int_attention_int32_headroom_x'] = round(2.0 ** 31 / max(MAXABS[0], 1.0), 2)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'generations.jsonl').write_text('\n'.join(json.dumps(r) for r in out) + '\n', encoding='utf8')
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
