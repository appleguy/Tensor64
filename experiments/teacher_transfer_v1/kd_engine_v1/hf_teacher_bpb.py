#!/usr/bin/env python3
"""t-train.5.6: exact bf16 HF scoring of one teacher (own tokenizer/template) on the held-out answer harness plus raw text, with a temperature grid.

Chat mode follows teacher_answer_bpb.py: answer tokens (not the stop token) under the model's chat template with the item's question and with
the mismatched item's question; reported as bits per answer byte. nats at temperature T use log_softmax(logits / T), so T* is the grid minimum.
Text mode: bits per byte of raw documents after a BOS token.
  hf_teacher_bpb.py --model DIR --items heldout200.jsonl --rows heldout_rows.jsonl --out DIR2 [--no-think] [--text dclm_dev200.jsonl] [--limit N]
"""
import argparse, json, math, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GRID = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0]


def nats_grid(logits, ids):
    """logits [n, V] float32 predicting ids [n]; returns summed nats per grid temperature."""
    out = []
    for t in GRID:
        lp = torch.log_softmax(logits / t, -1)
        out.append(float(-lp.gather(1, ids[:, None]).sum()))
    return out


def device():
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def forward(model, ids, dev):
    with torch.inference_mode():
        return model(torch.tensor([ids], device=dev)).logits[0].float().cpu()


def answer_span(tok, question, answer, think_kw):
    msgs = [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}]
    full = tok.apply_chat_template(msgs, tokenize=False, **think_kw)
    s = full.rfind(answer)
    if s < 0:
        raise ValueError('answer not in template')
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']
    idx = [i for i, (a, b) in enumerate(enc['offset_mapping']) if b > s and a < s + len(answer)]
    return ids, idx[0], idx[-1] + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--items', type=Path); ap.add_argument('--rows', type=Path); ap.add_argument('--text', type=Path)
    ap.add_argument('--no-think', action='store_true'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    dev = device()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
    kw = {'enable_thinking': False} if a.no_think else {}
    S = {'model': a.model, 'device': dev, 'grid': GRID, 'no_think': a.no_think}
    if a.items:
        items = {r['id']: r for r in map(json.loads, a.items.read_text().splitlines()) if r}
        rows = [json.loads(l) for l in a.rows.read_text().splitlines() if l.strip()]
        if a.limit:
            rows = rows[:a.limit]
        own = [0.0] * len(GRID); mis = [0.0] * len(GRID); nb = 0; nt = 0
        with (a.out / 'chat_items.jsonl').open('w') as f:
            for r in rows:
                it, mi = items[r['id']], items[r['mismatch_id']]
                res = []
                for q in (it['question'], mi['question']):
                    ids, a0, a1 = answer_span(tok, q, it['answer'], kw)
                    lg = forward(model, ids[:a1], dev)
                    res.append((nats_grid(lg[a0 - 1:a1 - 1], torch.tensor(ids[a0:a1])), a1 - a0))
                b = len(it['answer'].encode())
                f.write(json.dumps({'id': it['id'], 'bytes': b, 'n': res[0][1], 'own': res[0][0], 'mis': res[1][0]}) + '\n')
                nb += b; nt += res[0][1]
                own = [x + y for x, y in zip(own, res[0][0])]; mis = [x + y for x, y in zip(mis, res[1][0])]
        l2 = math.log(2)
        S['chat'] = {'items': len(rows), 'bytes': nb, 'tokens': nt, 'bpb_own': [x / nb / l2 for x in own], 'bpb_mis': [x / nb / l2 for x in mis],
                     'nats_tok_own': [x / nt for x in own]}
        i = min(range(len(GRID)), key=lambda k: S['chat']['bpb_own'][k])
        S['chat']['T_star'] = GRID[i]; S['chat']['bpb_own_at_T_star'] = S['chat']['bpb_own'][i]
        S['chat']['bpb_mis_at_T_star'] = S['chat']['bpb_mis'][i]; S['chat']['gap_T1'] = S['chat']['bpb_mis'][3] - S['chat']['bpb_own'][3]
    if a.text:
        docs = [json.loads(l)['text'] for l in a.text.read_text().splitlines() if l.strip()]
        if a.limit:
            docs = docs[:a.limit]
        bos = tok.bos_token_id
        tot = [0.0] * len(GRID); nb = 0; nt = 0
        for d in docs:
            ids = [bos] + tok(d, add_special_tokens=False)['input_ids']
            lg = forward(model, ids[:-1], dev)
            tot = [x + y for x, y in zip(tot, nats_grid(lg, torch.tensor(ids[1:])))]
            nb += len(d.encode()); nt += len(ids) - 1
        l2 = math.log(2)
        S['text'] = {'docs': len(docs), 'bytes': nb, 'tokens': nt, 'bpb': [x / nb / l2 for x in tot], 'nats_tok': [x / nt for x in tot]}
    (a.out / 'summary.json').write_text(json.dumps(S, indent=1)); print(json.dumps(S))


if __name__ == '__main__':
    sys.exit(main())
