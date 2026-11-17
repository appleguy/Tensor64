#!/usr/bin/env python3
"""t-train.37: score published tiny HF models on the D640 review sets (bits/UTF-8 byte of the reference answer
given the question; fixed95 greedy stopped count), bf16 and INT4 G64 fake-quant of every nn.Linear weight
(symmetric, scale=absmax/7, codes -8..7; embeddings/lm_head left bf16).
  tiny_published_score.py --sets DIR --model NAME=PATH_OR_REPO --out DIR [--cap 64] [--limit N]
sets DIR = review-d640-5B/sets (fixed95.jsonl, panel391_ids.jsonl, heldout200_ids.jsonl)."""
import argparse, json, math, time
from pathlib import Path
import torch

def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf8').splitlines() if l.strip()]

def fake_quant_int4_g64(model):
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.in_features % 64 == 0:
            w = m.weight.data.float()
            g = w.reshape(w.shape[0], -1, 64)
            s = (g.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-12)
            m.weight.data = (torch.round(g / s).clamp(-8, 7) * s).reshape(w.shape).to(m.weight.dtype)
            n += 1
    return n

def prompt_ids(tok, q):
    if getattr(tok, 'chat_template', None):
        return tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, tokenize=True, return_dict=True)['input_ids']
    return tok(f'Question: {q}\nAnswer:', add_special_tokens=True)['input_ids']

@torch.no_grad()
def score(model, tok, items, cap, stops, gen_limit=0):
    rows = []; ng = 0
    for it in items:
        p = prompt_ids(tok, it['question'])
        a = tok(' ' + it['answer'] if not getattr(tok, 'chat_template', None) else it['answer'], add_special_tokens=False)['input_ids']
        ids = torch.tensor([p + a])
        lp = torch.log_softmax(model(ids).logits[0].float(), -1)
        nats = -sum(lp[len(p) - 1 + i, t].item() for i, t in enumerate(a))
        r = {'id': it['id'], 'src': it['src'], 'n': len(a), 'nats': nats, 'bpb': nats / math.log(2) / len(it['answer'].encode('utf8'))}
        if it['src'] == 'fixed95' and (not gen_limit or ng < gen_limit):
            ng += 1
            out = model.generate(torch.tensor([p]), max_new_tokens=cap, do_sample=False, eos_token_id=sorted(stops),
                                 pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else sorted(stops)[0])[0, len(p):].tolist()
            r['stopped'] = bool(out) and out[-1] in stops
            r['gen'] = tok.decode(out, skip_special_tokens=True)
        rows.append(r)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', action='append', required=True); ap.add_argument('--cap', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--gen-limit', type=int, default=0); ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    fixed = load(a.sets / 'fixed95.jsonl'); panel = {r['id']: r for r in load(a.sets / 'panel391_ids.jsonl')}
    held = [r['id'] for r in load(a.sets / 'heldout200_ids.jsonl')]
    fx = {r['id']: r for r in fixed}
    items = [fx[i] if i in fx else {**panel[i], 'src': 'panel391'} for i in held]
    assert len(items) == 200 and sum(r['src'] == 'fixed95' for r in items) == 95, len(items)
    if a.limit: items = items[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True); summ = {}
    for spec in a.model:
        name, path = spec.split('=', 1)
        tok = AutoTokenizer.from_pretrained(path)
        stops = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')) if isinstance(t, int) and t >= 0 and t != tok.unk_token_id}
        for prec in ('bf16', 'int4g64'):
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
            nq = fake_quant_int4_g64(model) if prec == 'int4g64' else 0
            t0 = time.time(); rows = score(model, tok, items, a.cap, stops, a.gen_limit)
            (a.out / f'{name}.{prec}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            mean = lambda xs: sum(xs) / len(xs)
            s = {'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 1), 'quant_linears': nq, 'stops': sorted(stops),
                 'heldout200_bpb': mean([r['bpb'] for r in rows]),
                 'fixed95_bpb': mean([r['bpb'] for r in rows if r['src'] == 'fixed95']),
                 'panel391_bpb': mean([r['bpb'] for r in rows if r['src'] == 'panel391']) if any(r['src'] == 'panel391' for r in rows) else None,
                 'stopped': sum(r.get('stopped', False) for r in rows), 'fixed95_n': sum(r['src'] == 'fixed95' for r in rows), 'gen_n': sum('stopped' in r for r in rows), 'cap': a.cap,
                 'seconds': round(time.time() - t0)}
            summ[f'{name}.{prec}'] = s; print(name, prec, s, flush=True)
            (a.out / 'summary.json').write_text(json.dumps(summ, indent=1))
            del model

if __name__ == '__main__':
    main()
