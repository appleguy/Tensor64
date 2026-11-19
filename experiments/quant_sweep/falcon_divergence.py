#!/usr/bin/env python3
"""Where do quantized Falcon greedy generations leave the FP32 reference?

MEASURED-PC. For every held-out item whose variant generation differs from the
FP32 (FP16-KV) reference, find the first differing token, rerun the reference
on prompt + common prefix, and report the reference's top-1/top-2 log-prob gap
and the reference rank/log-prob of the token the variant chose. Small gaps mean
greedy near-ties (any arithmetic change flips them); large gaps mean real damage.

Usage: falcon_divergence.py --sets DIR --study DIR --variant NAME [--variant ...] --out OUT.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import falcon_n64 as F  # noqa: E402
from tiny_published_score import load, prompt_ids  # noqa: E402


def items_of(sets: Path, limit: int):
    fixed = load(sets / 'fixed95.jsonl')
    panel = {r['id']: r for r in load(sets / 'panel391_ids.jsonl')}
    held = [r['id'] for r in load(sets / 'heldout200_ids.jsonl')]
    fx = {r['id']: r for r in fixed}
    items = [fx[i] if i in fx else {**panel[i], 'src': 'panel391'} for i in held]
    f95 = [x for x in items if x['src'] == 'fixed95']
    pnl = [x for x in items if x['src'] != 'fixed95']
    return [x for pair in zip(f95, pnl) for x in pair][:limit]


def gens(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--study', type=Path, action='append', required=True,
                    help='dirs holding fp32.items.gens.jsonl and <variant>.items.gens.jsonl')
    ap.add_argument('--variant', action='append', required=True)
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--ctx', type=int, default=64)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(F.MODEL)
    F.KV['fmt'] = 'fp16'
    model = F.load_model()
    items = items_of(a.sets, a.limit)
    ref = gens(a.study[0] / 'fp32.items.gens.jsonl')
    assert [r['id'] for r in ref] == [it['id'] for it in items], 'item order mismatch'
    margin_cache = {}
    report = {}
    for name in a.variant:
        path = next(d / f'{name}.items.gens.jsonl' for d in a.study if (d / f'{name}.items.gens.jsonl').exists())
        var = gens(path)
        rows = []
        for it, r, v in zip(items, ref, var):
            ro, vo = r['gen_ids'], v['gen_ids']
            if ro == vo:
                continue
            k = next((j for j in range(min(len(ro), len(vo))) if ro[j] != vo[j]), min(len(ro), len(vo)))
            key = (it['id'], k)
            if key not in margin_cache:
                p = prompt_ids(tok, it['question'])
                ids = (p + ro[:k])[-(a.ctx - 1):]
                lp = torch.log_softmax(model(torch.tensor([ids]), use_cache=False).logits[0, -1].float(), -1)
                top = lp.topk(5)
                margin_cache[key] = (lp, top)
            lp, top = margin_cache[key]
            vt = vo[k] if k < len(vo) else None
            rows.append({
                'id': it['id'], 'first_diff': k, 'ref_len': len(ro), 'var_len': len(vo),
                'gap_top1_top2': round((top.values[0] - top.values[1]).item(), 4),
                'ref_p_top1': round(top.values[0].exp().item(), 4),
                'var_token_ref_rank': None if vt is None else int((lp > lp[vt]).sum().item()),
                'var_token_ref_p': None if vt is None else round(lp[vt].exp().item(), 4),
                'question': it['question'][:160],
                'common': tok.decode(ro[:k]),
                'ref_rest': tok.decode(ro[k:]),
                'var_rest': tok.decode(vo[k:]),
            })
        gaps = sorted(x['gap_top1_top2'] for x in rows)
        report[name] = {
            'diverged': len(rows), 'items': len(items),
            'gap_lt_0.1': sum(g < 0.1 for g in gaps), 'gap_lt_0.5': sum(g < 0.5 for g in gaps),
            'gap_ge_1.0': sum(g >= 1.0 for g in gaps),
            'var_token_is_ref_top2': sum(x['var_token_ref_rank'] == 1 for x in rows),
            'median_first_diff': (sorted(x['first_diff'] for x in rows)[len(rows) // 2] if rows else None),
            'rows': rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != 'rows'}, flush=True)
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
