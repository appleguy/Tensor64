#!/usr/bin/env python3
"""Mean per-token FP32 log-prob of each variant's own greedy continuation (b-5fbif.23 acceptance metric (a)).

For every held-out item, score the variant's generated tokens (and the FP32 reference continuation) under the FP32
FP16-KV model at ctx64 (left-truncated window recomputed per token, as falcon_n64.score_logits).
Usage: falcon_cont_lp.py --sets DIR --study DIR [--study DIR] --variant NAME [...] --out OUT.json [--device cuda]
Reports per variant: mean_lp (token-weighted), mean_item_lp, delta_vs_fp32 (variant minus FP32 continuation, same items).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import falcon_n64 as F  # noqa: E402
from falcon_divergence import gens, items_of  # noqa: E402
from tiny_published_score import prompt_ids  # noqa: E402


@torch.no_grad()
def cont_lp(model, p, gen, ctx, dev):
    ids = p + gen
    out = []
    for pos in range(len(p) - 1, len(ids) - 1):
        w = torch.tensor([ids[max(0, pos - (ctx - 2)):pos + 1]], device=dev)
        out.append(torch.log_softmax(model(w, use_cache=False).logits[0, -1].float(), -1)[ids[pos + 1]].item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--study', type=Path, action='append', required=True)
    ap.add_argument('--variant', action='append', required=True)
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--ctx', type=int, default=64)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(F.MODEL)
    F.KV['fmt'] = 'fp16'
    model = F.load_model().to(dev)
    items = items_of(a.sets, a.limit)
    ps = [prompt_ids(tok, it['question']) for it in items]
    ref = gens(a.study[0] / 'fp32.items.gens.jsonl')
    cache = {}

    def lp(i, g):
        k = (i, tuple(g))
        if k not in cache:
            cache[k] = cont_lp(model, ps[i], g, a.ctx, dev)
        return cache[k]

    rl = [lp(i, r['gen_ids']) for i, r in enumerate(ref)]
    res = {'fp32': {'mean_lp': sum(map(sum, rl)) / sum(map(len, rl)),
                    'mean_item_lp': sum(sum(x) / max(1, len(x)) for x in rl) / len(rl)}}
    print('fp32', res['fp32'], flush=True)
    for name in a.variant:
        path = next(d / f'{name}.items.gens.jsonl' for d in a.study if (d / f'{name}.items.gens.jsonl').exists())
        vl = [lp(i, g['gen_ids']) for i, g in enumerate(gens(path))]
        m = lambda L: sum(sum(x) / max(1, len(x)) for x in L) / len(L)
        res[name] = {'mean_lp': sum(map(sum, vl)) / sum(map(len, vl)), 'mean_item_lp': m(vl),
                     'delta_vs_fp32': m(vl) - m(rl), 'exact': sum(g['gen_ids'] == r['gen_ids'] for g, r in zip(gens(path), ref))}
        print(name, res[name], flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
