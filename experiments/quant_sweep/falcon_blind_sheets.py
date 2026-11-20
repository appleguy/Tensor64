#!/usr/bin/env python3
"""Blind A/B sheets for Falcon quant-recipe continuations (no arm names in sheets; key kept in a separate dir).

  falcon_blind_sheets.py --gens mix.main.json --pairs cand:w8 cand2:w8 cand:fp32 --sheets DIR --keys DIR --seed 64021

For each pair X:Y writes SHEETS/<X>_vs_<Y>_order1.md and _order2.md (identical items and shuffle; order2 re-renders
every item with A/B swapped), plus KEYS/<X>_vs_<Y>.key.json. Same 100 held-out prompts, one 64-token greedy continuation
per arm (ctx64 sliding window), full text, stop reason, token count. Rubric: plausible, clear, on-topic, coherent;
not exactness, not length.
"""
import argparse
import json
import random
from pathlib import Path

HEAD = ("# Blind pair sheet\n\nFor each item answer exactly one of A, B or = to: "
        "**Which one is plausible, clear text that stays on topic?** (plausible, clear, on-topic, coherent; "
        "do not reward length, exactness, or an early end-of-text by itself; a cap-truncated last sentence is not "
        "a failure.) Reply with one line per item: `<id> A|B|=`.\n")


def render(items, order, texts, meta, swap):
    out = [HEAD]
    for iid in order:
        a, b = (1, 0) if swap[iid] else (0, 1)
        out.append(f"## {iid}\n\n**Prompt:** {items[iid]}\n\n**A ({meta[iid][a]}):** {texts[iid][a]}\n\n"
                   f"**B ({meta[iid][b]}):** {texts[iid][b]}\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gens')
    ap.add_argument('--pairs', nargs='+', required=True)
    ap.add_argument('--sheets', required=True)
    ap.add_argument('--keys', required=True)
    ap.add_argument('--seed', type=int, default=64021)
    ap.add_argument('--texts', required=True, help='JSON {arm: [text...]}, {"prompts": [...], "meta": {arm: [..]}}')
    a = ap.parse_args()
    d = json.loads(Path(a.texts).read_text())
    sheets, keys = Path(a.sheets), Path(a.keys)
    sheets.mkdir(parents=True, exist_ok=True)
    keys.mkdir(parents=True, exist_ok=True)
    n = len(d['prompts'])
    for pi, pair in enumerate(a.pairs):
        x, y = pair.split(':')
        rng = random.Random(a.seed * 1000 + pi)
        ids = [f'{i + 1:03d}' for i in range(n)]
        order = ids[:]
        rng.shuffle(order)
        side = {iid: rng.random() < 0.5 for iid in ids}  # True -> y is A
        items = {f'{i + 1:03d}': d['prompts'][i] for i in range(n)}
        texts, meta = {}, {}
        for i, iid in enumerate(ids):
            texts[iid] = [d['texts'][x][i], d['texts'][y][i]]
            meta[iid] = [d['meta'][x][i], d['meta'][y][i]]
        name = f'{x}_vs_{y}'
        for o, sw in ((1, side), (2, {k: not v for k, v in side.items()})):
            (sheets / f'{name}_order{o}.md').write_text(render(items, order, texts, meta, sw))
        (keys / f'{name}.key.json').write_text(json.dumps({
            'pair': [x, y], 'seed': a.seed * 1000 + pi, 'item_order': order,
            'order1_A': {iid: (y if side[iid] else x) for iid in ids},
            'order2_A': {iid: (x if side[iid] else y) for iid in ids}}, indent=1))
        print(name)


if __name__ == '__main__':
    main()
