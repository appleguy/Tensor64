#!/usr/bin/env python3
"""Decode mix.*.json generations -> texts.json for falcon_blind_sheets.py, plus per-arm failure-mode stats.

  falcon_recipes_texts.py WORKDIR SETS OUT_TEXTS.json OUT_STATS.json
Stats per arm: eos rate, mean new tokens, repeated-4gram fraction (within a continuation), items with a >=3x loop of
the same 3-gram, share of continuations sharing <=2 words with the question (topic-loss proxy), exact-vs-fp32 count.
Descriptive only; the coherence verdict comes from the blind sheets.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import falcon_n64 as F  # noqa: E402
from falcon_divergence import items_of  # noqa: E402

work, sets, out_t, out_s = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(F.MODEL)
stops = set(F.stops_of(tok))
items = items_of(sets, 100)
res = {}
for f in sorted(work.glob('mix.*.json')):
    for k, v in json.loads(f.read_text()).items():
        res[k] = v
STOP = set('the a an of to and in is it for on with that this as are was be by or at from'.split())
words = lambda s: {w for w in re.findall(r'[a-z0-9]+', s.lower()) if w not in STOP}
texts, meta, stats = {}, {}, {}
for arm, v in res.items():
    g = v['gens']
    texts[arm] = [tok.decode([t for t in x if t not in stops], skip_special_tokens=True).strip() for x in g]
    meta[arm] = [f"{'eos' if x and x[-1] in stops else 'cap'}, {len(x)} new tokens" for x in g]
    rep = loops = tl = 0
    for x, it, t in zip(g, items, texts[arm]):
        grams = [tuple(x[i:i + 4]) for i in range(max(0, len(x) - 3))]
        rep += (len(grams) - len(set(grams))) / max(1, len(grams))
        tri = [tuple(x[i:i + 3]) for i in range(max(0, len(x) - 2))]
        loops += any(tri.count(c) >= 3 for c in set(tri))
        tl += len(words(t) & words(it['question'])) <= 1
    n = len(g)
    stats[arm] = dict(eos_rate=sum(m.startswith('eos') for m in meta[arm]) / n, mean_tokens=sum(map(len, g)) / n,
                      rep4=rep / n, loop3_items=loops, low_overlap_items=tl,
                      exact_vs_fp32=sum(a == b for a, b in zip(g, res['fp32']['gens'])),
                      **{k: v[k] for k in ('kl', 'top1', 'cont_lp', 'delta_lp') if k in v})
Path(out_t).write_text(json.dumps({'prompts': [it['question'] for it in items], 'texts': texts, 'meta': meta}, indent=1))
Path(out_s).write_text(json.dumps(stats, indent=1))
for a, s in stats.items():
    print(a, {k: round(x, 3) if isinstance(x, float) else x for k, x in s.items()})
