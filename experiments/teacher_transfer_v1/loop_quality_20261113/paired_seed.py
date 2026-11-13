#!/usr/bin/env python3
"""Exact paired-seed cluster bootstrap, with prompt-identity matching."""
import itertools
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
arms = ('sqce', 'sqmix', 'sqmixall')
seeds = (11, 12, 13, 14)
data = {}
for arm in arms:
    for seed in seeds:
        p = root / f'loop-{arm}{seed}' / 'generations.jsonl'
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        d = {(r['kind'], r['prompt']): r for r in rows}
        if len(rows) != 400 or len(d) != 400:
            raise ValueError(f'{p}: expected 400 unique prompt identities')
        data[arm, seed] = d
keys = set(data[arms[0], seeds[0]])
for d in data.values():
    if set(d) != keys:
        raise ValueError('unmatched prompt identities')
print(f'paired prompts={len(keys)} seeds={seeds}; exact 4^4 seed-cluster percentile bootstrap; 95% CI')
for group in ('all', 'evalq', 'trainq'):
 print('GROUP', group)
 selected = keys if group == 'all' else {k for k in keys if k[0] == group}
 print('prompts', len(selected))
 for metric, pred in [('loop', lambda r: r['max_4gram'] >= 3), ('eos', lambda r: r['stop'] == 'eos')]:
     means = {(a, s): sum(int(pred(data[a, s][k])) for k in selected) / len(selected) for a in arms for s in seeds}
     for a in arms:
         print(metric, a, 'rates=', ','.join(f'{means[a,s]*100:.3f}' for s in seeds), f'mean={sum(means[a,s] for s in seeds)*25:.3f}%')
     for a, b in itertools.combinations(arms, 2):
         diffs = [means[b,s]-means[a,s] for s in seeds]
         boot = sorted(sum(x)/4 for x in itertools.product(diffs, repeat=4))
         lo, hi = boot[int(.025*(len(boot)-1))], boot[int(.975*(len(boot)-1))]
         print(f'{metric} {b}-{a}: {sum(diffs)*25:+.3f}pp CI [{lo*100:+.3f},{hi*100:+.3f}]pp', 'EQUIVALENT' if lo > -.05 and hi < .05 else 'UNRESOLVED')
