#!/usr/bin/env python3
"""Paired fixed-prompt seed-cluster bootstrap; inputs are exact arm/seed paths."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

ARMS = ('sqce', 'sqmix', 'sqmixall', 'sqqwen', 'sqnemo')

def load(root, arms, seeds):
    data, hashes = {}, {}
    expected = None
    for arm in arms:
        for seed in seeds:
            p = root / f'loop-{arm}{seed}' / 'generations.jsonl'
            raw = p.read_bytes()
            rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
            d = {(r['kind'], r['prompt']): r for r in rows}
            if len(rows) != 400 or len(d) != 400:
                raise ValueError(f'{p}: expected 400 unique prompt identities')
            if expected is None: expected = set(d)
            if set(d) != expected: raise ValueError(f'{p}: unmatched prompt identities')
            if sum(k[0] == 'evalq' for k in d) != 95 or sum(k[0] == 'trainq' for k in d) != 305:
                raise ValueError(f'{p}: expected evalq95/trainq305')
            data[arm, seed] = d
            hashes[str(p)] = hashlib.sha256(raw).hexdigest()
    return data, hashes

def verdict_for(lo, hi):
    return "EQUIVALENT" if lo > -.05 and hi < .05 else ("B_HIGHER" if lo > 0 else ("B_LOWER" if hi < 0 else "UNRESOLVED"))

def analyze(data, arms, seeds, draws=20000):
    keys = data[arms[0], seeds[0]].keys()
    result = {}
    rng = random.Random(163)
    indices = list(itertools.product(range(len(seeds)), repeat=len(seeds))) if len(seeds) <= 5 else [[rng.randrange(len(seeds)) for _ in seeds] for _ in range(draws)]
    draws = len(indices)
    for group in ('evalq', 'trainq'):
        selected = [k for k in keys if k[0] == group]
        result[group] = {'prompts': len(selected), 'metrics': {}}
        for metric, pred in [('loop', lambda r: r['max_4gram'] >= 3), ('eos', lambda r: r['stop'] == 'eos')]:
            means = {(a, s): sum(pred(data[a, s][k]) for k in selected)/len(selected) for a in arms for s in seeds}
            comparisons = {}
            for a, b in itertools.combinations(arms, 2):
                diffs = [means[b,s]-means[a,s] for s in seeds]
                boot = sorted(sum(diffs[i] for i in ids)/len(seeds) for ids in indices)
                lo, hi = boot[int(.025*(draws-1))], boot[int(.975*(draws-1))]
                verdict = verdict_for(lo, hi)
                comparisons[f'{b}-{a}'] = {'per_seed_pp': [100*x for x in diffs], 'mean_pp': 100*sum(diffs)/len(seeds), 'ci95_pp': [100*lo,100*hi], 'verdict': verdict}
            result[group]['metrics'][metric] = {'rates_percent': {a: [100*means[a,s] for s in seeds] for a in arms}, 'comparisons': comparisons}
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--arms', nargs='+', required=True, choices=ARMS)
    p.add_argument('--seeds', nargs='+', required=True, type=int)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if len(args.arms) < 2 or len(set(args.arms)) != len(args.arms) or len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds): p.error('need at least two unique arms and seeds')
    data, hashes = load(args.root, args.arms, args.seeds)
    out = {'arms': args.arms, 'seeds': args.seeds, 'input_sha256': hashes, 'method': 'fixed prompts, paired seed-cluster percentile bootstrap, exact through five seeds else 20000 draws, RNG seed 163; small seed counts have substantial uncertainty', 'caveat': 'trainq is exposed training data; sqmixall may expose held-out prompts; mixture comparison is not teacher identification', 'groups': analyze(data,args.arms,args.seeds)}
    text = json.dumps(out, indent=2, sort_keys=True) + '\n'
    if args.output: args.output.write_text(text)
    else: print(text, end='')
if __name__ == '__main__': main()
