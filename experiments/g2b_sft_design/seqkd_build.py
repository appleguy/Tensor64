#!/usr/bin/env python3
"""Build matched SFT record files from teacher answers (b-tox sequence-level KD). Usage:
seqkd_build.py admitted.jsonl TOKENIZER OUTPREFIX arm1=gen1.jsonl arm2=gen2.jsonl ...
Common prompt ids = records whose answer passes the filter in EVERY arm (D07); writes OUTPREFIX-<arm>.jsonl and OUTPREFIX-ce.jsonl
(reviewed answers, same ids). Filter: finish=stop, ASCII, non-empty, <=75 words, <=96 P16 tokens, no think/markdown markers."""
import json, sys, re
from tokenizers import Tokenizer
adm, tokp, pre, *arms = sys.argv[1:]
tok = Tokenizer.from_file(tokp)
gens = {}
for s in arms:
    name, path = s.split('=', 1)
    gens[name] = {r['id']: r for r in map(json.loads, open(path))}
def ok(g):
    t = g['answer'].strip()
    return (g['finish'] == 'stop' and t and t.isascii() and len(t.split()) <= 75 and len(tok.encode(t).ids) <= 96
            and '<think' not in t and not re.search(r'(^|\n)\s*([-*#]|\d+\.)\s', t) and '**' not in t)
recs = [json.loads(l) for l in open(adm)]
keep = [r for r in recs if all(r['record_id'] in g and ok(g[r['record_id']]) for g in gens.values())]
print('records', len(recs), 'common-valid', len(keep), {n: sum(1 for r in recs if r['record_id'] in g and ok(g[r['record_id']])) for n, g in gens.items()})
def dump(name, fn):
    with open(f'{pre}-{name}.jsonl', 'w') as o:
        for r in keep:
            q = dict(r); q['turns'] = [list(t) for t in r['turns']]; q['turns'][-1][1] = fn(r); o.write(json.dumps(q) + '\n')
dump('ce', lambda r: r['turns'][-1][1])
for n, g in gens.items(): dump(n, lambda r, g=g: g[r['record_id']]['answer'].strip())
