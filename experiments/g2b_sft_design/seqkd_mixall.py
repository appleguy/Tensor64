#!/usr/bin/env python3
"""All-prompt mixed set (b-tox scale-up): per record rotate over the arms whose answer passes the seqkd_build filter
(reviewed always valid), so all admitted prompts are kept. Usage: seqkd_mixall.py admitted.jsonl TOKENIZER OUT qwen=gen.jsonl nemo=gen.jsonl"""
import json, re, sys
from tokenizers import Tokenizer
adm, tokp, out, *arms = sys.argv[1:]
tok = Tokenizer.from_file(tokp)
gens = {n: {r['id']: r for r in map(json.loads, open(p))} for n, p in (s.split('=', 1) for s in arms)}
def ok(g):
    t = g['answer'].strip()
    return (g['finish'] == 'stop' and t and t.isascii() and len(t.split()) <= 75 and len(tok.encode(t).ids) <= 96
            and '<think' not in t and not re.search(r'(^|\n)\s*([-*#]|\d+\.)\s', t) and '**' not in t)
recs = [json.loads(l) for l in open(adm)]
use = {'ce': 0}
with open(out, 'w') as o:
    for i, r in enumerate(recs):
        valid = ['ce'] + [n for n, g in gens.items() if r['record_id'] in g and ok(g[r['record_id']])]
        a = valid[i % len(valid)]; use[a] = use.get(a, 0) + 1
        q = dict(r); q['turns'] = [list(t) for t in r['turns']]
        if a != 'ce': q['turns'][-1][1] = gens[a][r['record_id']]['answer'].strip()
        o.write(json.dumps(q) + '\n')
print(len(recs), use)
