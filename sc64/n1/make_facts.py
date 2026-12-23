#!/usr/bin/env python3
"""make_facts.py TOKENIZER.json FACTS.txt OUT.tsv [PREFIX]: a line per fact in FACTS.txt -> "ids<tab>words" for host_facts.c.
The ids are those of PREFIX + the fact (PREFIX "Answer: ": the fact is shown as an earlier answer). Plain ASCII text; checked against demo-prompts.jsonl."""
import json, os, re, sys
j = json.load(open(sys.argv[1])); v = j['model']['vocab']; bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; m = {b: chr(b) for b in bs}; n = 0
for b in range(256):
    if b not in bs: m[b] = chr(256 + n); n += 1
rank = {tuple(x.split(' ') if isinstance(x, str) else x): i for i, x in enumerate(j['model']['merges'])}
WORD = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
def encode(s):
    out = []
    for w in WORD.findall(s):
        p = [m[b] for b in w.encode('ascii')]
        while len(p) > 1:
            best = min((rank.get((p[i], p[i + 1]), 1e9), i) for i in range(len(p) - 1))
            if best[0] == 1e9: break
            i = best[1]; p[i:i + 2] = [p[i] + p[i + 1]]
        out += [v[x] for x in p]
    return out
if __name__ == '__main__':
    for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo-prompts.jsonl')):
        d = json.loads(l); assert encode(d['prompt']) == d['ids'], 'differs from the reference ids: ' + d['prompt']
    pre = sys.argv[4] if len(sys.argv) > 4 else 'Answer: '
    with open(sys.argv[3], 'w') as o:
        for t in open(sys.argv[2]):
            if t.strip(): o.write(' '.join(map(str, encode(pre + t.strip()))) + '\t' + t.strip() + '\n')
