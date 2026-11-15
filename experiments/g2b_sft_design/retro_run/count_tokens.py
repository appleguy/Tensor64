#!/usr/bin/env python3
"""Exact token count of admitted.jsonl with the frozen student tokenizer (no BOS/EOS), by group/n64 class."""
import json, sys, collections
from multiprocessing import Pool
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[2])
def work(chunk):
    c = collections.Counter()
    for line in chunk:
        d = json.loads(line)
        c[f"{d['group']}/n64={d['n64']}"] += len(tok.encode(d['text'], add_special_tokens=False).ids)
    return c
if __name__ == '__main__':
    lines = open(sys.argv[1]).read().splitlines()
    chunks = [lines[i::64] for i in range(64)]
    tot = collections.Counter()
    with Pool(24) as p:
        for c in p.imap_unordered(work, chunks): tot.update(c)
    out = dict(tot); out['total'] = sum(tot.values())
    out['n64_total'] = sum(v for k, v in tot.items() if k.endswith('n64=True'))
    print(json.dumps(out, indent=1))
