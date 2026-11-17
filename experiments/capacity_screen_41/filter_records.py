#!/usr/bin/env python3
"""b-913l.4.1: keep the chat1m records whose complete conversation fits the 256-token window under every screen tokenizer, so all arms
train on the identical SFT set (8K is the longer tokenization, so it binds). usage: filter_records.py RECORDS OUT TOK [TOK...]"""
import json, sys
from experiments.g2b_sft_design.templates import chat, load_tokenizer

recs, out, toks = sys.argv[1], sys.argv[2], [load_tokenizer(t) for t in sys.argv[3:]]
kept = dropped = 0
with open(recs) as f, open(out, 'w') as o:
    for l in f:
        r = json.loads(l)
        try:
            for t in toks:
                chat(t, [(a, b) for a, b in r['turns']], max_tokens=256)
        except ValueError:
            dropped += 1
            continue
        o.write(l); kept += 1
print(json.dumps({"kept": kept, "dropped": dropped}))
