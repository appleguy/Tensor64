#!/usr/bin/env python3
"""Count retro/N64 supply (chars; tokens ~ chars/4.2, estimate, not the frozen tokenizer)."""
import json, os, re, sys, collections
R = '/Volumes/NVM/Tensor64-Private/working/t64-corpus/retro_20261020/'
N64 = re.compile(r'(^|[/_ \-\.])(n64|nintendo[ _]?64|ultra[ _]?64)([/_ \-\.]|$)', re.I)
tot = collections.Counter(); n64 = collections.Counter(); docs = collections.Counter()
def add(src, text, path):
    n = len(text); tot[src] += n; docs[src] += 1
    if N64.search(path) or N64.search(text[:2000]): n64[src] += n
def jsonl(src, f):
    for line in open(f, encoding='utf-8', errors='replace'):
        r = json.loads(line); m = r.get('meta') or {}
        add(src, r.get('text', ''), (m.get('source_member_path') or '') + ' ' + (m.get('title') or ''))
jsonl('gamefaqs_normalized', R + 'scrape/gamefaqs/normalized.jsonl')
for fn in sorted(os.listdir(R + 'screened')):
    if fn.endswith('.jsonl'): jsonl('ia_screened', R + 'screened/' + fn)
for k in sorted(tot):
    print(f'{k}\tdocs={docs[k]}\tchars={tot[k]}\test_tok={tot[k]/4.2/1e6:.1f}M\tn64_chars={n64[k]}\tn64_est_tok={n64[k]/4.2/1e6:.2f}M')
