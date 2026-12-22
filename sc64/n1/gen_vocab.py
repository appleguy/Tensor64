#!/usr/bin/env python3
"""gen_vocab.py TOKENIZER.json PROMPT_IDS.jsonl OUT.h [HOST_T_LINES]: token id -> bytes table and the built-in prompts for demo.c; prints the host text"""
import json, sys
j = json.load(open(sys.argv[1])); v = j['model']['vocab']; bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; m = {chr(b): b for b in bs}; n = 0
for b in range(256):
    if b not in bs: m[chr(256 + n)] = b; n += 1
special = {a['id']: a['content'] for a in j['added_tokens'] if a.get('special')}; inv = {i: s for s, i in v.items()}; V = max([*inv, *special]) + 1
tok = [b'' if i in special or i not in inv else bytes(m[c] for c in inv[i]) for i in range(V)]
P = [json.loads(l) for l in open(sys.argv[2])]
for p in P: assert b''.join(tok[i] for i in p['ids']).decode() == p['prompt'], p
skip = [sum(1 << s for s in set(p.get('skip', []))) for p in P]        # "skip": Varied seeds (1..10) the menu steps over
assert all(m & 0x7fe != 0x7fe and not m & ~0x7fe for m in skip), 'skip: seeds 1..10, not all of them'
off = [0]
for t in tok: off.append(off[-1] + len(t))
q = lambda s: json.dumps(s, ensure_ascii=True)
o = [f'#define VOCAB {V}', f'static const uint16_t vocab_off[{V+1}] = {{{",".join(map(str, off))}}};', f'static const uint8_t vocab_txt[{off[-1]}] = {{{",".join(str(b) for t in tok for b in t)}}};',
     f'#define NPROMPT {len(P)}', 'static const struct { const char *text; int n; uint16_t ids[64]; uint16_t skip; } prompts[NPROMPT] = {' + ','.join(f'{{{q(p["prompt"])},{len(p["ids"])},{{{",".join(map(str, p["ids"]))}}},{m}}}' for p, m in zip(P, skip)) + '};']
assert off[-1] < 65536; open(sys.argv[3], 'w').write('\n'.join(o) + '\n'); print('vocab', V, 'bytes', off[-1], 'special', special)
if len(sys.argv) > 4:
    T = {}
    for l in open(sys.argv[4]): f = l.split(); T.setdefault(int(f[1]), []).append(int(f[3]))
    for k, ids in T.items():
        if k: n = len(P[k-1]['ids']); print(k, repr(P[k-1]['prompt']), '->', repr(b''.join(tok[i] for i in ids[n-1:]).decode(errors='replace')))
