#!/usr/bin/env python3
"""make_tables.py RESULTS_DIR -> markdown tables (side-by-side + agreement) on stdout."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
cl = lambda t: t.replace('<|im_end|>', '⏹').replace('<|end_of_text|>', '').replace('\n', ' ⏎ ').replace('|', '\\|').strip()[:110]
for name in ('falcon', 'monad'):
    f = d / f'{name}.jsonl'
    if not f.exists():
        continue
    R = [json.loads(l) for l in open(f)]
    for mode in sorted({r['mode'] for r in R}):
        S = [r for r in R if r['mode'] == mode]
        print(f'\n### {name} / {mode}\n\n| # | prompt | full (fp32) | 8-bit | 4-bit (GPTQ g64) |\n|---|---|---|---|---|')
        for i in sorted({r['i'] for r in S}):
            c = {r['variant']: r for r in S if r['i'] == i}
            print(f"| {i} | {c['fp32']['prompt']} | {cl(c['fp32']['text'])} | {cl(c['int8']['text'])} | {cl(c['w4']['text'])} |")
        print(f'\nAgreement with fp32 ({name}/{mode}, n={len({r["i"] for r in S})}): gen_match = positionwise token match over longer length; prefix = mean leading identical tokens; exact = identical sequences.\n')
        print('| variant | gen_match | mean prefix | exact |\n|---|---|---|---|')
        for v in ('int8', 'w4'):
            x = [r for r in S if r['variant'] == v]
            print(f"| {v} | {sum(r['gen_match'] for r in x)/len(x):.3f} | {sum(r['gen_prefix'] for r in x)/len(x):.1f} | {sum(r['exact'] for r in x)}/{len(x)} |")
