#!/usr/bin/env python3
"""quant_sweep_table.py SUMMARY.json [...] -> markdown table (from quant_sweep.py summaries)."""
import json, sys
for f in sys.argv[1:]:
    s = json.load(open(f)); n = next(iter(s.values()))['items']
    print(f'\n**{f.split("/")[-1].replace(".summary.json","")}** ({n} items)\n')
    print('| variant | bpb | d bpb vs fp32 | KL to fp32 (nats/tok) | tf argmax agree | greedy match / prefix | bpw linear | bpw whole |')
    print('|---|---|---|---|---|---|---|---|')
    b = s['fp32']['bpb']
    for v, r in s.items():
        g = lambda k, f='{:.3f}': f.format(r[k]) if r.get(k) is not None else '-'
        print(f"| {v} | {r['bpb']:.4f} | {r['bpb']-b:+.4f} | {g('kl','{:.4f}')} | {g('tf_agree')} | "
              f"{g('gen_match','{:.2f}')} / {g('gen_prefix','{:.2f}')} | {g('bpw_linear','{:.3f}')} | {r['bpw_total']:.2f} |")
    print('\nSample (first fixed95 prompt, greedy):\n')
    for v, r in s.items():
        print(f"- `{v}`: {(r.get('sample') or '').strip()[:220]!r}")
