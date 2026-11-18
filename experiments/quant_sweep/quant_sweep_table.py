#!/usr/bin/env python3
"""quant_sweep_table.py SUMMARY.json [...] -> markdown table + decoded sample (from quant_sweep.py summaries)."""
import json, sys
for f in sys.argv[1:]:
    s = json.load(open(f)); n = next(iter(s.values()))['items']
    print(f'\n**{f.split("/")[-1].replace(".summary.json","")}** ({n} held-out items)\n')
    print('| variant | bpb | d bpb % | KL to fp32 | tf argmax agree | greedy matched tok / 128 | first diverge step | bpw linear | bpw whole |')
    print('|---|---|---|---|---|---|---|---|---|')
    b = s['fp32']['bpb']
    for v, r in s.items():
        g = lambda k, f='{:.3f}': f.format(r[k]) if r.get(k) is not None else '-'
        print(f"| {v} | {r['bpb']:.4f} | {100*(r['bpb']/b-1):+.2f}% | {g('kl','{:.4f}')} | {g('tf_agree')} | "
              f"{g('gen_matched_tokens','{:.1f}')} | {g('gen_first_div','{:.1f}')} | {g('bpw_linear','{:.2f}')} | {r['bpw_total']:.2f} |")
    print('\nSample (first fixed95 prompt, greedy):\n')
    for v, r in s.items():
        print(f"- `{v}`: {(r.get('sample') or '').strip()[:220]!r}")
