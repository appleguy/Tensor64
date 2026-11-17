#!/usr/bin/env python3
"""Tables for the b-5fbif.8 note from n64_sweep.py outputs.

  n64_report.py DIR            -> markdown: variants (quality + Tick), sensitivity summary, code entropy
Entropy: zeroth-order empirical entropy of the quantized weight codes (per matrix, weighted by size) from the
sequential-GPTQ caches; the entropy-coded stream would cut PI bytes but needs a variable-length decoder on the VR4300
(the RDP's TLUT palette lookup only maps fixed-width indices). Break-even = CPU cycles/symbol that the PI saving pays for.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsp_numerics as R  # noqa: E402
import tick_plan_price as T  # noqa: E402

CPU_HZ = 93.75e6


def variants(out: Path):
    summ = {}
    for f in sorted(out.glob('summary.*.json')):
        for k, v in json.loads(f.read_text()).items():
            if k == 'fp32' or 'spec' not in v:
                continue
            summ[k] = v
    return summ


def table(summ, fp):
    lines = ['| variant | fmt | quantizer | MAC/readout | act | bpw (Tick) | Tick ms (KV fp16) | Tick ms (KV int8) | bound | bpb | d bpb | KL | top-1 | PC ctx64 match / prefix / exact | clamp/wrap frac |',
             '|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|']
    for k, v in sorted(summ.items(), key=lambda kv: kv[1]['kl']):
        sp, t = v['spec'], v.get('tick')
        t8 = None
        if t:
            plan = {'default': sp['fmt']}
            if sp.get('plan'):
                plan = {(int(a.split('.')[0]), a.split('.')[1]): b for a, b in json.loads(Path(sp['plan']).read_text()).items()}
                plan['default'] = 'w4_g32'
            t8 = T.plan_cost(plan, head=sp['head'], kv='int8_h64')['token_ms']
        fmt = Path(sp['plan']).stem if sp.get('plan') else sp['fmt']
        q = 'QAT-SD' if str(sp['q']).startswith('file:') else sp['q']
        mac = sp['mac'] + (f"/pos{sp['pos']}" if sp.get('pos') is not None else '') + (f"/hr{sp['hr']}" if sp['mac'] != 'float' else '')
        lines.append(f"| {k} | {fmt} | {q} | {mac} | {sp['act']} | {t['bpw'] if t else '-'} | {t['token_ms'] if t else '-'} | "
                     f"{t8 if t8 else '-'} | {t['bound'] if t else '-'} | {v['bpb']:.4f} | {v['bpb'] - fp['bpb']:+.4f} | {v['kl']:.4f} | "
                     f"{v['top1']:.3f} | {v['pc_match']:.3f} / {v['pc_prefix']:.1f} / {v['pc_exact']}/{v['pc_items']} | {v['sat_frac']:.2e} |")
    return '\n'.join(lines)


def kv_table(summ):
    rows = [(k, v) for k, v in summ.items() if v['spec'].get('kv', 'fp32') != 'fp32' or k.startswith('C_')]
    lines = ['| variant | weights | KV | KV B/elem | attention ms ctx64 (Tick) | bpb | KL | top-1 | PC match / exact |', '|---|---|---|---:|---:|---:|---:|---:|---|']
    a = T.ATTN[64]
    for k, v in sorted(rows, key=lambda kv: kv[0]):
        kv = v['spec']['kv']
        b = T.KV_BYTES.get(kv, 4.0)
        attn = a['rope'] + a['dots'] + a['softmax'] + a['other'] + a['reduce'] * b / 2
        lines.append(f"| {k} | {v['spec']['fmt']} | {kv} | {b:.3f} | {attn:.1f} | {v['bpb']:.4f} | {v['kl']:.4f} | {v['top1']:.3f} | {v['pc_match']:.3f} / {v['pc_exact']} |")
    return '\n'.join(lines)


def sens_summary(out: Path):
    lines = []
    for f in sorted(out.glob('sens.*.json')):
        d = json.loads(f.read_text())
        if 'base' not in d:
            continue
        b = d['base']['kl']
        blocks = [(int(k[5:]), v['kl'] - b) for k, v in d.items() if k.startswith('block')]
        types = [(k[5:], v['kl'] - b) for k, v in d.items() if k.startswith('type:')]
        blocks.sort(key=lambda x: -abs(x[1]))
        lines.append(f"- `{f.name}` (base KL {b:.4f}, {len(blocks)} blocks): top |dKL| blocks "
                     + ', '.join(f'{li}: {x:+.4f}' for li, x in blocks[:8])
                     + f"; median block dKL {sorted(x for _, x in blocks)[len(blocks) // 2]:+.4f}; sum of block dKL {sum(x for _, x in blocks):+.4f}"
                     + ('; types ' + ', '.join(f'{t}: {x:+.4f}' for t, x in types) if types else ''))
    return '\n'.join(lines)


def entropy(out: Path):
    lines = ['| format (one-shot GPTQ codes, 448 body matrices) | code bits | H(codes) bits/w | scale bits/w | entropy-coded bpw | PI ms saved/token | break-even VR4300 cycles/symbol |',
             '|---|---:|---:|---:|---:|---:|---:|']
    n_body = sum(o * i for _, o, i in T.MATS) * 64
    fmts = sorted({p.name.split('.')[0] for p in (out / 'qcache').glob('*.gptq.model.*.pt')})
    for fmt in fmts:
        files = sorted((out / 'qcache').glob(f'{fmt}.gptq.model.*.pt'))
        if fmt not in R.FORMATS or fmt not in T.PRICE or len(files) != 448:
            continue
        h = n = 0
        for fp in files:
            qw = torch.load(fp, weights_only=False)
            k = qw.codes.numel()
            h += R.code_entropy_bits(qw.codes) * k
            n += k
        hb = h / n
        f = R.FORMATS[fmt]
        bits = T.PRICE[fmt][0]
        sb = T.mat_cost(fmt, 256, 256)['bytes'] * 8 / 65536 - bits
        saved = (bits - hb) / 8 * n_body * T.PI_TICKS_PER_BYTE / T.TICKS_PER_MS
        be = saved / 1e3 * CPU_HZ / n_body
        lines.append(f'| {fmt} | {bits} | {hb:.3f} | {sb:.3f} | {hb + sb:.3f} | {saved:.1f} | {be:.3f} |')
    return '\n'.join(lines)


def main():
    out = Path(sys.argv[1])
    ref = sorted(out.glob('ref_fp32_*.pt'))[-1]
    fp = torch.load(ref)['summary']
    summ = variants(out)
    print(f"FP32: bpb {fp['bpb']:.4f}, {fp['items']} items, PC-study FP32 identical {fp['pc_study_fp32_identical']}/30\n")
    print(table(summ, fp)); print()
    print(kv_table(summ)); print()
    print(sens_summary(out)); print()
    print(entropy(out))


if __name__ == '__main__':
    main()
