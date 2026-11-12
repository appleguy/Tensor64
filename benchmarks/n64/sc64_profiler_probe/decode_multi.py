#!/usr/bin/env python3
"""Decode tagged multi-sample T64PROF logs from t64_fpga_prof.h (META/REC lines carry 'tok=N,unit=NAME' tags)."""
import argparse
import json
from pathlib import Path

from decode import decode

def split(text):
    """Yield (tag dict, plain single-sample log text) per META block."""
    blocks, cur = [], None
    for line in text.splitlines():
        line = line[line.find('T64PROF,'):] if 'T64PROF,' in line else ''
        f = line.strip().split(',')
        if len(f) < 2:
            continue
        if f[1] == 'ERROR':
            raise ValueError(line)
        if f[1] == 'META':
            i = next(k for k, v in enumerate(f) if v.startswith('status='))
            tag = dict(x.split('=', 1) for x in f[2:i])
            cur = (tag, [','.join(f[:2] + f[i:])]); blocks.append(cur)
        elif f[1] == 'REC' and cur is not None:
            ntag = len(cur[0])
            cur[1].append(','.join(f[:2] + f[2 + ntag:]))
    return [(t, '\n'.join(l + ['T64PROF,DONE'])) for t, l in blocks]

def decode_multi(text):
    out = []
    for tag, body in split(text):
        for r in decode(body):
            r.update(tag=tag, **{k: v for k, v in tag.items()})
            out.append(r)
    return out

def main():
    p = argparse.ArgumentParser(); p.add_argument('capture', type=Path); a = p.parse_args()
    try:
        for r in decode_multi(a.capture.read_text(errors='replace')):
            print(json.dumps(r, sort_keys=True))
    except (ValueError, KeyError, StopIteration) as e:
        p.exit(1, f'decode_multi: {e}\n')

if __name__ == '__main__':
    main()
