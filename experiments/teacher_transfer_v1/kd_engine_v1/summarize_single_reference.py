#!/usr/bin/env python3
"""Summarize a single-prefix result without loading its full JSON into memory."""
import argparse
import json
import math
from pathlib import Path


def iter_windows(path, chunk_size=65536):
    decoder = json.JSONDecoder()
    with open(path, encoding='utf8') as f:
        buf = ''
        marker = '"windows":['
        while marker not in buf:
            chunk = f.read(chunk_size)
            if not chunk or len(buf) > 1048576:
                raise ValueError('missing windows array')
            buf += chunk
        buf = buf.split(marker, 1)[1]
        first = True
        while True:
            while not buf:
                buf = f.read(chunk_size)
                if not buf: raise ValueError('truncated windows array')
            buf = buf.lstrip()
            if not buf: continue
            if buf[0] == ']':
                suffix = buf[1:] + f.read()
                tail = json.loads('{' + suffix.lstrip().removeprefix(',') )
                if 'positions' not in tail: raise ValueError('missing position count')
                return tail['positions']
            if not first:
                if buf[0] != ',': raise ValueError('missing window separator')
                buf = buf[1:].lstrip()
            first = False
            while True:
                try:
                    value, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    chunk = f.read(chunk_size)
                    if not chunk: raise ValueError('invalid or truncated window')
                    buf += chunk
            yield value
            buf = buf[end:]


def summarize(path):
    masses = []
    times = []
    max_error = 0.0
    windows = 0
    stream = iter_windows(path)
    while True:
        try: window = next(stream)
        except StopIteration as done:
            expected = done.value
            break
        windows += 1
        for head in window['heads']:
            top = head['top128']
            if len(top) != 128: raise ValueError('expected 128 candidates')
            mass = math.fsum(math.exp(t['logit'] - head['logZ']) for t in top)
            if not math.isfinite(mass) or not 0 <= mass <= 1.000000001:
                raise ValueError('invalid captured mass')
            seconds = head['decode_seconds']
            if not math.isfinite(seconds) or seconds <= 0: raise ValueError('invalid decode time')
            masses.append(mass)
            times.append(seconds)
            max_error = max(max_error, abs(mass - head['captured_mass']))
    if not masses or len(masses) != expected: raise ValueError('position count mismatch')
    masses.sort()
    def quantile(q):
        pos = q * (len(masses)-1)
        lo = int(pos)
        return masses[lo] + (masses[min(lo+1, len(masses)-1)] - masses[lo]) * (pos-lo)
    seconds = math.fsum(times)
    return {'windows': windows, 'positions': len(masses),
            'captured_mass_at_128': {'min': masses[0], 'mean': math.fsum(masses)/len(masses),
                                     'median': quantile(.5), 'p90': quantile(.9), 'max': masses[-1]},
            'max_mass_recompute_error': max_error, 'decode_seconds': seconds,
            'positions_per_decode_second': len(masses)/seconds,
            'timing_note': 'Synchronized native decode time only; excludes model load, template preparation and I/O.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(summarize(args.input), indent=2, allow_nan=False)+'\n', encoding='utf8')


if __name__ == '__main__': main()
