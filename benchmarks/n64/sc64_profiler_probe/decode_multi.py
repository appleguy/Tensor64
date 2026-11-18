#!/usr/bin/env python3
"""Decode complete tagged T64PROF captures; do not infer a missing terminator."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

if __package__:
    from .decode import decode
else:
    from decode import decode


@dataclass
class TaggedCapture:
    samples: dict
    skips: list
    summary: dict | None
    windows: list


def fields(parts):
    out = {}
    for part in parts:
        key, sep, value = part.partition('=')
        if not sep or not key or not value or key in out:
            raise ValueError('invalid or duplicate T64PROF field')
        out[key] = value
    return out


def natural(value):
    if not re.fullmatch(r'[0-9]+', value):
        raise ValueError('invalid nonnegative profiler counter')
    return int(value)


def sample_key(kv):
    tok, unit = natural(kv.pop('tok')), kv.pop('unit')
    if not re.fullmatch(r'[A-Za-z0-9_.+-]+', unit):
        raise ValueError('invalid profiler unit tag')
    return tok, unit


def parse_tagged(text, *, require_summary=False):
    samples, skips, seen = {}, [], set()
    summary = None
    current = None
    done = False
    for raw in text.splitlines(keepends=True):
        start = raw.find('T64PROF,')
        if start < 0:
            continue
        line = raw[start:].strip()
        kind, *args = line.split(',')[1:]
        if done or not raw.endswith(('\n', '\r')):
            raise ValueError('T64PROF data after DONE or torn line')
        if kind == 'ERROR':
            raise ValueError(line)
        if kind == 'DONE':
            if args or not samples or (summary is None and require_summary):
                raise ValueError('incomplete T64PROF DONE')
            done = True
        elif summary is not None:
            raise ValueError('T64PROF data after SUMMARY')
        elif kind == 'SUMMARY':
            summary = fields(args)
        elif kind in ('META', 'SKIP'):
            kv = fields(args)
            key = sample_key(kv)
            if key in seen:
                raise ValueError('duplicate or contradictory T64PROF tag')
            seen.add(key)
            if kind == 'SKIP':
                skips.append(dict(tok=key[0], unit=key[1], **kv))
                current = None
            else:
                meta = {k: natural(v) for k, v in kv.items()}
                if not {'records', 'status', 'loss', 'waits', 'failures'} <= meta.keys():
                    raise ValueError('incomplete T64PROF metadata')
                if not 0 <= meta['records'] <= 4 or meta['status'] & 14:
                    raise ValueError('T64PROF hardware status or record cap rejected')
                samples[key] = (meta, [])
                current = key
        elif kind == 'REC':
            if len(args) != 19:
                raise ValueError('T64PROF record must have sixteen words')
            key = sample_key(fields(args[:2]))
            if key != current or key not in samples:
                raise ValueError('T64PROF record tag does not match active sample')
            recs = samples[key][1]
            if natural(args[2]) != len(recs) or any(not re.fullmatch(r'[0-9a-fA-F]{4}', x) for x in args[3:]):
                raise ValueError('invalid T64PROF record sequence or word')
            recs.append('T64PROF,REC,' + ','.join(args[2:]))
        else:
            raise ValueError('unknown T64PROF marker: ' + kind)
    if not done:
        raise ValueError('incomplete T64PROF capture: missing DONE')
    if summary is not None:
        if (natural(summary['armed']) != len(samples)
                or natural(summary.get('skipped', '0')) != len(skips)):
            raise ValueError('FPGA skip/armed summary does not match emitted samples')
    out = []
    for (tok, unit), (meta, recs) in sorted(samples.items()):
        if len(recs) != meta['records']:
            raise ValueError('T64PROF declared record count differs from capture')
        if not recs:
            continue  # Explicitly observed unit with no retained PI windows.
        m = 'T64PROF,META,' + ','.join(f'{k}={v}' for k, v in meta.items())
        # Use the legacy word decoder only after a real stream DONE and record-count validation.
        for r in decode('\n'.join([m, *recs, 'T64PROF,DONE']) + '\n'):
            r.update(tag=dict(tok=str(tok), unit=unit), tok=str(tok), unit=unit)
            out.append(r)
    return TaggedCapture(samples, skips, summary, out)


def decode_multi(text):
    return parse_tagged(text).windows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('capture', type=Path)
    a = p.parse_args()
    try:
        for r in decode_multi(a.capture.read_text(errors='replace')):
            print(json.dumps(r, sort_keys=True))
    except (ValueError, KeyError) as e:
        p.exit(1, f'decode_multi: {e}\n')


if __name__ == '__main__':
    main()
