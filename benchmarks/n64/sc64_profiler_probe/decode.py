#!/usr/bin/env python3
"""Convert complete T64PROF USB capture logs to one JSON object per record."""
import argparse
import json
from pathlib import Path


def decode(text):
    meta = None
    records = []
    done = False
    for line in text.splitlines():
        line = line[line.find('T64PROF,'):] if 'T64PROF,' in line else ''
        fields = line.strip().split(',')
        if len(fields) < 2:
            continue
        if fields[1] == 'ERROR':
            raise ValueError(line)
        if fields[1] == 'META':
            if meta is not None:
                raise ValueError('duplicate metadata')
            meta = {k: int(v) for k, v in (f.split('=', 1) for f in fields[2:])}
        elif fields[1] == 'REC':
            if meta is None or len(fields) != 19:
                raise ValueError('invalid record')
            index = int(fields[2]); w = [int(v, 16) for v in fields[3:]]
            if index != len(records) or any(v < 0 or v > 65535 for v in w):
                raise ValueError('invalid record index or word')
            def val(start, n):
                return sum(w[start + i] << (16 * i) for i in range(n))
            schema_id = w[0] & 255
            if schema_id not in (1, 2) or w[1] != 0 or w[0] & 0xf100:
                raise ValueError('unsupported record header')
            first, last = val(4, 4), val(8, 4)
            record = dict(schema='sc64_profiler_summary_v2' if schema_id == 2 else 'sc64_profiler_v1',
                index=index, first_tick=first, last_tick=last,
                duration_ticks=(last-first) % (1 << 64), tick_ns=10, observed_tick_shift=1,
                address=val(12, 2), bytes=val(14, 2),
                write=bool(w[0] & 0x200), wait=bool(w[0] & 0x400),
                failure=bool(w[0] & 0x800), **meta)
            if schema_id == 2:
                if meta['loss'] or meta['records'] != 1 or val(2, 2) == 0:
                    raise ValueError('invalid summary counters')
                record['window_count'] = val(2, 2)
            else:
                record['sequence'] = val(2, 2)
            records.append(record)
        elif fields[1] == 'DONE':
            done = True
    if not done or meta is None or len(records) != meta['records'] or not records:
        raise ValueError('incomplete or empty capture')
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('capture', type=Path)
    a = p.parse_args()
    try:
        for record in decode(a.capture.read_text(errors='replace')):
            print(json.dumps(record, sort_keys=True))
    except (ValueError, KeyError) as e:
        p.exit(1, f'decode: {e}\n')

if __name__ == '__main__':
    main()
