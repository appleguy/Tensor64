#!/usr/bin/env python3
"""Validate v2 probe telemetry, including every fast and control transfer."""
from __future__ import annotations
import re

SIZES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576)

def verify(text: str) -> dict:
    rows, meta, done, reasons = [], None, None, []
    for tag, fields in re.findall(r'T64BENCH,(PI_SWEEP_META|PI_SWEEP|PI_SWEEP_DONE),([^\r\n]*)', text):
        kv = dict(part.split('=', 1) for part in fields.split(',') if '=' in part)
        if tag == 'PI_SWEEP_META': meta = kv
        elif tag == 'PI_SWEEP_DONE': done = kv
        else: rows.append(kv)
    expected = [(pwd, rls, size, load) for size in SIZES for pwd, rls, load in ((4,0,0),(5,1,0))]
    expected += [(4,0,65536,1),(4,0,65536,2),(4,0,65536,0)]
    if not meta or meta.get('set') != 'V' or int(meta.get('configs', -1)) != len(expected): reasons.append('invalid meta')
    if not done or done.get('pass') != '1' or done.get('dom1_bad') != '0': reasons.append('invalid terminal')
    if len(rows) != len(expected): reasons.append('wrong row count')
    for i, (row, exp) in enumerate(zip(rows, expected)):
        try:
            if tuple(int(row[k]) for k in ('pwd','rls','dma_bytes','load')) != exp or int(row['lat']) != 5 or int(row['pgs']) != 15 or int(row['start_off']) != 0: raise ValueError('configuration')
            if int(row['dmas']) != 128 or int(row['bytes']) != 128*exp[2]: raise ValueError('byte count')
            if int(row['readback_ok']) != 1 or int(row['timeouts']) or int(row['bad_words']) or int(row['bad_dmas']): raise ValueError('DMA/data failure')
            if not 0 < int(row['ticks_min']) <= int(row['ticks_med']) <= int(row['ticks_max']): raise ValueError('tick order')
        except (KeyError,ValueError) as exc: reasons.append(f'row {i}: {exc}')
    return {'verdict': 'FAIL' if reasons else 'PASS', 'reasons': reasons, 'meta': meta, 'done': done, 'configs': rows}
