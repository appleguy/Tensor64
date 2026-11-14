#!/usr/bin/env python3
"""Recompute first-token trace metrics and check pinned runtime anchors."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('capture',type=Path)
p.add_argument('--control',type=Path,help='optional earlier independent capture to compare trace bytes')
a=p.parse_args(); r=json.loads((a.capture/'result.json').read_text())
assert r['position']==0 and r['input_id']==0 and len(r['metrics'])==105
for row in r['metrics']:
    n=row['boundary']; step=row['step']
    c=a.capture/f'c.{step:02}.{n}.bin'; t=a.capture/f'qat.{step:02}.{n}.bin'
    cv=np.fromfile(c,np.float32); tv=np.fromfile(t,np.float32)
    assert cv.shape==tv.shape==((128,) if n in ('k_proj','v_proj') else (512,))
    d=np.abs(cv.astype(np.float64)-tv.astype(np.float64)); ix=np.flatnonzero(d)
    assert float(d.max())==row['max_abs'] and float(d.mean())==row['mean_abs']
    assert len(ix)==row['unequal'] and (int(ix[0]) if len(ix) else None)==row['first_unequal_index']
    if a.control:
        for path in (c,t): assert path.read_bytes()==(a.control/path.name).read_bytes()
for i in range(2):
    logits=np.fromfile(a.capture/f'runtime.{i}.logits',np.float32)
    q=np.fromfile(a.capture/f'runtime.{i}.q6',np.int32)
    assert zlib.crc32(logits.astype('>f4').tobytes())==[0x9e56d48b,0x671f6a47][i]
    assert zlib.crc32(q.astype('>i4').tobytes())==[0xc4913c6f,0x4e1bd27b][i]
assert (a.capture/'c.00.attn_gamma.bin').read_bytes()==(a.capture/'qat.00.attn_gamma.bin').read_bytes()
assert np.fromfile(a.capture/'c.00.route_id.bin',np.float32).tolist()==r['initial_routes_and_gamma']['ids']
for threshold,expected in [('0','attn_norm'),('1e-06','q_proj'),('1e-05','q_proj')]:
    first=next(m for m in r['metrics'] if m['max_abs']>float(threshold))
    assert first['boundary']==expected==r['thresholds'][threshold]['boundary']
for name,key in [('trace_first.py','driver_sha256'),('trace_capture.c','capture_sha256'),('t75_probe.c','probe_sha256')]:
    assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==r[key]
print('PASS: 105 trace metrics, thresholds, initial routes/gamma, C anchors and pinned source' + ('; prior traces identical' if a.control else ''))
