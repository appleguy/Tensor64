#!/usr/bin/env python3
"""Independently validate a completed private two-step capture and T75 ranks."""
import argparse
import json
import struct
import zlib
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('capture',type=Path)
p.add_argument('prompt',type=Path)
a=p.parse_args()
r=json.loads((a.capture/'result.json').read_text())
raw=a.prompt.read_bytes()
assert raw[:8]==b'T64PRM01' and struct.unpack('>III',raw[8:20])==(1,1,128) and len(raw)==276
ids=list(struct.unpack('>128H',raw[20:])); history=[]
assert len(r['steps'])==2
for i,row in enumerate(r['steps']):
    seen=set(ids+history); expected=np.zeros(2048,dtype=np.uint8)
    for t in seen: expected[t>>3] |= 1<<(t&7)
    for who in ('runtime','trainer'):
        prefix=a.capture/f'{who}.{i}'
        s=np.fromfile(str(prefix)+'.seen',np.uint8)
        q=np.fromfile(str(prefix)+'.q6',np.int32)
        assert q.shape==(16384,) and np.array_equal(s,expected)
        q64=q.astype(np.int64); factors=np.full(16384,130,dtype=np.int64)
        ix=np.fromiter(seen,dtype=np.int64); factors[ix]=np.where(q64[ix]>0,100,169)
        assert int((q64*factors).argmax())==row['runtime_t75' if who=='runtime' else 'hybrid_t75']
    q=np.fromfile(a.capture/f'runtime.{i}.q6',np.int32)
    logits=np.fromfile(a.capture/f'runtime.{i}.logits',np.float32)
    assert zlib.crc32(logits.astype('>f4').tobytes())==[0x9e56d48b,0x671f6a47][i]
    assert zlib.crc32(q.astype('>i4').tobytes())==[0xc4913c6f,0x4e1bd27b][i]
    assert row['runtime_t75']==row['hybrid_t75']==[468,1416][i]
    assert row['history']==history
    history.append(row['runtime_t75'])
print('PASS: full seen sets, independent signed-int64 T75 rankings, sequence, and C CRCs')
