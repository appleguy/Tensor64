#!/usr/bin/env python3
"""Verify every packed15 row against its full source tables; no device access."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('bank',type=Path)
a=p.parse_args()
meta=json.loads(a.bank.with_name(a.bank.name+'.json').read_text())
if (meta['rows_per_sector'],meta['slot_stride'],meta['row_bytes'],meta['sector_bytes']) != (15,34,34,512):
    raise ValueError('expected packed15')
if len(meta['tables']) != 8: raise ValueError('expected all eight full tables')
h=hashlib.sha256()
with a.bank.open('rb') as packed:
    for j,t in enumerate(meta['tables']):
        if t['table'] != j or t['order'] != 2+j//4 or t['head'] != j%4:
            raise ValueError('bad table order')
        if packed.tell() != (t['start_lba']-meta['start_lba'])*512:
            raise ValueError('table offset mismatch')
        source=Path(t['source']); sh=hashlib.sha256(); n=t['rows']; done=0
        with source.open('rb') as rows:
            for first in range(0,t['sectors'],2048):
                ns=min(2048,t['sectors']-first); blob=packed.read(ns*512)
                if len(blob)!=ns*512: raise ValueError('truncated bank')
                h.update(blob); sector=np.frombuffer(blob,dtype=np.uint8).reshape(ns,512)
                if np.any(sector[:,510:]): raise ValueError('nonzero sector padding')
                count=min(ns*15,n-done); raw=rows.read(count*34); sh.update(raw)
                if len(raw)!=count*34: raise ValueError('truncated source')
                src=np.frombuffer(raw,dtype=np.uint8).reshape(count,34)
                slots=sector[:,:510].reshape(ns*15,34)
                if not np.array_equal(slots[:count],src) or np.any(slots[count:]):
                    raise ValueError(f'packed/source mismatch table {j} row >= {done}')
                done+=count
            if rows.read(1) or done!=n or sh.hexdigest()!=t['source_sha256']:
                raise ValueError('source length/hash mismatch')
    if packed.read(1) or h.hexdigest()!=meta['sha256']:
        raise ValueError('bank length/hash mismatch')
print(f"PASS: {sum(t['rows'] for t in meta['tables'])} full rows, all eight tables and sector padding; SHA {h.hexdigest()}")
