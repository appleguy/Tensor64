#!/usr/bin/env python3
"""Check private query capture provenance and byte equality of each boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('capture',type=Path); p.add_argument('trace',type=Path)
a=p.parse_args(); r=json.loads((a.capture/'result.json').read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
for name,key in [('compare_query.py','driver_sha256'),('query_reference.py','reference_sha256'),('query_kernel_probe.c','probe_sha256')]:
    assert sha(Path(__file__).parent/name)==r[key]
assert sha(a.trace/'result.json')==r['trace_receipt_sha256']
assert sha(a.trace/'c.00.attn_in.bin')==r['norm_input_sha256']
assert sha(a.trace/'c.00.attn_norm.bin')==r['normalized_input_sha256']
for name in ('act','sums','scale','q6','out'):
    assert (a.capture/('c.'+name)).read_bytes()==(a.capture/('reference.'+name)).read_bytes()
for name,trace in [('rms','c.00.attn_norm.bin'),('out','c.00.q_proj.bin'),('gamma','c.00.attn_gamma.bin')]:
    assert (a.capture/('c.'+name)).read_bytes()==(a.trace/trace).read_bytes()
assert (a.capture/'torch.rms').read_bytes()==(a.trace/'qat.00.attn_norm.bin').read_bytes()
c=np.fromfile(a.capture/'c.rms',np.float32); t=np.fromfile(a.capture/'torch.rms',np.float32)
d=np.abs(c.astype(np.float64)-t.astype(np.float64)); metric=r['comparison']['rms_c_vs_torch_same_input_gamma']
assert int(np.count_nonzero(d))==metric['unequal'] and float(d.max())==metric['max_abs'] and float(d.mean())==metric['mean_abs']
print('PASS: receipt pins, five exact C/reference byte comparisons, trace controls, RMS metrics')
