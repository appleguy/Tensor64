#!/usr/bin/env python3
"""Compare C and isolated float GEMV on one captured input and exported weights."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import torch
import torch.nn.functional as F
import query_reference as q

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capture',type=Path,required=True); p.add_argument('--trace',type=Path,required=True)
p.add_argument('--weights',type=Path,required=True)
a=p.parse_args()
r=json.loads((a.capture/'result.json').read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
if sha(a.weights)!=r['weights_full_sha256'] or sha(a.trace/'c.00.attn_norm.bin')!=r['normalized_input_sha256']: raise ValueError('input pin')
blob=a.weights.read_bytes()
def section(i):
    off,n=struct.unpack_from('>II',blob,16+8*i); return blob[off:off+n]
w,s=q.decode_query(section(0),section(1))
# Exact Q15 dequantization by group; this is a one-vector float control.
wfloat=w.astype(np.float32)*np.repeat(np.repeat(s,8,axis=0),64,axis=1).astype(np.float32)/np.float32(32768)
x=np.fromfile(a.trace/'c.00.attn_norm.bin',np.float32)
c=np.fromfile(a.capture/'c.out',np.float32)
torch.set_num_threads(4)
with torch.inference_mode(): floating=F.linear(torch.from_numpy(x.copy()),torch.from_numpy(wfloat)).numpy()
d=np.abs(c.astype(np.float64)-floating.astype(np.float64))
result={'scope':'one-vector PyTorch float GEMV of exported dequantized INT4/Q15 weights on the C normalized input',
        'max_abs':float(d.max()),'mean_abs':float(d.mean()),'unequal':int(np.count_nonzero(d)),
        'max_index':int(d.argmax()),'c_at_max':float(c[d.argmax()]),'float_at_max':float(floating[d.argmax()]),
        'capture_result_sha256':sha(a.capture/'result.json'),'source_sha256':sha(Path(__file__)),
        'limitations':'one-vector float GEMV is a control, not the original full-batch QAT query result'}
out=a.capture/'float-control.json'
with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
print(json.dumps(result))
