#!/usr/bin/env python3
"""Verify the pinned bounded checkpoint receipt and private float32 outputs."""
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    r=json.loads((HERE/'kv_only_checkpoint_result.json').read_text())
    output=Path(r['private_output'])
    for path,digest in r['sources_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('source changed: '+path)
    if sha(HERE/'quant_ablation_probe.c')!=r['c_probe_sha256']:raise ValueError('C probe changed')
    if sha(HERE/'later_attention_result.json')!=r['prior_receipt_sha256']:raise ValueError('prior receipt changed')
    for path,digest in r['c_source_hashes'].items():
        if sha(Path(path))!=digest:raise ValueError('C source changed: '+path)
    for name,digest in r['outputs_sha256'].items():
        if sha(output/(name+'.bin'))!=digest:raise ValueError('output changed: '+name)
    arrays={n:np.fromfile(output/(n+'.bin'),np.float32).reshape(r['shape']) for n in ('baseline','identity','enabled','after')}
    if not np.array_equal(arrays['baseline'],arrays['identity']) or not np.array_equal(arrays['baseline'],arrays['after']):raise ValueError('identity/default mismatch')
    d=np.abs(arrays['baseline'].astype(np.float64)-arrays['enabled'].astype(np.float64));idx=int(d.argmax())
    actual={'unequal':int(np.count_nonzero(d)),'max_abs':float(d.flat[idx]),'mean_abs':float(d.mean()),'max_flat_index':idx}
    if actual!=r['enabled_vs_default']:raise ValueError('metric mismatch')
    print(json.dumps(actual,sort_keys=True))
if __name__=='__main__':main()
