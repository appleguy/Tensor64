#!/usr/bin/env python3
"""Verify source pins and retained checkpoint-control evidence."""
import argparse,json
from pathlib import Path
import numpy as np
from quant_ablation import sha
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint','architecture','export','build','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();receipt=HERE/'existing_kv_checkpoint_result.json'
    if (a.out/'result.json').read_bytes()!=receipt.read_bytes():raise ValueError('receipt mismatch')
    r=json.loads(receipt.read_text());pins=json.loads((HERE/'existing_kv_sources.json').read_text())
    for path,digest in {**pins['files'],**r['sources_sha256']}.items():
        if sha(Path(path))!=digest:raise ValueError('source pin '+path)
    for path,key in [(a.checkpoint,'checkpoint_sha256'),(a.architecture,'architecture_sha256'),(a.export/'manifest.json','export_manifest_sha256'),(a.build/'oracle/prompts.bin','prompt_sha256'),(HERE/'later_attention_result.json','prior_receipt_sha256')]:
        if sha(path)!=r[key]:raise ValueError('input pin '+str(path))
    data={}
    for name,digest in r['outputs_sha256'].items():
        path=a.out/(name+'.bin')
        if sha(path)!=digest:raise ValueError('output '+name)
        x=np.fromfile(path,np.float32)
        if x.size!=np.prod(r['shape']) or not np.isfinite(x).all():raise ValueError('shape '+name)
        data[name]=x
    if not np.array_equal(data['baseline'],data['after']):raise ValueError('default restored')
    d=np.abs(data['baseline'].astype(np.float64)-data['enabled'].astype(np.float64));i=int(d.argmax())
    if {'unequal':int(np.count_nonzero(d)),'max_abs':float(d[i]),'mean_abs':float(d.mean()),'max_flat_index':i}!=r['enabled_vs_default']:raise ValueError('metric')
    print('PASS: source/input/output pins, default restoration and checkpoint-control metric')
if __name__=='__main__':main()
