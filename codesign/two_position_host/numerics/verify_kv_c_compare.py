#!/usr/bin/env python3
"""Recheck source/capture pins, route-history guard, and per-position metrics."""
import json
from pathlib import Path
import numpy as np
from kv_c_compare import first_mismatch,sha
HERE=Path(__file__).resolve().parent

def main():
    r=json.loads((HERE/'kv_c_compare_result.json').read_text());out=Path(r['private_output'])
    for path,digest in r['sources_sha256'].items():
        if sha(path)!=digest:raise ValueError('source changed: '+path)
    prior=json.loads((HERE/'later_attention_result.json').read_text())
    for path,digest in prior['source_hashes'].items():
        if sha(path)!=digest:raise ValueError('upstream source changed: '+path)
    for name,digest in r['artifacts_sha256'].items():
        if sha(out/name)!=digest:raise ValueError('capture changed: '+name)
    c_ids=[];cr=[];ca=[]
    for i in range(8):
        pair=np.fromfile(out/f'c.history.{i}',np.uint32)
        if pair.shape!=(2,) or pair[0]!=i:raise ValueError('C history')
        c_ids.append(int(pair[1]));cr.append(np.fromfile(out/f'c.routes.{i}',np.uint8));ca.append(np.fromfile(out/f'c.attention.{i}',np.float32))
    routes={'c':np.stack(cr)}
    for name in ('ordinary','identity','enabled'):routes[name]=np.fromfile(out/(name+'.routes'),np.int64).reshape(8,10)
    mismatch=first_mismatch(r['prompt_prefix_ids'],c_ids,routes)
    if mismatch!=r['route_history_mismatch'] or c_ids!=r['c_tokens']:raise ValueError('route/history mismatch')
    ordinary=np.fromfile(out/'ordinary.attention',np.float32).reshape(8,512)
    identity=np.fromfile(out/'identity.attention',np.float32).reshape(8,512)
    enabled=np.fromfile(out/'enabled.attention',np.float32).reshape(8,512)
    if not np.array_equal(ordinary,identity) or sha(out/'ordinary.logits')!=sha(out/'identity.logits') or not np.array_equal(routes['ordinary'],routes['identity']):raise ValueError('identity')
    stop=8 if mismatch is None else mismatch['position']
    if len(r['compared_positions'])!=stop:raise ValueError('invalid compared range')
    def metrics(x,y):
        d=np.abs(x.astype(np.float64)-y.astype(np.float64));return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'unequal':int(np.count_nonzero(d))}
    for pos,row in enumerate(r['compared_positions']):
        base=metrics(ca[pos],ordinary[pos]);new=metrics(ca[pos],enabled[pos])
        if row!={'position':pos,'input_id':c_ids[pos],'route_ids':routes['c'][pos].tolist(),'ordinary':base,'kv_only':new,'mean_abs_delta':new['mean_abs']-base['mean_abs'],'max_abs_delta':new['max_abs']-base['max_abs']}:raise ValueError('metric mismatch')
    print(json.dumps({'verified_positions':stop,'first_mismatch':mismatch}))
if __name__=='__main__':main()
