#!/usr/bin/env python3
"""Verify source-pinned prefix captures, independent T75 ranking and metrics."""
import json
from pathlib import Path
import numpy as np
from kv_prefix_t75 import sha,sampler_winner,compare_selections
from kv_c_compare import first_mismatch
HERE=Path(__file__).resolve().parent

def main():
    r=json.loads((HERE/'kv_prefix_t75_result.json').read_text());out=Path(r['private_output'])
    for path,digest in r['sources_sha256'].items():
        if sha(path)!=digest:raise ValueError('source changed '+path)
    prior=json.loads((HERE/'later_attention_result.json').read_text())
    for path,digest in prior['source_hashes'].items():
        if sha(path)!=digest:raise ValueError('upstream source changed '+path)
    for name,digest in r['artifacts_sha256'].items():
        if sha(out/name)!=digest:raise ValueError('artifact changed '+name)
    ids=r['prompt_prefix_ids'];cids=[];cr=[]
    for pos in range(8):
        pair=np.fromfile(out/f'c.history.{pos}',np.uint32)
        if pair.shape!=(2,) or pair[0]!=pos:raise ValueError('position')
        cids.append(int(pair[1]));cr.append(np.fromfile(out/f'c.routes.{pos}',np.uint8))
    routes={'c':np.stack(cr)}
    for name in ('ordinary','identity','enabled'):routes[name]=np.fromfile(out/(name+'.routes'),np.int64).reshape(8,10)
    mismatch=first_mismatch(ids,cids,routes)
    if mismatch!=r['route_history_mismatch'] or cids!=r['c_tokens']:raise ValueError('history/route mismatch')
    for suffix in ('hidden_input','qat_logits','routes'):
        if sha(out/('ordinary.'+suffix))!=sha(out/('identity.'+suffix)):raise ValueError('identity mismatch')
    if mismatch is not None:
        if r['metrics'] is not None or r['selections'] is not None:raise ValueError('comparison after route divergence')
        print(json.dumps({'route_history_mismatch':mismatch}));return
    def read(prefix):
        def get(ext,dtype,count):
            x=np.fromfile(out/(prefix+'.'+ext),dtype)
            if x.size!=count:raise ValueError('capture geometry')
            return x
        return {ext:get(ext,dtype,n) for ext,dtype,n in [('hidden',np.float32,512),('q6',np.int32,16384),('logits',np.float32,16384),('seen',np.uint8,2048),('winner',np.uint32,1)]}
    host=read('runtime.prefix');control=read('c_control');ordinary=read('ordinary');identity=read('identity');enabled=read('enabled')
    for key in host:
        if not np.array_equal(host[key],control[key]) or not np.array_equal(ordinary[key],identity[key]):raise ValueError('head identity '+key)
    selections={}
    for name,data in [('host_c',host),('c_identity',control),('ordinary_hybrid',ordinary),('identity_hybrid',identity),('kv_only_hybrid',enabled)]:
        winner=sampler_winner(data['q6'],data['seen'],ids)
        if winner!=int(data['winner'][0]):raise ValueError('T75 selection mismatch')
        selections[name]=winner
    selections['first_divergence']=compare_selections(selections)
    if selections!=r['selections']:raise ValueError('selection receipt mismatch')
    bl=np.fromfile(out/'ordinary.qat_logits',np.float32).reshape(1,8,16384)[0,-1];el=np.fromfile(out/'enabled.qat_logits',np.float32).reshape(1,8,16384)[0,-1]
    oh=np.fromfile(out/'ordinary.hidden_input',np.float32);eh=np.fromfile(out/'enabled.hidden_input',np.float32)
    def stats(x,y):
        d=np.abs(x.astype(np.float64)-y.astype(np.float64));return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'unequal':int(np.count_nonzero(d))}
    metrics={'ordinary_qat_float_logits_vs_c':stats(bl,host['logits']),'kv_only_qat_float_logits_vs_c':stats(el,host['logits']),
        'ordinary_c_head_logits_vs_c':stats(ordinary['logits'],host['logits']),'kv_only_c_head_logits_vs_c':stats(enabled['logits'],host['logits']),
        'ordinary_hidden_vs_c':stats(oh,host['hidden']),'kv_only_hidden_vs_c':stats(eh,host['hidden']),
        'ordinary_c_head_q6_vs_c':stats(ordinary['q6'],host['q6']),'kv_only_c_head_q6_vs_c':stats(enabled['q6'],host['q6'])}
    if metrics!=r['metrics']:raise ValueError('metric receipt mismatch')
    print(json.dumps({'route_history_mismatch':mismatch,'selections':selections,'metrics_verified':len(metrics)}))
if __name__=='__main__':main()
