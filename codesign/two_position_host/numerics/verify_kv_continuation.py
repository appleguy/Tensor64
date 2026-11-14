#!/usr/bin/env python3
"""Recheck pinned continuation, each path's history, sampler and stop."""
import json
from pathlib import Path
import numpy as np
from kv_continuation import sha,sampler_winner
from kv_c_compare import first_mismatch
HERE=Path(__file__).resolve().parent

def main():
    r=json.loads((HERE/'kv_continuation_result.json').read_text());out=Path(r['private_output']);ids=r['prompt_prefix_ids']
    for path,digest in r['sources_sha256'].items():
        if sha(path)!=digest:raise ValueError('source changed '+path)
    for path,digest in json.loads((HERE/'later_attention_result.json').read_text())['source_hashes'].items():
        if sha(path)!=digest:raise ValueError('upstream source changed '+path)
    for name,digest in r['artifacts_sha256'].items():
        if sha(out/name)!=digest:raise ValueError('artifact changed '+name)
    def read(prefix):
        def get(ext,dtype,n):
            x=np.fromfile(out/(prefix+'.'+ext),dtype)
            if x.size!=n:raise ValueError('geometry '+prefix+'.'+ext)
            return x
        return {ext:get(ext,dtype,n) for ext,dtype,n in [('hidden',np.float32,512),('q6',np.int32,16384),('logits',np.float32,16384),('seen',np.uint8,2048),('winner',np.uint32,1)]}
    def stats(x,y):
        d=np.abs(x.astype(np.float64)-y.astype(np.float64));return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'unequal':int(np.count_nonzero(d))}
    history={name:[] for name in ('c','ordinary','identity','enabled')};stop=r['stop']
    for step,row in enumerate(r['steps']):
        if row['step']!=step or row['histories_before']!=history:raise ValueError('history receipt')
        n=len(ids)+step;cids=[];routes={'c':[]}
        for pos in range(n):
            pair=np.fromfile(out/f'c.history.{pos}',np.uint32)
            if pair.shape!=(2,) or pair[0]!=pos:raise ValueError('position capture')
            cids.append(int(pair[1]));routes['c'].append(np.fromfile(out/f'c.routes.{pos}',np.uint8))
        routes['c']=np.stack(routes['c'])
        for name in ('ordinary','identity','enabled'):routes[name]=np.fromfile(out/f'{name}.{step}.routes',np.int64).reshape(n,10)
        if first_mismatch(ids+history['c'],cids,routes) is not None:raise ValueError('route/history mismatch before compared step')
        data={name:read(f'{name}.{step}') for name in ('ordinary','identity','enabled','c_control')};data['c']=read(f'runtime.{step}')
        for name in ('ordinary','identity','enabled','c_control'):
            hname='c' if name=='c_control' else name
            expected=bytes([len(history[hname])])+b''.join(int(x).to_bytes(2,'big') for x in history[hname])
            if (out/f'{name}.{step}.history').read_bytes()!=expected:raise ValueError('head history bytes '+name)
        for key in data['c']:
            if not np.array_equal(data['c'][key],data['c_control'][key]) or not np.array_equal(data['ordinary'][key],data['identity'][key]):raise ValueError('head identity '+key)
        for ext in ('hidden_input','qat_logits','routes'):
            if sha(out/f'ordinary.{step}.{ext}')!=sha(out/f'identity.{step}.{ext}'):raise ValueError('checkpoint identity '+ext)
        selections={}
        for name,d in data.items():
            hname='c' if name=='c_control' else name;selected=sampler_winner(d['q6'],d['seen'],ids+history[hname])
            if selected!=int(d['winner'][0]):raise ValueError('integer selection')
            selections[name]=selected
        if selections!=row['selections']:raise ValueError('selected token receipt')
        metrics={}
        for name in ('ordinary','enabled'):
            h=np.fromfile(out/f'{name}.{step}.hidden_input',np.float32)
            logits=np.fromfile(out/f'{name}.{step}.qat_logits',np.float32).reshape(1,n,16384)[0,-1]
            metrics[name]={'qat_logits':stats(logits,data['c']['logits']),'c_head_logits':stats(data[name]['logits'],data['c']['logits']),'hidden':stats(h,data['c']['hidden']),'q6':stats(data[name]['q6'],data['c']['q6'])}
        if metrics!=row['metrics']:raise ValueError('metrics')
        divergence=next((name for name in ('ordinary','identity','enabled') if selections[name]!=selections['c']),None)
        if divergence!=row['divergent_path']:raise ValueError('selection divergence')
        if divergence:
            if step!=len(r['steps'])-1 or stop!={'kind':'selected_token','step':step,'path':divergence,'c':selections['c'],'other':selections[divergence]}:raise ValueError('not stopped on selection')
        elif step<2 and (step<len(r['steps'])-1 or (stop and stop['kind']=='route_or_history')):
            for name in history:history[name].append(selections[name])
    if stop and stop['kind']=='route_or_history':
        step=stop['step'];n=len(ids)+step;cids=[];routes={'c':[]}
        if step!=len(r['steps']):raise ValueError('stop position')
        for pos in range(n):
            pair=np.fromfile(out/f'c.history.{pos}',np.uint32)
            if pair.shape!=(2,) or pair[0]!=pos:raise ValueError('stop C position')
            cids.append(int(pair[1]));routes['c'].append(np.fromfile(out/f'c.routes.{pos}',np.uint8))
        routes['c']=np.stack(routes['c'])
        for name in ('ordinary','identity','enabled'):routes[name]=np.fromfile(out/f'{name}.{step}.routes',np.int64).reshape(n,10)
        if first_mismatch(ids+history['c'],cids,routes)!=stop['detail']:raise ValueError('route stop mismatch')
        if (out/f'ordinary.{step}.q6').exists():raise ValueError('head after route divergence')
    elif stop is None and len(r['steps'])!=3:raise ValueError('incomplete bound')
    if history!=r['histories_at_stop']:raise ValueError('final history')
    print(json.dumps({'verified_steps':len(r['steps']),'stop':stop,'histories':history}))
if __name__=='__main__':main()
