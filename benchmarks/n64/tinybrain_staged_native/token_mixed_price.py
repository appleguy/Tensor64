"""Sensitivity of a frozen deployment choice. Does not emit any guest tables."""
from dataclasses import replace
from pathlib import Path
import json,sys
from collections import Counter
from token_mixed import Replay, Symbols, price, calibrated, j, v, hv
from ring_pi_compare import metrics


def service(r,poll):
    return (r['wait']-r['posted']*poll)/r['bytes']


def terms(w,rate,control,*,by_role=None):
    ring=replace(w.ring,setup=round(control['setup']/control['sessions']),
                 shutdown=round(control['close']/control['sessions']))
    post=round(control['publish']/control['posted'])
    def change(r):
        k='down' if r.band.role=='down' else 'gate'
        n=round((by_role[k] if by_role else rate)*r.band.sd_bytes)
        return replace(r,sd=replace(r.sd,value=n))
    return replace(w,requests=tuple(map(change,w.requests)),ring=ring,
                   setup={k:replace(q,value=post) for k,q in w.setup.items()})


def compare(w):
    best,base,_=j.plan(w,refine=False)
    full=j.candidate(w,frozenset(),{},{},True)
    data={key:metrics(w,p) for key,p in [('serial',base),('early',full),('best',best)]}
    assert sorted(j.emit(w,base))==sorted(j.emit(w,full))==sorted(j.emit(w,best))
    data['early_minus_serial']=data['early']['wall']-data['serial']['wall']
    data['best_minus_serial']=data['best']['wall']-data['serial']['wall']
    return data


def evaluate(t,policy):
    actual=json.loads((t.timed/'fixed-slots/JOINT-RING-SCORE.json').read_text())
    assert actual['matched']
    def measured(arm):
        cap,=actual[arm]['captures'].values()
        return cap['result']['phases']
    one=measured('baseline')
    four=measured('rolling')
    mask,clocks=calibrated(t.timed)
    assert policy['q4s_mask']==mask and policy['layout']==list(map(list,t.layout))
    shapes={}
    counts=Counter()
    for i,group in enumerate(t.doc['expert_layers']):
        for e,requests in v.batches(t.layers[i][2]):
            if e not in t.fixed[i]:
                counts[group['group']]+=1
                if group['group'] not in shapes:
                    shapes[group['group']]=t.rolling(i,requests)
    poll,=set(w.ring.poll for w in shapes.values())
    rates={str(i):service(x['ring'],poll) for i,x in enumerate(one[1:],1)}
    assert sum(len(w.requests)*counts[tag] for tag,w in shapes.items())==four[2]['ring']['posted']
    weights=Counter()
    for tag,w in shapes.items():
        for r in w.requests:
            weights['down' if r.band.role=='down' else 'gate']+=counts[tag]*r.band.sd_bytes
    assert sum(weights.values())==one[2]['ring']['bytes']
    calls=Counter()
    for tag,w in shapes.items():
        for r in w.requests:
            calls['down' if r.band.role=='down' else 'gate']+=counts[tag]
    by_role={k:(one[2]['operators'][k]['sd']-calls[k]*poll)/n for k,n in weights.items()}
    for phase in (one[2],four[2]):
        assert sum(phase['operators'][k]['sd'] for k in weights)==phase['ring']['wait']
    q4=price(shapes['Q4'],'Q4',clocks)
    cases={}
    def quote(key,rate,control,by_role=None):
        w=terms(q4,rate,control,by_role=by_role)
        result=compare(w)
        cases[key]=dict(price=rate if not by_role else by_role,post=next(iter(w.setup.values())).value,**result)
        print(key,round(rate,6),result['early_minus_serial'],result['best_minus_serial'],result['best']['edges'])
        return result
    for key,rate in rates.items():
        quote('single_'+key,rate,one[1]['ring'])
    assert cases['single_1']['best']['wall']==policy['prices']['Q4']['bypass']['selected']['ticks']
    quote('four_prompt_control',rates['1'],four[1]['ring'])
    quote('four_decode_control',rates['2'],four[2]['ring'])
    quote('one_by_role_four_control',rates['2'],four[2]['ring'],by_role)
    for p in (98,95,90,105):
        quote(f'sensitivity_{p}',rates['1']*p/100,one[1]['ring'])
    # Reproduce the earlier one-landing four-credit control using its own
    # implementation and the aggregate first-decode compute and PI envelopes.
    # This is an accounting comparison only. Never use post-USE residual
    # wait per byte as pre-USE service.
    modeled=0
    scenarios=(1.92,1.93,2.15,2.20,2.25,2.30,2.35)
    residuals={r:0 for r in scenarios}
    for tag,w in shapes.items():
        w=terms(w,rates['2'],four[2]['ring'],by_role=by_role)
        op=four[2]['operators']
        req=[]
        event_prices={}
        for r in w.requests:
            row=op['down' if r.band.role=='down' else 'gate']
            pi=round(row['pi']*r.band.pi_bytes/(row['sectors']*t.doc['sector_bytes']))
            use=round((row['wall']-row['reader'])/row['reads'])
            req.append(replace(r,pi=replace(r.pi,value=pi)))
            u,=r.consumers
            event_prices[u]=replace(w.model.event_prices[u],value=use)
        ram=replace(w.grants['rdram'],windows=w.grants['rdram'].windows[:1])
        base=replace(w,ring=replace(w.ring,split_pi=False),grants={**w.grants,'rdram':ram},
                     eligible=frozenset(r.id for r in req[1:]),requests=tuple(req),
                     model=replace(w.model,event_prices=event_prices))
        plan=j.candidate(base,frozenset(),{},{},True)
        info=metrics(base,plan)
        assert info['depth']==4
        modeled+=info['wait']*counts[tag]
        for rate in scenarios:
            trial=terms(base,rate,four[2]['ring'])
            p=j.candidate(trial,frozenset(),{},{},True)
            residuals[rate]+=metrics(trial,p)['wait']*counts[tag]
    for rate in scenarios:
        cost=compare(terms(q4,rate,one[1]['ring']))
        print('scenario, first decode exposed wait, TBIE early-control and selected edges',
              rate,residuals[rate],cost['early_minus_serial'],cost['best']['edges'])
    print('four measured/model exposed wait',four[2]['ring']['wait'],modeled)
    return dict(single_credit_service=rates,nominal_poll=poll,phase2_counts=counts,
                role_bytes=weights,phase2_role_proxy=by_role,scenarios=cases,
                physical_four_wait=four[2]['ring']['wait'],modeled_four_wait=modeled,
                physical_one_wait=one[2]['ring']['wait'])


if __name__=='__main__':
    timed,lane=map(Path,sys.argv[1:3])
    policy=json.loads((lane/'token_mixed.json').read_text())
    out=evaluate(Replay(timed,lane,Symbols(policy['linked'])),policy)
    hv.put(lane/'token_mixed_price.json',json.dumps(out,indent=2))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
