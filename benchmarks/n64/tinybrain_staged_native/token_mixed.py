"""Emit route-independent decode action profiles against a single six-image link.

The C caller binds actual admission, slot identity and live receipts. Prompt
paths are unchanged. The caller supplies the two linked destinations at runtime.
"""
from dataclasses import replace
from pathlib import Path
import json,sys
from token_replay import Replay,Symbols,hv,v,hz,tiled,Access
from token_program import lp,js
from codesign.tick_e2e import joint_guest as j, joint_homes as h
from joint_imem_v8 import verify_symbols
from joint_precision_v8 import warm_rows
import ring_pi_v8


def calibrated(timed):
    doc=json.loads((timed/'fixed-slots/JOINT-STRIP-SCORE.json').read_text())
    measured=js.profiles(*(next(iter(doc[k]['captures'].values()))['result'] for k in ('baseline','strip')))
    mask=(1<<len(lp.Q4_ROLES))-1
    if js.price_linked_decode(measured,2,mask)['unpriced_roles']:
        raise ValueError('changed implementation load pattern')
    return mask,{role:measured['strip'][2,role,js.ROLES[role][0]].estimate(1) for role in lp.Q4_ROLES}


def price(w,group,clocks):
    costs=dict(w.model.event_prices)
    for r in w.requests:
        role=r.band.role
        if role=='down' and group=='Q4':
            role='down_q4'
        if role in clocks:
            key,=r.consumers
            costs[key]=replace(costs[key],value=clocks[role],source='TB4S decode project-call mean (excludes prepare and batch drain)')
    return replace(w,model=replace(w.model,event_prices=costs))


def pair(w,template='',name=''):
    selected,base,_=j.plan(w,refine=False)
    serial=base if w.ring else j.matched_serial(w,selected)
    arms={}
    clocks={}
    for label,p in [('control',serial),('selected',selected)]:
        view=w if label=='selected' else replace(w,eligible=frozenset())
        rows=[list(x) for x in j.emit(view,p)]
        if w.ring:
            cut=next(i for i,x in enumerate(w.requests) if x.band.role=='down')
            early=ring_pi_v8.check(rows,len(w.requests),label,2,cut)
        else:
            warm_rows(rows,template,name)
            edges={(n,op):i for i,(n,op,_,_) in enumerate(rows)}
            early=sum(edges[n,'PI_ISSUE']<edges[n-1,'USE'] for n in range(1,len(w.requests)))
        assert label!='control' or early==0
        replay=replace(view.model,graph=p.graph,event_prices=p.event_prices,
                       bindings=p.bindings).replay(witness=p.witness)
        assert replay['makespan_ticks']==p.result.makespan
        arms[label]=rows
        clocks[label]=dict(early=early,ticks=p.result.makespan)
    assert sorted(arms['control'])==sorted(arms['selected'])
    return arms,clocks


def shape(group):
    return tuple((r['role'],r['row'],group['roles'][r['role']]['valid_bytes'],
                  group['roles'][r['role']]['padded_bytes']) for r in group['packets'])


def profiles(t,clocks):
    # Use acknowledged examples to calibrate each deployed shape. The selection
    # key excludes layer rank, hit masks, token positions and expert identities.
    tables={}
    info={}
    for i,slots in enumerate(t.fixed):
        g=t.doc['expert_layers'][i]
        key=shape(g)
        if key in tables:
            continue
        example=next(((e,b) for e,b in v.batches(t.layers[i][2]) if e in slots),None)
        if example is None:
            continue
        e,requests=example
        gu,down=hv.expert_waves(t.layers,t.doc,slots[e],v.grant(t.layout),i,e,
                                ack=hv.receipt(t.doc,requests,slots[e]))
        group=g['group']
        bypass=t.rolling(i,requests)
        if any(a<y and x<b for x,y in bypass.grants['cart'].windows
               for _,a,b in t.fixed_grants):
            raise ValueError('rolling page overlaps fixed residency')
        row={'group':group}
        prices={}
        for k,w,tag in [('bypass',bypass,''),('gate',gu,'gate'),('down',down,'down_'+group.lower())]:
            row[k],prices[k]=pair(price(w,group,clocks),t.resident,'jg_'+tag+'_resident_early')
        tables[key]=row
        info[group]=prices
    return [tables[shape(g)] for g in t.doc['expert_layers']],info


def dense(t,clocks,mask,backings,output):
    windows,pages=lp.layout()
    steps=[]
    for s in t.matrices_and_head():
        w=price(s.wave,None,clocks)
        role=w.requests[0].band.role
        count=len(w.requests)
        seq=tuple(sequence for _,sequence in lp._requests(((role,count),),mask))
        drains=((count,'low'),)+(((0,'upper'),) if role=='head' else ())
        program=h.Program('linked',windows,pages,seq,drains=drains)
        def trace(w,p,d,base=tiled(t.nm,t.shapes,t.out[role])):
            yield from base(w,p,d)
            for visit in d['visits']:
                if not visit['load']:
                    continue
                page=visit['id']
                addr,end,_=backings[page]
                begin=p.witness[p.transfers[visit['request']].consumers[0]].start
                yield Access(begin,begin+1,'SP',int(addr,16),int(end,16)-int(addr,16))
                if page in lp.CONSTANTS:
                    k='q4_constants' if page=='q4s' else 'q6_constants'
                    yield Access(begin+1,begin+2,'SP',t.nm[k][0],lp.CONSTANTS[page])
        steps.append(replace(s,wave=w,programs=(program,),prepaid=True,precision=replace(s.precision,trace=trace)))
    result=hz.select_horizon(steps,orders=((False,)*len(steps),(True,)*len(steps)),limit=2)
    t.lane=output.parent
    t.export(steps,result,output.stem)


def run(timed,lane,link,output,policy_only=False):
    if output.suffix!='.json':
        raise ValueError('use a .json output')
    symbols=Symbols(link)
    t=Replay(timed,lane,symbols)
    addresses=verify_symbols(symbols.text)
    if any(lo<int(z,16) and int(a,16)<hi for a,z,_ in addresses.values() for lo,hi in t.layout):
        raise ValueError('executable aliases packet landing')
    mask,clocks=calibrated(timed)
    layers,prices=profiles(t,clocks)
    doc=dict(schema='tick-mixed-issue-v1',image=t.doc['image'],linked=link,
             layout=t.layout,q4s_mask=mask,layers=layers,prices=prices)
    hv.put(output,json.dumps(doc,separators=(',',':')))
    print(output,prices,flush=True)
    if not policy_only:
        dense(t,clocks,mask,addresses,output)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),'--policy-only' in sys.argv)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
