"""Freeze a layout and all known dense orders without consulting routed demand."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
from decision_remote import remote
from token_complete import Complete,LINK,Symbols,hz,hv
from token_v6 import Token,tiled
from token_mixed import profiles,calibrated,price
from token_inputs import DEFAULT_BINDING, decision_inputs, decision_options
from codesign.tick_e2e import imem_paging


def select(steps,nm,model,timing=None):
    imem_paging._DEFAULT_MODEL=model
    orders=tuple((b,)*len(steps) for b in (True,False))
    if len(steps[0].precision.layouts[0][1])==1:
        orders=orders[1:]
    n=len(steps[0].precision.layouts)*len(orders)
    if timing is not None:
        timing=dict(timing,issues=(timing['early'],)*len(steps))
    result=hz.select_horizon(steps,orders=orders,limit=n,timing=timing)
    assert len(result.audit['rows'])==n and not result.audit['truncated']
    return Token.export(SimpleNamespace(nm=nm),steps,result,'decision',write=False)


def run(timed,lane,out,link=LINK,strip=False,*,check=False,inputs=None,all_offsets=None,
        binding=DEFAULT_BINDING,sensitivity_only=False):
    inp=decision_inputs(timed,lane,inputs,binding,all_offsets,strip=='single')
    t=Complete(timed,lane,Symbols(link),inputs=inp)
    mask,clocks=calibrated(timed) if strip else (0,{})
    steps=[]
    for s in t.matrices_and_head():
        if strip:
            role=s.wave.requests[0].band.role
            s=replace(s,wave=price(s.wave,None,clocks),
                      precision=replace(s.precision,trace=tiled(t.nm,t.shapes,t.out[role])))
        s=t.program_step(s)
        if strip:
            program,=s.programs
            uses=tuple(tuple("q4s" if x=="q4" else x for x in row) for row in program.uses)
            s=replace(s,programs=(replace(program,uses=uses),))
        steps.append(s)
    timing=inp.timing(t.spec.layouts,sensitivity_only=sensitivity_only)
    docs=remote(select,tuple(steps),t.nm,imem_paging.default_model(),timing)
    layout=tuple(map(tuple,docs['decision_waves']['layout']))
    assert layout in [windows for _,windows in t.spec.layouts]
    t.layout=layout
    layers,prices=profiles(t,clocks)
    docs['decision']=dict(schema='tick-mixed-issue-v1',layout=layout,layers=layers,
                   linked=link,image=t.doc['image'],prices=prices,q4s_mask=mask)
    for key,doc in docs.items():
        doc['memory']=inp.memory(layout)
        target=out.with_name(out.stem+key[len('decision'):]+'.json')
        if check:
            if json.loads(target.read_text()) != json.loads(json.dumps(doc)):
                raise ValueError(f'export differs from {target}')
        else:
            hv.put(target,json.dumps(doc,separators=(',',':')))
    print(out,layout,docs['decision_waves']['audit']['index'],prices)

if __name__=='__main__':
    parser=decision_options()
    parser.add_argument('strip',nargs='?',default=False)
    parser.add_argument('--check',action='store_true')
    run(**vars(parser.parse_args()))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
