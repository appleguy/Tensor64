"""Freeze a layout and all known dense orders without consulting routed demand."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
from decision_remote import remote
from token_complete import Complete,LINK,Symbols,hz,hv
from token_v6 import Token,tiled
from token_mixed import profiles,calibrated,price
from token_inputs import DEFAULT_BINDING, decision_inputs, decision_options
from codesign.tick_e2e import imem_paging


def issue_profiles(steps, costs):
    """Offer exact small profiles and bounded coordinated alternatives at scale."""
    keys = []
    for step in steps:
        band = step.wave.requests[0].band
        keys.append("head" if band.role == "head" else f"{band.role}{band.layer}")
    if not isinstance(costs,dict) or costs.keys()-set(keys):
        raise ValueError("exposed issue costs refer to an unknown matrix")
    priced = tuple(i for i,key in enumerate(keys) if key in costs)
    prices = []
    for key in keys:
        row = costs.get(key,{"serial":0,"early":0})
        if (not isinstance(row,dict) or row.keys()!={"serial","early"} or
                any(type(v) is not int or v<0 for v in row.values())):
            raise ValueError("matrix needs nonnegative exposed serial and early ticks")
        prices.append((row["serial"],row["early"]))
    orders = dict.fromkeys(((True,)*len(steps),(False,)*len(steps)))

    def add(base, choices):
        profile = [base]*len(steps)
        for index,early in zip(priced,choices,strict=True):
            profile[index]=early
        orders[tuple(profile)] = None

    exhaustive = len(priced)<=3
    for base in (True,False):
        if exhaustive:
            for choices in product((base,not base),repeat=len(priced)):
                add(base,choices)
            continue
        preferred = tuple(prices[i][1]<prices[i][0] if prices[i][0]!=prices[i][1] else base
                          for i in priced)
        add(base,preferred)
        # Test one head flip and the largest-priced divergence as coordinated
        # alternatives. This keeps the 49-matrix request at eight offers or fewer.
        head = next((j for j,i in enumerate(priced) if keys[i]=="head"),None)
        swing = max(range(len(priced)),key=lambda j: abs(prices[priced[j]][0]-prices[priced[j]][1]))
        for j in dict.fromkeys((head,swing)):
            if j is not None:
                add(base,preferred[:j]+(not preferred[j],)+preferred[j+1:])
    return tuple(orders),tuple(prices),exhaustive


def select(steps,nm,model,timing=None,*,prefix=None,return_boundary=False,capture=False):
    """Local continuation takes a closed winning boundary, never another layout.

    Remote production currently exports one representative decision as JSON.
    Continuations retain cumulative metrics but emit decision-relative waves.
    """
    imem_paging._DEFAULT_MODEL=model
    orders=tuple((b,)*len(steps) for b in (True,False))
    single=len(steps[0].precision.layouts[0][1])==1
    costs = (timing or {}).get("exposed_issue_ticks", {})
    if not isinstance(costs,dict):
        raise ValueError("exposed issue costs must be keyed by matrix")
    prices = ()
    if costs:
        orders,prices,exhaustive=issue_profiles(steps,costs)
    if single:
        orders=((False,)*len(steps),)
    layouts=steps[0].precision.layouts
    if prefix is not None:
        layouts=[row for row in layouts if tuple(row[1])==prefix.layout]
        if len(layouts)!=1 or prefix.pending or prefix.session:
            raise ValueError("dense continuation requires the same closed layout")
    n=len(layouts)*len(orders)
    if timing is not None:
        timing=dict(timing,issues=(timing['early'] and not single,)*len(steps))
    result=hz.select_horizon(steps,prefix=prefix,orders=orders,limit=n,timing=timing,issue_costs=prices,
                             share_dense=True)
    if len(result.audit["rows"])!=n or result.audit["truncated"]:
        raise ValueError("incomplete dense issue search")
    docs=Token.export(SimpleNamespace(nm=nm),steps,result,'decision',write=False,
                      prefix_ticks=prefix.elapsed if prefix else 0)
    if prices:
        docs["decision_waves"]["audit"]["issue_profile_search"] = {
            "offered": len(orders), "fully_enumerated": exhaustive,
        }
        for wave in docs["decision_waves"]["waves"]:
            wave["active_landings"]=1+max(ram for _,op,_,ram in wave["actions"] if op=="USE")
    if capture:
        from token_v6 import capture_dense
        if prefix is not None:
            raise ValueError("fixed-winner replay requires a standalone dense selection")
        docs["_dense_capture"] = capture_dense(result)
    return (docs,result.state) if return_boundary else docs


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
