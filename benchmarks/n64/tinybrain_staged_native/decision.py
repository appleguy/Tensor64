"""Compare complete Tick witnesses. Only the expert-free solve selects deployment."""
from dataclasses import replace
import json,sys,time
from pathlib import Path
from decision_remote import remote
from token_complete import Complete,Symbols,LINK,hz,hv
from token_inputs import TokenInputs
from token_mixed import price,calibrated,tiled


def dense(s):
    return not s.fixed_home and not s.wave.ring and s.wave.requests[0].band.role in ('q','k','v','o','head')


def search(steps,reference):
    from codesign.tick_e2e import imem_paging
    imem_paging._DEFAULT_MODEL=reference
    start=time.monotonic()
    # Rolling SD lookahead can remain enabled with a single PI landing.
    dense_modes=(True,False) if len(steps[0].precision.layouts[0][1])>1 else (False,)
    orders=tuple(tuple(enabled if dense(s) else s.allow_early for s in steps)
                 for enabled in dense_modes)
    count=len(steps[0].precision.layouts)*len(orders)
    result=hz.select_horizon(steps,orders=orders,limit=count,continuous=True)
    rows=result.audit['rows']
    assert len(rows)==count and not result.audit['truncated']
    assert not result.state.pending and not result.state.session
    summary=[]
    for (w,p,d),s in zip(result.waves,steps,strict=True):
        addr={x.id:x.address for x in p.reservations}
        packets=[(x.band.lba,addr[x.cart],addr[x.ram],x.band.pi_bytes,x.band.valid_bytes,x.band.row)
                 for x in p.transfers]
        summary.append(dict(role=w.requests[0].band.role,packets=packets,actions=d['actions'],
                       visits=d['visits'],wall=p.result.makespan,after=sum(f.duration for f in s.after)))
    return dict(audit=result.audit,summary=summary,seconds=time.monotonic()-start)


def bind(t,s,clocks):
    if not clocks or s.fixed_home:
        return t.program_step(s)
    b=s.wave.requests[0].band
    if dense(s):
        s=replace(s,precision=replace(s.precision,trace=tiled(t.nm,t.shapes,t.out[b.role])))
    group=None if dense(s) else t.doc['expert_layers'][b.layer]['group']
    s=t.program_step(replace(s,wave=price(s.wave,group,clocks)))
    program,=s.programs
    uses=tuple(tuple("q4s" if x=="q4" else x for x in row) for row in program.uses)
    return replace(s,programs=(replace(program,uses=uses),))


def run(timed,lane,out,link=LINK,*,inputs=None,strip=None,all_offsets=False):
    inp=inputs if inputs is not None else TokenInputs.deployed(timed,lane,offsets=(0,0x700))
    if all_offsets:
        inp=replace(inp,offsets=None)
    t=Complete(timed,lane,Symbols(link),inputs=inp)
    if strip is None:
        strip='q4s' in t.back
    clocks=calibrated(timed)[1] if strip else {}
    steps=tuple(bind(t,s,clocks) for s in t.compose_all())
    if sum(len(s.wave.requests) for s in steps if dense(s)) != sum(map(len,t.matrices))+len(hv.v.desc.head_packets(t.doc)):
        raise ValueError("incomplete attention or head coverage")
    print(len(steps),t.spec.layouts,sum(map(dense,steps)),flush=True)
    from codesign.tick_e2e import imem_paging
    doc=remote(search,steps,imem_paging.default_model())
    with out.open('x') as f:
        json.dump(doc,f,separators=(',',':'))
    print(doc['seconds'],doc['audit']['status'],[(x['label'],x['delta'],x['wall']) for x in doc['audit']['rows']])

if __name__=='__main__':
    args=sys.argv[4:]
    all_offsets='--all-offsets' in args
    if all_offsets:
        args.remove('--all-offsets')
    run(*map(Path,sys.argv[1:4]),*args,all_offsets=all_offsets)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
