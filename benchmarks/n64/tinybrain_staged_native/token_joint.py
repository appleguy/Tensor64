"""Small coupled search on the distinct six-image link, never used as a grant."""
from dataclasses import replace
from itertools import islice
import json,sys
from pathlib import Path
from token_program import LINK,lp,js,Symbols
from token_v6 import Token,hv,h,hz,Access,tiled
from codesign.tick_e2e.joint_precision import choose


def run(timed,lane):
    link=Symbols(LINK)
    t=Token(timed,lane,link)
    windows,pages=lp.layout()
    raw,end=t.nm['q4s_raw']
    t.homes+=(h.Home('q4s_raw',raw,end-raw,(raw,)),)
    text={x.split()[-1]:int(x.split()[0],16) for x in link.text.splitlines()
          if len(x.split()) in (3,4) and 'tb_pk_' in x}
    for p in pages:
        a=text[p.backing]
        assert text['tb_pk_'+p.name+'_end']==a+p.size
        if p.name!='q4':
            t.homes+=(h.Home(p.backing,a,p.size,(a,),kind='code'),)
    score=json.loads((timed/'fixed-slots/JOINT-STRIP-SCORE.json').read_text())
    quotes=js.profiles(*(next(iter(score[x]['captures'].values()))['result'] for x in ('baseline','strip')))
    stages=[]
    # The two orderings cover exactly the same linked allocations. No gaps
    # inside this enclosing interval can be chosen by the layout table.
    both=(min(l for l,_ in t.layout),max(r for _,r in t.layout))
    layouts=(('primary',t.layout),('secondary',t.layout[::-1]))
    for s in islice(t.matrices_and_head(),len(t.doc['attention'][0])):
        role=s.wave.requests[0].band.role
        width=t.doc['attention'][0][role]['cols']
        n=len(s.wave.requests)
        programs=[]
        for name in ('stock','strip'):
            image='q8' if role=='v' else 'q4s' if name=='strip' else 'q4'
            lp.dmem(image,width)
            p=h.Program(name,windows,pages,((image,),)*n,drains=((n,'low'),))
            # The aggregate includes halted loads. Neutralize exactly the load
            # charge that select adds at the first request of each cold epoch.
            target=[s.wave.model.event_prices[r.consumers[0]].value if role=='v'
                    else quotes[name][2,role,width].estimate(1) for r in s.wave.requests]
            for visit in h.page_actions(p):
                target[visit['request']]-=visit['ticks']
            assert min(target)>0
            programs.append(replace(p,compute=tuple(target)))
        def trace(w,p,d,role=role,stock=s.precision.trace):
            if role!='v' and d['program']=='stock':
                yield from stock(w,p,d)
                return
            yield from tiled(t.nm,t.shapes,t.out[role])(w,p,d)
            for visit,z in zip(d['visits'],p.transfers,strict=True):
                use=p.witness[z.consumers[0]]
                image=visit['id']
                if visit['load']:
                    yield Access(use.start,use.start+1,'SP',text['tb_pk_'+image+'_start'],lp.IMAGES[image][0])
                    if image=='q4s':
                        yield Access(use.start+1,use.start+2,'SP',t.nm['q4_constants'][0],lp.CONSTANTS[image])
                if image=='q4s':
                    tiles=t.shapes['q4']['tiles']
                    size=(end-raw)//tiles
                    assert size*tiles==end-raw
                    # Approximate within-call positions. No byte counts inferred
                    # from a wall clock. The unchanged reduction reads each raw tile.
                    for j in range(tiles):
                        e=use.start+(use.end-use.start)*(j+1)//tiles
                        a=raw+size*j
                        yield Access(e-3,e-2,'SP',a,size)
                        yield Access(e-2,e-1,'invalidate',a,size)
                        yield Access(e-1,e,'R',a,size)
                        yield Access(e-1,e,'I',t.nm['reduce'][0],4)
        stages.append(replace(s,programs=tuple(programs),prepaid=False,precision=replace(s.precision,
                       trace=trace,envelopes=(both,both),layouts=layouts)))
    orders=[(flag,)*len(stages) for flag in (False,True)]
    result=hz.select_horizon(stages,orders=orders,limit=8)
    rows=result.audit['rows']
    assert len(rows)==8 and not result.audit['truncated'] and not result.state.pending
    cases={}
    for key,extra in [('base',{}),('banks',{'PI_SP_conflict':64,'CPU_PI_conflict':32}),
                      ('port',{'PI_SP_overlap':2,'CPU_PI_overlap':1})]:
        prices={**t.spec.prices,**extra}
        n,status=choose(rows,prices,t.spec.seconds)
        row=rows[n]
        print(key,n,status,row['program'],row['label'],row['early'],row['wall'])
        cases[key]=[n,status,prices]
    assert cases['base'][0]!=cases['port'][0]
    rival=rows[cases['port'][0]]
    other=hz.select_horizon(tuple(replace(s,precision=replace(s.precision,prices=cases['port'][2]))
                                  for s in stages),orders=orders,limit=8)
    assert other.audit['index']==cases['port'][0]
    assert result.waves[0][2]['actions']!=other.waves[0][2]['actions']
    result_doc=dict(rows=rows,cases=cases,layout=t.layout,link=LINK,
                    selected=[d['actions'] for _,_,d in result.waves],
                    stressed=[d['actions'] for _,_,d in other.waves])
    hv.put(lane/'token_joint.json',json.dumps(result_doc,separators=(',',':')))

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
