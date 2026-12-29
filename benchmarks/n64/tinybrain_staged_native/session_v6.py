"""Replay the linked warm V6 prefix under both LIST controller capabilities."""
import json,sys
from dataclasses import replace
from pathlib import Path
from codesign.tick_e2e import joint_session as js, joint_horizon as hz
from token_complete import Complete,Symbols
from token_mixed import price,calibrated,tiled
from token_session import compile_pair,validate_mixed
from token_inputs import TokenInputs


def admitted(timed,lane,path,layers=2):
    doc,width=validate_mixed(lane,path)
    mask,clocks=calibrated(timed)
    assert mask==doc['q4s_mask']
    link=Symbols(doc['linked'])
    from precision_v6 import link as symbols
    nm=symbols(link)
    count=len(doc['layout'])
    offset=doc['layout'][1][0]-nm['jp_landing_arena'][0] if count==2 else 0
    inputs=TokenInputs.deployed(timed,lane,offsets=(offset,),landing_count=count)
    t=Complete(timed,lane,link,inputs=inputs)
    assert t.layout==tuple(map(tuple,doc['layout']))
    steps=[]
    for s in t.compose_all():
        w=s.wave
        b=w.requests[0].band
        if b.role=='attention_norm' and b.layer==layers:
            break
        if not s.fixed_home:
            group=doc['layers'][b.layer]['group']
            w=price(w,group,clocks)
            if b.role in ('q','k','o'):
                s=replace(s,precision=replace(s.precision,trace=tiled(t.nm,t.shapes,t.out[b.role])))
        step=t.program_step(replace(s,wave=w))
        program,=step.programs
        uses=tuple(tuple("q4s" if k=="q4" else k for k in row) for row in program.uses)
        steps.append(replace(step,programs=(replace(program,uses=uses),),
                             allow_early=step.allow_early and (count==2 or bool(w.ring))))
    roll=next(s.wave for s in steps if s.wave.ring)
    # TBRW setup + shutdown per session. Preserve all Tick queue, PI and USE prices.
    ring=t.score['ring']
    r=replace(roll.ring,setup=round(ring['setup']/ring['sessions']),
              shutdown=round(ring['close']/ring['sessions']))
    steps=tuple(replace(s,wave=replace(s.wave,ring=r)) if s.wave.ring else s for s in steps)
    scratch,=steps[0].wave.grants['cart'].windows
    # Model a bounded interval between mode checks. Hardware loss always retains.
    clock=46_875_000
    life=js.Lifetime(r,roll.grants['cart'],scratch,4*clock,(1<<30)*clock//100_000_000)
    return steps,life,doc,width


def compare(steps,life,doc,width,matrices,model):
    from codesign.tick_e2e import imem_paging
    imem_paging._DEFAULT_MODEL=model
    def solve(choices):
        return hz.select_horizon(steps,orders=(tuple(s.allow_early for s in steps),),
                      continuous=True,limit=len(choices),lifetimes=choices)
    control=solve((None,))
    active=solve((None,life))
    policy=compile_pair(doc['image'],width,control,active)
    assert not active.state.pending and not active.state.session
    dense=iter(matrices)
    ident=[]
    for step,(w,p,d),(u,q,e) in zip(steps,active.waves,control.waves,strict=True):
        assert d['actions']==e['actions'] and p.traffic==q.traffic
        assert [(r.id,r.address,r.size) for r in p.reservations]==[(r.id,r.address,r.size) for r in q.reservations]
        b=w.requests[0].band
        if w.ring or b.role in ('gate','down'):
            role='bypass' if w.ring else b.role
            assert list(map(list,d['actions']))==doc['layers'][b.layer][role]['selected']
        elif not step.fixed_home:
            matrix=next(dense)
            assert (matrix['role'],matrix['layer'])==(b.role,b.layer)
            assert matrix['actions']==list(map(list,d['actions']))
        ident.append((b.role,p.traffic.pi_bytes,p.traffic.sd_calls))
    drains=active.state.drains
    if drains:
        assert sum(e.shutdown for e in drains)==life.ring.shutdown
        assert drains[-1].posted==sum(n for _,_,n in ident)
        assert sum(e.kind=='singleton' for e in drains)==sum(bool(s.fixed_home) for s in steps)
        assert any(e.guards for e in drains)
    return policy,dict(stages=len(steps),pi_bytes=sum(n for _,n,_ in ident),
                       walls=[r['wall'] for r in active.audit['rows']],
                       selected=active.audit['index'],drains=len(drains),
                       posted=drains[-1].posted if drains else 0,
                       watchdog=sum(len(e.renew) for e in drains))


def execute(timed,lane,path,*,singleton_delta=0):
    from decision_remote import remote
    from codesign.tick_e2e import imem_paging
    steps,life,doc,width=admitted(timed,lane,path)
    matrices=json.loads(path.with_name(path.stem+'_waves.json').read_text())['waves']
    policy,summary=remote(compare,steps,replace(life,singleton_delta=singleton_delta),
                          doc,width,matrices,imem_paging.default_model())
    print(doc['linked'],summary,policy['selected'])
    return policy


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
