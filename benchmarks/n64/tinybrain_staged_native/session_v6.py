"""Replay the linked warm V6 prefix under both LIST controller capabilities."""
import json,sys
from dataclasses import replace
from pathlib import Path
from codesign.tick_e2e import joint_session as js, joint_horizon as hz
from token_complete import Complete,Symbols
from token_mixed import price,calibrated,tiled
from token_session import compile_pair


def admitted(timed,lane,path,layers=2):
    doc=json.loads(path.read_text())
    policy=compile_pair(lane,path)
    assert policy==json.loads((lane/'token_session.json').read_text())
    mask,clocks=calibrated(timed)
    assert mask==doc['q4s_mask']
    t=Complete(timed,lane,Symbols(doc['linked']))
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
        steps.append(replace(step,programs=(replace(program,uses=uses),)))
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
    return steps,life,doc


def execute(timed,lane,path):
    steps,life,doc=admitted(timed,lane,path)
    def solve(choices):
        return hz.select_horizon(steps,orders=(tuple(s.allow_early for s in steps),),
                      continuous=True,limit=len(choices),lifetimes=choices)
    control=solve((None,))
    active=solve((life,))
    policy=compile_pair(lane,path)
    assert policy['control']==js.permissions(control) and policy['selected']==js.permissions(active)
    assert not active.state.pending and not active.state.session
    dense=iter(json.loads(path.with_name(path.stem+'_waves.json').read_text())['waves'])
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
    assert sum(e.shutdown for e in drains)==life.ring.shutdown
    assert drains[-1].posted==sum(n for _,_,n in ident)
    assert sum(e.kind=='singleton' for e in drains)==sum(bool(s.fixed_home) for s in steps)
    assert any(e.guards for e in drains)
    print('linked',doc['linked'],'stages',len(steps),'PI bytes',sum(n for _,n,_ in ident))
    print('session',life.ring.setup,life.ring.shutdown,'ticks',control.state.elapsed,active.state.elapsed,
          'sessions',sum(bool(w.ring and w.ring.close) for w,_,_ in control.waves),1)
    print('drains',[(e.kind,e.first,e.posted,len(e.guards)) for e in drains])
    print('headers',len(active.waves),'pending',active.state.pending,'watchdog',sum(len(e.renew) for e in drains))


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
