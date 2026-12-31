#!/usr/bin/env python3
"""compare.py V6.json N1.json MACHINE.json: the planner's replay of two recorded console tokens, each with the settings its build used, against the measured time. Fails beyond 3%.
Also breaks a good plan on purpose, twice, and expects homes.check to refuse it.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
import json,os,sys,importlib; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,os.path.dirname(H)]; import homes
from prices import PHASES, phase_errors
from v6_phases import phase, elapsed_ms
v6,n1,machine=sys.argv[1:4]; bad=0
events = sys.argv[4] if len(sys.argv) == 5 else None
# slots, blocks a card read, card pages, RDRAM rule, CPU beside the RSP. V6: 8 landings, reads of up to 4 blocks. N1: its 82 places of 41,312 bytes hold 51 of its longest loads.
for path,a in ((v6,(8,4,6,'first',0)),(n1,(51,1,1,'first',0))):
    sys.argv=['plan.py',path,machine]; sys.modules.pop('plan',None); p=importlib.import_module('plan')
    measured = p.D.get('measured_phase_ms')
    if path == v6:
        for stage in p.S:
            stage.setdefault('phase', phase(stage['op']))
        if events:
            from pathlib import Path
            sys.path.insert(0, str(Path(H).parents[2] / 'benchmarks/n64/tinybrain_staged_native'))
            import queue_events
            header, data = queue_events.decode(Path(events).read_text(errors='replace'))
            if abs(data[-1][0] / header['hz'] * 1000 - p.D['measured_ms']) > .1:
                raise ValueError('V6 phase trace and timing description are from different tokens')
            measured = elapsed_ms(data,header['hz'])
    _,r,hm,tr,rd,ra,ca,far,uses=p.run(a,True); m=p.D['measured_ms']; off=(r[0]/m-1)*100; bad+=abs(off)>3
    print(f"{p.D['model']}: planned {r[0]}, measured {m:.1f}, {off:+.1f}%; {r[1]}")
    print(f"  prices: {p.PRICE.profile} ({p.PRICE.source})")
    if measured:
        predicted = {k:r[1][k+'_ms'] for k in PHASES}
        errors = phase_errors(predicted,measured)
        for k,v in errors.items():
            if v is not None:
                print(f"  {k:6} {predicted[k]:.2f} / {measured[k]:.2f} / {v:+.2f} ms (plan / console / error)")
    else:
        print('  no comparable console phase partition')
    mem=dict(ram=[(*p.RAM,'')],cart=[(*c,'') for c in p.CART]); ok=lambda:homes.check(dict(memory=mem,homes=hm,uses=uses,transfers=tr,reads=rd))
    for what,pick,by in (('a transfer on top of the one before',lambda k,t:k==5,30.),('a transfer before its choice was known',lambda k,t:uses[t['use']]['gate_time']>0 and t['start']-uses[t['use']]['gate_time']<200,250.)):
        t=next((t for k,t in enumerate(tr) if pick(k,t)),None)
        if t is None: print('  not tried:',what); continue
        s=t['start']; t['start']-=by; b=ok(); t['start']=s; hit=[x for x in b if 'gate' in x] if 'choice' in what else b; bad+=not hit; print('  refused' if hit else '  NOT REFUSED',what,hit[:1])
    assert not ok()
sys.exit(bool(bad))
