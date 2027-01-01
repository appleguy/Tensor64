#!/usr/bin/env python3
"""describe_v6.py LOG OUT: one recorded V6 token as a plan description: every block in the order the console used it, with its own RSP and CPU time, its real home, and what had to be known before it could be fetched.
RSP and CPU time of a block: its BLOCK event. CPU work between two blocks goes to the first of them, less the time the CPU waited for the bus. Guessed experts: blocks queued before the router finished.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
import json,sys,collections; sys.path.insert(0,'/Volumes/sNVM/workspaces/Tensor64/repo/benchmarks/n64/tinybrain_staged_native'); import queue_events as q
from v6_phases import phase, elapsed_ms
h,E=q.decode(open(sys.argv[1],errors='replace').read()); m=1/46.875; F=[(t*m,n,v) for t,n,v in E]
app=[(t,v) for t,n,v in F if n=='PI_APPEND']; routed=[t for t,n,_ in F if n=='ROUTED']
S=[dict(op='0 start',phase='dense',pre_cpu=0.,pre_rsp=0.,blocks=[])]; start=[0.]; k=0; last=0.; idle=0.; wait=None; src=None; chosen=None; layer=0; cur=None
def cpu(x):
    s=S[-1]
    if s['blocks']: s['blocks'][-1]['cpu']+=x
    else: s['pre_cpu']+=x
def stage(name,t):
    global last,idle
    cpu(max(0.,t-last-idle)); last=t; idle=0.; S.append(dict(op=f'{len(S)} {name}',phase=phase(name),pre_cpu=0.,pre_rsp=0.,blocks=[])); start.append(t)
    if chosen and name in('op 5','op 6','op 7','chosen'): S[-1]['known_after']=chosen
for t,n,v in F:
    if n=='WAIT': wait=t
    if n in('TAKE','RESIDENT'):
        if wait is not None: idle+=t-wait; wait=None
        if n=='TAKE': src=('t',k); k+=1
        else: src=('r',None)
    if n=='OP' and v[0]!=cur:
        if v[0]==3: chosen=None; layer+=1
        cur=v[0]; stage(f'op {cur}',t)
    if n=='ROUTED': chosen=S[-1]['op']; stage('chosen',t)
    if n=='BLOCK':
        a=t-v[0]*m; cpu(max(0.,a-last-idle)); b=dict(name=f'block {sum(len(s["blocks"]) for s in S)}',rsp=v[2]*m,cpu=(v[0]-v[2])*m)
        if src and src[0]=='t':
            at,x=app[src[1]]; b.update(bytes=x[0],home='card' if x[1] else 'cart')
            r=max((y for y in routed if y<=t),default=None)
            if chosen and at<r:                                                            # queued before the choice: known from the stage in which it was queued
                j=max(i for i,s in enumerate(start) if s<=at); b['known_after']=S[max(0,j-1)]['op']; b['guess']=True
        else: b.update(bytes={3:28672,9:65536}.get(cur,16),home='ram')                          # attention bands, output packets
        S[-1]['blocks'].append(b); last=t; idle=0.
cpu(max(0.,F[-1][0]-last-idle))
B=[b for s in S for b in s['blocks']]; c=collections.Counter(b['home'] for b in B)
kept=sum(b['bytes'] for b in B if b['home']=='ram'); fixed=8376304-8*65536-kept             # layouts/first-8x42: bytes in use, less its 8 landings and the blocks above
json.dump(dict(sd_clock_mhz=100,model='V6 top-d, recorded console token',measured_ms=F[-1][0]/1e3,measured_phase_ms=elapsed_ms(E,h['hz']),stages=S,ram_fixed=[dict(name='program, heap, stack, blocks this token does not read',bytes=fixed)],cart_fixed=[]),open(sys.argv[2],'w'),indent=0)
print(len(S),'stages',len(B),'blocks',dict(c),'guessed',sum('guess' in b for b in B),'MB from card',round(sum(b['bytes'] for b in B if b['home']=='card')/1e6,1),'over the bus',round(sum(b['bytes'] for b in B if b['home']!='ram')/1e6,1),'RSP',round(sum(b['rsp'] for b in B)/1e3),'CPU',round((sum(b['cpu'] for b in B)+sum(s['pre_cpu'] for s in S))/1e3),'measured',round(F[-1][0]/1e3,1))
