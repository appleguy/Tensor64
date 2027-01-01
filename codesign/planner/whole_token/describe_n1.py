#!/usr/bin/env python3
"""describe_n1.py OUT: the recorded N1 token (456.3 ms on the console) as a plan description for plan.py. One stage per vector-chip launch. Everything lives in the cartridge.
Order, loads and release rules: the build's own event log. Durations: the console's own (planner/timing.py). RSP = time the CPU waited for the chip, CPU = its own work, so the two take turns as built.
A load may start after the launch at which the build had queued it and freed its place. Loads are cut at 66,048 bytes as the build cuts them. No number here is fitted to the token time.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
import json,sys; sys.path.insert(0,'/Volumes/sNVM/workspaces/Tensor64/repo/codesign/planner'); import timing as T
ops,needs,ticks,setup=T.program(); C=T.calibration(); CH=T.speed.CHUNK
L=[dict(phase='other',rsp=0.,cpu=0.,items=[])]; size={}; ready={}; pending=[]; used=[None]
class M(T.speed.Machine):
    def until(s,t,why):
        if t>s.now and why not in('load','spin_load','read'): L[-1]['rsp']+=(t-s.now)*1e3
        super().until(t,why); note(s)
    def wait_item(s,n,why):
        for i in sorted(size):
            if i<n and not size[i][1]: size[i][1]=True; pending.append(i)
        super().wait_item(n,why)
    def launch(s,kind):
        super().launch(kind)
        if kind==T.speed.PAIR:                                                              # a pair started by the poll: its two loads were already in
            n=needs[used[0][0]][used[0][1]]; used[0][1]+=1
            for i in sorted(size):
                if i<n and not size[i][1]: size[i][1]=True; pending.append(i)
        # Attribute launch-led stages. The untraced plain receipt only has a total.
        phase = 'expert' if kind == T.speed.PAIR else 'dense' if kind == T.speed.W8 else 'other'
        L.append(dict(phase=phase,rsp=0.,cpu=0.,items=pending[:])); pending.clear()
def note(m):
    for i,v in size.items():
        if i not in ready and v[2]<=m.freed and v[3]<=m.tick: ready[i]=len(L)-1
m=M(C['dur'],C['blk'],C['mbs'],C['per'],C['cpu'],C['gap'])
class Ops(list):                                                                            # watches the program as the build's own replay walks it
    def __iter__(s):
        t=0.
        for o in list.__iter__(s):
            if o[0]=='put': size[o[1]]=[o[2],False,o[3],o[4]]; ready.pop(o[1],None)
            if o[0]=='cut':
                for i in [i for i in size if i>=o[1] and not size[i][1]]: size.pop(i); ready.pop(i,None)
            if o[0]=='pairfirst': used[0]=[0 if used[0] is None else used[0][0]+1,0]
            if o[0]=='work': L[-1]['cpu']+=o[1]*m.cpu*1e3
            yield o; note(m)
T.speed.replay(Ops(ops),needs,ticks,setup,m)
S=[]; late=0
for k,x in enumerate(L):
    bl=[]
    for i in x['items']:
        n=size[i][0]; g=ready.get(i,0); late+=g>=k
        while n>0: z=min(n,CH); bl.append(dict(name=f'load {i}.{len(bl)}',bytes=z,rsp=0.,cpu=0.,home='cart',**({'known_after':f'launch {min(g,k)-1}'} if min(g,k)>0 else {}))); n-=z
    if not bl: S.append(dict(op=f'launch {k}',phase=x['phase'],pre_cpu=x['cpu'],pre_rsp=x['rsp'],blocks=[])); continue
    bl[-1]['rsp']=x['rsp']; bl[-1]['cpu']=x['cpu']; S.append(dict(op=f'launch {k}',phase=x['phase'],pre_cpu=0.,pre_rsp=0.,blocks=bl))
B=[b for s in S for b in s['blocks']]
json.dump(dict(sd_clock_mhz=100,model='N1, recorded token at position 55',measured_ms=456.3,bus_MBps=C['mbs'],bus_start_us=C['per']+C['gap'],stages=S,ram_fixed=[dict(name='all but the 82 places',bytes=8388608-82*41312)],cart_fixed=[]),open(sys.argv[1],'w'),indent=0)
print(len(S),'stages',len(B),'blocks; MB over the bus',round(sum(b['bytes'] for b in B if b['home']=='cart')/1e6,2),'(replay moved',round(m.moved/1e6,2),') RSP',round(sum(b['rsp'] for b in B)/1e3,1),'CPU',round(sum(b['cpu'] for b in B)/1e3,1),'replay',round(m.now,1),'stalls',{k:round(v,1) for k,v in m.stall.items()},'freed late',late)
