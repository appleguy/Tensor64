#!/usr/bin/env python3
"""plan.py DESCRIPTION.json MACHINE.json [OUT]: floor table, layout, byte map and read order for one whole token of any model. No model names or sizes in here.
Three tokens run back to back, so the card and the bus work on the next token while this one ends; the third token's length counts. Every scored plan passes homes.check.
Choices searched: transfer slots in RDRAM, blocks a card read, card pages, which blocks stay in RDRAM, which sit on the card, and whether CPU work runs beside the next RSP job.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
import json,sys,os,itertools; sys.path.insert(0,'/Volumes/sNVM/workspaces/Tensor64/repo/codesign/planner'); import homes
from concurrent.futures import ProcessPoolExecutor
D=json.load(open(sys.argv[1])); MC=json.load(open(sys.argv[2])); sd={**MC['sd'],**MC['sd']['clocks']['100']}; RATE=D.get('bus_MBps',MC.get('bus_MBps',49.75)); STEP=D.get('bus_start_us',MC['pi']['min_start_us'])   # a recorded build may carry its own measured bus price
RAM=(0x80000400,0x80800000); CART=[tuple(w) for w in D.get('cart_windows',[(0x10100000,0x12000000),(0x12020000,0x13FE0000)])]; T=3; SEC=512
S=D['stages']; B=[dict(b,stage=k) for k,s in enumerate(S) for b in s['blocks']]; N=len(B); up=lambda z,a:-(-z//a)*a; SLOT=up(max(b['bytes'] for b in B),16)
bus=lambda z:STEP+z/RATE; card=lambda z,j=True:sd['fixed_us']+(sd['jump_us'] if j else 0)+z/sd['rate_MBps']
ramfix=sum(up(x['bytes'],16) for x in D['ram_fixed']); cartfix=sum(up(x['bytes'],SEC) for x in D['cart_fixed'])
def spread(ids,k):
    ids=list(ids); return [ids[int((j+.5)*len(ids)/k)] for j in range(k)] if k else []
HOMES=D.get('homes'); SCALE={}                                                           # homes chosen before (runs.py): {'ram': [names], 'cart': {name: address}, 'landing': bytes, 'pages': [window]}; the rest of the pool is on the card. SCALE: card time by stage, to ask what a stage's reads are worth
POOL={p['name']:p for p in D.get('pool',[])}                                            # every block of the model with its mean uses a token; a stage block names its entry in `pool`
def shelve(slots,join,pages,where):
    """homes for the whole pool from sizes and use rates alone, so the token being scored cannot steer them. Always-used blocks: RDRAM by the rule, else cartridge. Others: most used first (listed order breaks ties), cartridge, then card"""
    room=RAM[1]-RAM[0]-ramfix-slots*SLOT-4096; pagez=join*up(SLOT,SEC); free=sum(b-a for a,b in CART)-cartfix-pages*pagez-SEC*8-SLOT; h={}
    if room<0: return None
    always=[p for p in POOL.values() if p['uses']>=1]; order={'first':always,'last stage':always[::-1],'spread':spread(always,max(1,min(len(always),int(room//max(p['bytes'] for p in always)))))+always}[where]
    for p in order:
        if p['name'] not in h and up(p['bytes'],16)+8<=room: h[p['name']]='ram'; room-=up(p['bytes'],16)+8
    for p in always:
        if p['name'] not in h: h[p['name']]='cart'; free-=up(p['bytes'],SEC)
    if free<0: return None
    for p in sorted((p for p in POOL.values() if p['uses']<1),key=lambda p:-p['uses']):
        z=up(p['bytes'],SEC); h[p['name']]='cart' if z<=free else 'card'; free-=z if z<=free else 0
    return h,pagez
def place(slots,join,pages,where):
    if HOMES:
        ram=set(HOMES['ram']); return {i for i,b in enumerate(B) if b['pool'] in ram},[i for i,b in enumerate(B) if b['pool'] not in ram and b['pool'] not in HOMES['cart']],join*up(SLOT,SEC)
    if POOL:
        p=shelve(slots,join,pages,where)
        if p is None: return None
        at=[p[0][b['pool']] for b in B]; return {i for i,x in enumerate(at) if x=='ram'},[i for i,x in enumerate(at) if x=='card'],p[1]
    room=RAM[1]-RAM[0]-ramfix-slots*SLOT-4096; pagez=join*up(max([b['bytes'] for b in B if b.get('home')=='card'] or [SLOT]),SEC); size=lambda i:up(B[i]['bytes'],16)+8
    if room<0: return None
    # unique blocks by name: first occurrence decides home; repeats share it
    uniq={}; uniq_list=[]
    for i in range(N):
        nm=B[i]['name']
        if nm not in uniq: uniq[nm]=i; uniq_list.append(i)
    forced={}
    for i in uniq_list:
        h=B[i].get('home')
        if h: forced[i]=h
    rs_u=set(); far_u=[]
    # forced ram must fit; forced cart stays out of both sets
    for i in uniq_list:
        if forced.get(i)=='ram':
            if size(i)>room: return None
            room-=size(i); rs_u.add(i)
        elif forced.get(i)=='cart': pass
    rest_u=[i for i in uniq_list if i not in rs_u and forced.get(i)!='cart']
    free=sum(b-a for a,b in CART)-cartfix-pages*pagez-SEC*8-SLOT
    # non-forced placement: original spread / last stage / first over unique blocks
    cand=[i for i in rest_u if forced.get(i) not in ('ram','cart')]
    if cand:
        end=[i for i in cand if S[B[i]['stage']]['blocks'][0]['cpu']<50]
        order={'spread':None,'last stage':end[::-1]+cand,'first':cand}[where]
        if order is None: order=spread(cand,max(1,int(room//(SLOT+8))))
        for i in dict.fromkeys(order):
            if size(i)<=room: rs_u.add(i); room-=size(i)
    rest=[i for i in uniq_list if i not in rs_u]
    need=sum(up(B[i]['bytes'],SEC) for i in rest)-free
    full=[i for i in rest if up(B[i]['bytes'],SEC)==up(SLOT,SEC) or forced.get(i)=='card']
    k=up(max(0,-(-need//up(SLOT,SEC))),join)
    if k>len(full):                                                                         # too few blocks of the largest size: any size may go to the card, by the mean size
        full=[i for i in rest if forced.get(i)!='cart']; k=min(len(full)//join*join,up(-(-need*len(full)//sum(up(B[i]['bytes'],SEC) for i in full))+join,join))
    if k:
        g=[full[j:j+join] for j in range(0,len(full)-join+1,join)]; far_u=[i for q in spread(g,min(len(g),k//join)) for i in q]
    # forced card blocks that are not full-size are still card-resident
    for i in uniq_list:
        if forced.get(i)=='card' and i not in far_u: far_u.append(i)
    # a far block is read from card, not resident: drop it from rs
    rs_u.difference_update(far_u)
    # expand unique sets to all occurrences
    rs=set(); far=[]
    for i in range(N):
        u=uniq[B[i]['name']]
        if u in rs_u: rs.add(i)
        if u in far_u: far.append(i)
    # regroup far by stage so a card read never spans stages (gate is per stage)
    if join>1:
        groups=[]; cur=[]
        for i in far:
            if cur and B[cur[0]]['stage'] != B[i]['stage']: groups.append(cur); cur=[]
            cur.append(i)
            if len(cur)==join: groups.append(cur); cur=[]
        if cur: groups.append(cur)
        far=[i for q in groups for i in q]
    return rs,far,pagez
def run(a,emit=False):
    slots,join,pages,where,overlap=a; p=place(*a[:4])
    if p is None: return a,None
    rs,far,pagez=p; fs=set(far); fidx={i:k for k,i in enumerate(far)}; K=len(far)//join if far else 0
    sp=D.get('small_read'); need=next((k for k,s in enumerate(S) if sp and s['op']==sp['needed_before']),None)
    busf=cardf=rspf=cpuf=0.; ring=HOMES['landing'] if HOMES else slots*SLOT; ptr=0; last=None; live=[]; pg=[0.]*pages; w=0; reads=[]; rd={}; tr=[]; uses=[]; mark=[]; tok=0.; smallat=0.; q=0; stat=dict(rsp=0.,cpu=0.,bus=0.,card=0.); wait=dict(bus=0.,rsp=0.)
    n=-1; stage_end={}
    for t in range(T):
        read_done=set(); group_done=set(); read_idx={}
        for k,s in enumerate(S):
            start=max(cpuf,rspf); born=mark[-1] if mark else 0.                                                            # a stage needs all of the stage before
            if k==need and t: start=max(start,smallat)
            stage_gate=stage_end.get(s.get('known_after'),0.) if s.get('known_after') else 0.
            cpuf=start+s['pre_cpu']; rspf=cpuf+s['pre_rsp']; stat['rsp']+=s['pre_rsp']; stat['cpu']+=s['pre_cpu']
            i0=sum(len(x['blocks']) for x in S[:k])
            for i in range(i0,i0+len(s['blocks'])):
                b=B[i]; n+=1; at=0.; gate_end=stage_end.get(b['known_after'],0.) if 'known_after' in b else born+b['known_at'] if 'known_at' in b else stage_gate      # a guess is known earlier than the rest of its stage
                if i not in rs:
                    if i in fs and fidx[i] not in read_done:
                        # group is consecutive far blocks in the same stage, up to join
                        base=fidx[i]
                        grp=1
                        while grp<join and base+grp<len(far) and B[far[base+grp]].get('joins',True) and B[far[base+grp]]['stage']==B[i]['stage'] and B[far[base+grp]].get('known_after')==b.get('known_after') and (not HOMES or far[base+grp]==far[base+grp-1]+1): grp+=1      # one read, one gate
                        for j in range(grp): read_done.add(base+j)
                        g=q%pages; z=sum(up(B[far[base+j]]['bytes'],SEC) for j in range(grp)); x=max(cardf,pg[g],gate_end); y=x+card(z,not(HOMES and last==i-1 and b.get('joins')))*SCALE.get(s["op"],1.); last=far[base+grp-1]; cardf=y; stat['card']+=y-x; reads.append(dict(names=[('b',far[base+j]) for j in range(grp)],uses=[t*N+far[base+j] for j in range(grp)],sizes=[B[far[base+j]]['bytes'] for j in range(grp)],to=('page',g),bytes=z,start=x,end=y,released=0.,guess=False)); q+=1
                        for j in range(grp): read_idx[far[base+j]]=len(reads)-1
                    z=up(b['bytes'],16); ptr=0 if ptr+z>ring else ptr; f=ptr; ptr+=z                    # landings are one ring of bytes; a transfer waits for what it overwrites
                    old=[v for v in live if v[0]<f+z and f<v[1]]; live=[v for v in live if v not in old]; freed=max((v[2] for v in old),default=0.); r=reads[read_idx[i]] if i in fs and i in read_idx else None
                    x=max(busf,freed,r['end'] if r else 0.,gate_end); y=x+bus(b['bytes']); busf=y; at=y; stat['bus']+=y-x
                    if i in fs:
                        group_done.add(i)
                        if r and all(x[1] in group_done for x in r['names']):
                            r['released']=y
                            pg[r['to'][1]]=y
                if overlap: x=max(at,rspf,cpuf-b['rsp']); wait['bus']+=max(0,at-max(rspf,cpuf-b['rsp'])); y=x+b['rsp']; rspf=y; cpuf=max(cpuf,x)+b['cpu']      # CPU work for a block may run beside its RSP job; it may lag by one job
                else: x=max(at,rspf,cpuf); wait['bus']+=max(0,at-max(rspf,cpuf)); y=x+b['rsp']; rspf=y; cpuf=y+b['cpu']
                stat['rsp']+=b['rsp']; stat['cpu']+=b['cpu']
                uses.append(dict(name=('b',i),first=x,last=y,gate_time=gate_end,home=None))
                if i not in rs: live.append((f,f+z,y)); tr.append(dict(name=('b',i),use=n,i=i,far=(len(reads)-1,fidx[i]%join) if i in fs else None,bytes=b['bytes'],to=f,start=busf-bus(b['bytes']),end=busf,released=y))
            stage_end[s['op']]=max(cpuf,rspf)
        e=max(cpuf,rspf); mark.append(e)
        if sp: x=max(cardf,e); smallat=cardf=x+card(sp['bytes']); stat['card']+=card(sp['bytes'])
    ms=(mark[-1]-mark[-2])/1e3; stat['cpu']+=(len(tr)+len(reads))*MC.get('cpu_us_per_start',0.); st={k:round(v/T/1e3,1) for k,v in stat.items()}; st['wait_bus']=round(wait['bus']/T/1e3,1)
    # addresses and the independent check: each unique block name packed once, repeats share its home
    first={}
    for i in range(N):
        if B[i]['name'] not in first: first[B[i]['name']]=i
    uniq_rs={first[n] for n in (B[i]['name'] for i in rs)}
    if HOMES:
        if emit: return a,(round(ms,2),st,len(rs),len(far)),tr,reads,uses
        ca,l2=homes.pack([(('page',g),pagez) for g in range(pages)],[tuple(HOMES['pages'])],SEC,0)
        if l2: return a,'pages do not fit'
        nm=[b['pool'] for b in B]
        for r in reads: r['to']=ca[r['to']]
        for x in tr: x['to']+=0x1000000000; x['source']=HOMES['cart'].get(nm[x['i']]) if x['far'] is None else reads[x['far'][0]]['to']+sum(B[z[1]]['bytes'] for z in reads[x['far'][0]]['names'][:[z[1] for z in reads[x['far'][0]]['names']].index(x['i'])])
        hm=[('cart',HOMES['cart'][b['pool']],b['bytes'],('b',i)) for i,b in enumerate(B) if b['pool'] in HOMES['cart']]+[('ram',0x2000000000+i*0x100000,B[i]['bytes'],('b',i)) for i in rs]      # RDRAM addresses are the build's; only the landing is checked against time
        bad=homes.check(dict(memory=dict(ram=[(0x1000000000,0x1000000000+ring,''),(0x2000000000,0x3000000000,'')],cart=[(*c,'') for c in CART]+[(*HOMES['pages'],'')]),homes=hm,uses=uses,transfers=tr,reads=reads))
        return a,(round(ms,2),st,len(rs),len(far)) if not bad else f'refused: {len(bad)} {bad[:2]}'
    ramt=[(('fix',x['name']),up(x['bytes'],16)) for x in D['ram_fixed']]+[(('slot',0),slots*SLOT)]+[(('b',i),B[i]['bytes']) for i in uniq_rs]
    ca_items=[(('page',g),pagez) for g in range(pages if far else 0)]+[(('fix',x['name']),x['bytes']) for x in D['cart_fixed']]+[(('b',i),B[i]['bytes']) for i in first.values() if i not in uniq_rs and first[B[i]['name']] not in fs]
    if POOL:                                                                              # the rest of the model needs its place too
        h=shelve(slots,join,pages,where)[0]; used={b['pool'] for b in B}; ramt+=[(('rest',n),POOL[n]['bytes']) for n in h if h[n]=='ram' and n not in used]; ca_items+=[(('rest',n),POOL[n]['bytes']) for n in h if h[n]=='cart' and n not in used]
    ra,l1=homes.pack(ramt,[RAM],16,0); ca,l2=homes.pack(ca_items,CART,SEC,0)
    if l1 or l2: return a,f'does not fit: {len(l1)} RDRAM, {len(l2)} cartridge'
    for r in reads: r['to']=ca[r['to']]
    for x in tr:
        x['to']+=ra['slot',0]
        if x['far'] is None: x['source']=ca['b',first[B[x['i']]['name']]]
        else:
            # group start is the first far block of this read's group; recompute from the read's first name
            first_in_read=reads[x['far'][0]]['names'][0][1]
            gs=fidx[first_in_read]
            x['source']=reads[x['far'][0]]['to']+sum(B[far[fk]]['bytes'] for fk in range(gs, fidx[x['i']]))
    hm=[('ram',ra[k],z,k) for k,z in ramt if k[0]!='slot']+[('cart',ca[k],B[k[1]]['bytes'] if k[0]=='b' else POOL[k[1]]['bytes'] if k[0]=='rest' else next(x['bytes'] for x in D['cart_fixed'] if x['name']==k[1]),k) for k in ca if k[0]!='page']
    # resident repeats use their first occurrence's home in the check
    for u in uses:
        if u['name'][0]=='b' and u['name'][1] in rs and first[B[u['name'][1]]['name']] != u['name'][1]:
            u['name']=('b',first[B[u['name'][1]]['name']])
    if os.environ.get('BREAK'): tr[5]['start']-=2000
    bad=homes.check(dict(memory=dict(ram=[(*RAM,'')],cart=[(*c,'') for c in CART]),homes=hm,uses=uses,transfers=tr,reads=reads))
    if bad: return a,f'refused: {len(bad)} {bad[:2]}'
    r=(round(ms,1),st,len(rs),len(far))
    return (a,r,hm,tr,reads,ra,ca,far,uses) if emit else (a,r)
EQUAL_MS=.1                                                                               # the console repeats a token to about this; plans this close are equal, and the one with least CPU work wins
if __name__=='__main__':
    tot=sum(b['bytes'] for b in B); R=sum(b['rsp'] for b in B)+sum(s['pre_rsp'] for s in S); C=sum(b['cpu'] for b in B)+sum(s['pre_cpu'] for s in S)
    print(f"blocks {N}, {tot/1e6:.1f} MB a token; free RDRAM for slots and blocks {(RAM[1]-RAM[0]-ramfix)/1e6:.2f} MB; cartridge {sum(b-a for a,b in CART)/1e6:.1f} MB, fixed {cartfix/1e6:.1f}\nfloors, ms: bus {sum(bus(b['bytes']) for b in B)/1e3:.0f} with nothing in RDRAM, RSP {R/1e3:.0f}, CPU {C/1e3:.0f}, RSP and CPU in turns {(R+C)/1e3:.0f}")
    J=list(itertools.product((2,4,8,12,16,20,24),(1,2,3),(2,4,6,8),('spread','last stage','first'),(0,1)))
    with ProcessPoolExecutor(8) as x: out=list(x.map(run,J,chunksize=4))
    good=sorted((o for o in out if isinstance(o[1],tuple)),key=lambda o:o[1][0]); print('plans',len(J),'pass',len(good),'refused',[o for o in out if isinstance(o[1],str)][:2])
    for ov in (0,1):
        g=[o for o in good if o[0][4]==ov]
        for o in g[:3]: print('beside' if ov else 'in turns',o)
    if not good: sys.exit(1)
    level=[o for o in good if o[1][0]<=good[0][1][0]+EQUAL_MS]; best=min(level,key=lambda o:(o[1][1]['cpu'],o[1][0])); print(f"chosen: {best}; least CPU of {len(level)} plans within {EQUAL_MS} ms"); best=best[0]; print('one choice changed from the best (slots, blocks a read, pages, RDRAM rule, overlap):')
    for o in good:
        if sum(x!=y for x,y in zip(o[0],best))==1: print('  ',o[0],o[1][0])
    if len(sys.argv)>3:
        a,r,hm,tr,rd,ra,ca,far,_uses=run(best,True); j=(T-1)*N; t0=[t for t in tr if t['use']>=j]
        json.dump(dict(model=D['model'],choice=dict(zip(('slots','blocks_a_read','pages','rdram_rule','cpu_beside_rsp'),a)),ms=r[0],busy=r[1],slot_bytes=SLOT,ring=ra['slot',0],ring_bytes=a[0]*SLOT,pages=[ca['page',g] for g in range(a[2])] if far else [],
          homes=[dict(space=s,address=x,bytes=z,name=n[1] if n[0]!='b' else B[n[1]]['name']) for s,x,z,n in sorted(hm,key=lambda q:q[:2])],
          card_order=[B[i]['name'] for i in far],use_order=[dict(name=b['name'],stage=S[b['stage']]['op'],bytes=b['bytes'],home='card' if i in set(far) else 'ram' if ('b',i) in ra else 'cart') for i,b in enumerate(B)]),open(sys.argv[3],'w'),indent=0); print('wrote',sys.argv[3])
