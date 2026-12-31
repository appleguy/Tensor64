#!/usr/bin/env python3
"""plan.py DESCRIPTION.json MACHINE.json [OUT]: floor table, layout, byte map and read order for one whole token of any model. No model names or sizes in here.
Three tokens run back to back, so the card and the bus work on the next token while this one ends; the third token's length counts. Every scored plan passes homes.check.
Choices searched: transfer slots in RDRAM, blocks a card read, card pages, which blocks stay in RDRAM, which sit on the card, and whether CPU work runs beside the next RSP job.
t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3"""
import json,sys,os,itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import homes
from concurrent.futures import ProcessPoolExecutor
from geometry import Geometry, Landing, Lease, PlacementError, RDRAM
from prices import BuildPrices, PHASES
from io_program import run_program
from stream import joins
from workload import expand, expand_host_jobs, expand_packets
from prompt_workload import expand_prompt
T = 3
SEC = 512
RAM = RDRAM

def consecutive_card_packets(left, right):
    first, second = left.get("sd_sector"), right.get("sd_sector")
    if first is None or second is None:
        return first is None and second is None
    return first + up(left["bytes"], SEC)//SEC == second


def up(z, align):
    return -(-z // align) * align

def configure(description, machine):
    global D, MC, PRICE, CART, S, B, N, SLOT, ramfix, cartfix, HOMES, SCALE, POOL
    description = expand_prompt(description, machine)
    D, MC = expand_host_jobs(expand_packets(expand(description), machine), machine), machine
    PRICE = BuildPrices(D, MC)
    CART = [tuple(w) for w in D.get('cart_windows', [(0x10100000,0x12000000),(0x12020000,0x13FE0000)])]
    S = D['stages']
    B = [dict(block, stage=i) for i, stage in enumerate(S) for block in stage['blocks']]
    N = len(B)
    SLOT = up(max((block['bytes'] for block in B), default=16), 16)
    ramfix = sum(up(item['bytes'], 16) for item in D['ram_fixed'])
    cartfix = sum(up(item['bytes'], SEC) for item in D['cart_fixed'])
    HOMES = D.get('homes')
    SCALE = {}
    POOL = {item['name']: item for item in D.get('pool', [])}

if len(sys.argv) > 2 and os.path.basename(sys.argv[0]) == 'plan.py':
    with open(sys.argv[1]) as description, open(sys.argv[2]) as machine:
        configure(json.load(description), json.load(machine))

def spread(ids,k):
    ids=list(ids); return [ids[int((j+.5)*len(ids)/k)] for j in range(k)] if k else []
def shelve(slots,join,pages,where):
    """homes for the whole pool from sizes and use rates alone, so the token being scored cannot steer them. Always-used blocks: RDRAM by the rule, else cartridge. Others: most used first (listed order breaks ties), cartridge, then card"""
    room=RAM[1]-RAM[0]-ramfix-slots*SLOT-4096; pagez=join*up(SLOT,SEC); free=sum(b-a for a,b in CART)-cartfix-pages*pagez-SEC*8-SLOT; h={}
    if room<0: return None
    for name,p in POOL.items():
        forced = p.get('home')
        if forced == 'ram':
            room -= up(p['bytes'],16)+8
        if forced == 'cart':
            free -= up(p['bytes'],SEC)
        if forced:
            h[name] = forced
    if min(room,free) < 0:
        return None
    always = [p for p in POOL.values() if p['uses'] >= 1 and p['name'] not in h]
    count = min(len(always),max(1,room//max((p['bytes'] for p in always),default=1)))
    order = {'first':always,'last stage':always[::-1],
             'spread':spread(always,count)+always}[where]
    for p in order:
        if p['name'] not in h and up(p['bytes'],16)+8 <= room:
            h[p['name']] = 'ram'
            room -= up(p['bytes'],16)+8
    for p in always:
        if p['name'] not in h:
            h[p['name']] = 'cart'
            free -= up(p['bytes'],SEC)
    if free < 0:
        return None
    for p in sorted((p for p in POOL.values() if p['name'] not in h),key=lambda p:-p['uses']):
        z = up(p['bytes'],SEC)
        h[p['name']] = 'cart' if z <= free else 'card'
        free -= z if z <= free else 0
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
    cand=[i for i in rest_u if i not in forced]
    if cand:
        end=[i for i in cand if S[B[i]['stage']]['blocks'][0]['cpu']<50]
        order={'spread':None,'last stage':end[::-1]+cand,'first':cand}[where]
        if order is None: order=spread(cand,max(1,int(room//(SLOT+8))))
        for i in dict.fromkeys(order):
            if size(i)<=room: rs_u.add(i); room-=size(i)
    rest=[i for i in uniq_list if i not in rs_u]
    if free < 0:
        return None
    far_u = [i for i in rest if forced.get(i) == 'card']
    occupied = sum(up(B[i]['bytes'], SEC) for i in rest if i not in far_u)
    need = occupied - free
    if need > 0:
        candidates = [i for i in rest if i not in forced]
        # Prefer full groups in read order, but smaller blocks can finish a fit.
        groups = [candidates[j:j+join] for j in range(0, len(candidates), join)]
        for group in spread(groups, len(groups)):
            if need <= 0:
                break
            far_u.extend(group)
            need -= sum(up(B[i]['bytes'], SEC) for i in group)
        if need > 0:
            return None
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
def placement(slots, join, pages, where, rs, far, pagez):
    """Assign addresses before producing events. Fixed layouts need a build map."""
    first = {}
    for i, block in enumerate(B):
        first.setdefault(block['name'], i)
    resident = {first[B[i]['name']] for i in rs}
    streamed = {first[B[i]['name']] for i in far}
    if HOMES:
        m = HOMES.get('geometry')
        if m is None:
            raise PlacementError('fixed homes require linked RDRAM and cartridge geometry')
        windows = {k: [tuple(w) for w in m[k]] for k in ('ram', 'cart')}
        l = m['landing']
        ring = Landing(tuple(l['blocks']), l['stride'], l['fit'], l['alignment'], l['queue_depth'])
        if slots != len(ring.blocks) or HOMES['landing'] != ring.ring_bytes:
            raise PlacementError('fixed landing count or ring size disagrees with the build')
        pg = tuple(tuple(p) for p in m['pages'])
        if pages != len(pg):
            raise PlacementError('fixed page count disagrees with the build')
        leases = [Lease.from_dict(x) for x in m['leases']]
        ram_homes = m['resident']
        if set(HOMES['ram']) != set(ram_homes) or set(HOMES['ram']) & set(HOMES['cart']):
            raise PlacementError('resident names disagree with the build or also have a cart home')
        if (set(ram_homes) | set(HOMES['cart'])) - POOL.keys():
            raise PlacementError('fixed home refers to a block outside the pool')
        for name, address in ram_homes.items():
            raw = dict(address, name=name, space='ram')
            if raw['bytes'] < POOL[name]['bytes'] or raw.get('end') is not None:
                raise PlacementError(f'resident lease does not hold {name} through the replay')
            if raw.get('start', 0) > D.get('replay_epoch', 2):
                raise PlacementError(f'{name} is cold at replay start')
            leases.append(Lease.from_dict(raw))
        leases.extend(Lease('cart', x, POOL[n]['bytes'], n)
                      for n, x in HOMES['cart'].items())
        ra = {('b', i): ram_homes[B[i]['pool']]['address'] for i in resident}
        ca = {('b', i): HOMES['cart'][B[i]['pool']] for i in first.values()
              if i not in resident and i not in streamed}
        hm = [('ram', x, B[i]['bytes'], ('b', i)) for (_, i), x in ra.items()]
        hm.extend(('cart', x, B[i]['bytes'], ('b', i)) for (_, i), x in ca.items())
    else:
        windows = {'ram': [RAM], 'cart': CART}
        if POOL:
            assigned, _ = shelve(slots, join, pages, where)
            used = {b['pool'] for b in B}
        else:
            assigned, used = {}, set()
        ram_items = [(('fix', x['name']), up(x['bytes'],16)) for x in D['ram_fixed']]
        ram_items += [(('b', i), B[i]['bytes']) for i in sorted(resident)]
        ram_items += [(('rest', n), POOL[n]['bytes']) for n in sorted(assigned.keys()-used)
                      if assigned[n] == 'ram']
        cart_items = [(('fix', x['name']), x['bytes']) for x in D['cart_fixed']]
        cart_items += [(('b', i), B[i]['bytes']) for i in first.values()
                       if i not in resident and i not in streamed]
        cart_items += [(('rest', n), POOL[n]['bytes']) for n in sorted(assigned.keys()-used)
                       if assigned[n] == 'cart']
        page_items = [(('page', j), pagez) for j in range(pages if far else 0)]
        ra, left_ram = homes.pack(ram_items + [(('slot',0),slots*SLOT)], [RAM], 16, 0)
        ca, left_cart = homes.pack(cart_items + page_items, CART, SEC, 0)
        if left_ram or left_cart:
            raise PlacementError(f'does not fit: {len(left_ram)} RDRAM, {len(left_cart)} cartridge')
        ring = Landing((ra['slot',0],), slots*SLOT, slots*SLOT)
        pg = tuple((ca[k], size) for k, size in page_items)
        hm = ([('ram', ra[k], z, k) for k,z in ram_items] +
              [('cart', ca[k], z, k) for k,z in cart_items])
        leases = [Lease(s, a, z, str(k)) for s,a,z,k in hm]
    g = Geometry(windows, ring, pg, tuple(leases))
    g.validate()
    ra.update({('slot', 0): ring.blocks[0], 'ring_bytes': ring.ring_bytes,
               'landing_blocks': ring.blocks})
    ca.update({('page', j): a for j,(a,_) in enumerate(pg)})
    return g, hm, ra, ca, first


def run(a, emit=False, layout=None):
    try:
        slots, join, pages, _, _ = a
        if min(slots, join) <= 0 or pages < 0:
            raise PlacementError('invalid landing count, command width or page count')
        return _run(a, emit, layout)
    except PlacementError as problem:
        return a, f'refused: {problem}'


def entry_landings(geometry, resident, card):
    """An explicit queue snapshot supplies only already landed prefix packets."""
    entry = D.get("landing_at_entry")
    if entry is None:
        return 0, {}
    names = entry["packets"]
    ring = geometry.landing
    first_slot = entry["first_slot"]
    if (not D.get("score_once") or not HOMES or not names
            or type(first_slot) is not int or not 0 <= first_slot < len(ring.blocks)
            or names != [block["name"] for block in B[:len(names)]]
            or ring.queue_depth is not None and len(names) > ring.queue_depth):
        raise PlacementError("entry landings need a linked, one-shot prefix within queue capacity")
    pointer = first_slot * ring.stride
    if any(i in resident or i in card for i in range(len(names))):
        raise PlacementError("entry landings must name cart-backed packets")
    if any(job["resource"] in ("PI", "SD")
           for stage in S[:B[len(names)-1]["stage"]+1] for job in stage.get("program", ())):
        raise PlacementError("fixed device work precedes consumption of the entry landings")
    packets = {}
    for i in range(len(names)):
        pointer, address, size = ring.reserve(pointer, B[i]["bytes"])
        if any(address < older + width and older < address + size for older,width in packets.values()):
            raise PlacementError("entry landings overwrite an unconsumed packet")
        packets[i] = address, size
    return pointer, packets


def _run(a,emit=False,layout=None):
    slots,join,pages,where,overlap=a
    if layout is None or HOMES or POOL:
        p = place(*a[:4])
    else:
        assigned = layout['homes']
        p = ({i for i,b in enumerate(B) if assigned[b['name']] == 'ram'},
             [i for i,b in enumerate(B) if assigned[b['name']] == 'card'],
             layout['page_bytes'])
    if p is None: return a,None
    rs,far,pagez=p; fs=set(far); fidx={i:k for k,i in enumerate(far)}; K=len(far)//join if far else 0
    g, hm, ra, ca, first = placement(slots, join, pages, where, rs, far, pagez)
    ring = g.landing
    if D.get('small_read'):
        raise PlacementError('small_read needs address, page lease and use events')
    ptr, entry = entry_landings(g, rs, fs)
    initial = []
    cardf=rspf=cpuf=0.; last=None; live=[]; pg=[0.]*pages; w=0; reads=[]; rd={}; tr=[]; uses=[]; mark=[]; tok=0.; q=0; stat=dict(rsp=0.,cpu=0.,bus=0.,card=0.); wait=dict(bus=0.,rsp=0.)
    n=-1; stage_end={}; queued=[]
    phases = []
    pi_busy, handovers, irqs = [], [], []
    pi_idle = []
    pi_free = 0.0
    previous_sd = None
    repeats = 1 if D.get('score_once') else T
    stage_times = {}
    for t in range(repeats):
        read_done=set(); group_done=set(); read_idx={}
        born = mark[-1] if mark else 0.
        for k,s in enumerate(S):
            phase_start = max(cpuf,rspf)
            if s.get("token_start"):
                born = phase_start
            start=phase_start                                                            # a stage needs all of the stage before
            stage_gate=stage_end.get(s.get('known_after'),0.) if s.get('known_after') else 0.
            cpuf=start+s['pre_cpu']; rspf=cpuf+s['pre_rsp']; stat['rsp']+=s['pre_rsp']; stat['cpu']+=s['pre_cpu']+s.get('parallel_cpu_us',0.)
            if 'program' in s:
                cursor = max(cpuf, rspf)
                prices = lambda key: PRICE.transfer({'name': s['op'], 'pi_class': key})
                sd_prices = lambda key: PRICE.read(dict(sd_class=key))
                fixed = []
                end, work, transfers = run_program(s['program'], prices, origin=cursor,
                                                   pi_free=pi_free, sd_price=sd_prices,
                                                   sd_free=cardf, intervals=fixed)
                sd_ends = [hi for lane, _, hi in fixed if lane == 'SD']
                if sd_ends:
                    cardf = max(sd_ends)
                    previous_sd = None
                stat['card'] += work['SD']
                cpuf = rspf = end
                stat['cpu'] += work['CPU']
                stat['rsp'] += work['RSP']
                for lo, hi, release in transfers:
                    if lo > pi_free:
                        pi_idle.append(("program dependency", pi_free, lo))
                    pi_busy.append((lo, hi))
                    handovers.append((hi, release))
                    pi_free = release
            i0=sum(len(x['blocks']) for x in S[:k])
            for i in range(i0,i0+len(s['blocks'])):
                b=B[i]; n+=1; at=0.; gate_end=stage_end.get(b['known_after'],0.) if 'known_after' in b else born+b['known_at'] if 'known_at' in b else stage_gate      # a guess is known earlier than the rest of its stage
                if i not in rs and i not in entry:
                    if i in fs and fidx[i] not in read_done:
                        # group is consecutive far blocks in the same stage, up to join
                        base=fidx[i]
                        if not g.pages:
                            raise PlacementError('SD read has no allocated page')
                        page = q % len(g.pages)
                        page_at, capacity = g.pages[page]
                        grp=1
                        if layout is None:
                            while grp<join and base+grp<len(far) and consecutive_card_packets(B[far[base+grp-1]], B[far[base+grp]]) and B[far[base+grp]].get('joins',True) and B[far[base+grp]]['stage']==B[i]['stage'] and B[far[base+grp]].get('known_after')==b.get('known_after') and B[far[base+grp]].get('known_at')==b.get('known_at') and (not HOMES or far[base+grp]==far[base+grp-1]+1) and sum(up(B[far[j]]['bytes'],SEC) for j in range(base,base+grp+1)) <= capacity: grp+=1      # one read, one gate
                        else:
                            grp = layout['groups'][i]
                        for j in range(grp): read_done.add(base+j)
                        z=sum(up(B[far[base+j]]['bytes'],SEC) for j in range(grp)); x=max(cardf,pg[page],gate_end); y=x+PRICE.read(s).occupancy(z,not(HOMES and last==i-1 and b.get('joins')))*SCALE.get(s["op"],1.); last=far[base+grp-1]; cardf=y; stat['card']+=y-x; reads.append(dict(names=[('b',far[base+j]) for j in range(grp)],uses=[t*N+far[base+j] for j in range(grp)],sizes=[B[far[base+j]]['bytes'] for j in range(grp)],offsets=[sum(up(B[far[base+k]]['bytes'],SEC) for k in range(j)) for j in range(grp)],to=page_at,page=page,bytes=z,start=x,end=y,released=0.,guess=False)); q+=1
                        if 'sd_sector' in b:
                            row = reads[-1]
                            members = [B[j] for j in far[base:base+grp]]
                            if any(not consecutive_card_packets(a,b) for a,b in zip(members,members[1:])):
                                raise PlacementError('explicit SD command has nonconsecutive sectors')
                            sector = b['sd_sector']
                            sectors = row['bytes'] // SEC
                            # Posting itself needs the route and the page lease.
                            posted = max(gate_end, pg[page])
                            policy = MC['sd']
                            if type(sector) is not int or sector < 0:
                                raise PlacementError('invalid SD sector address')
                            lead = policy['join_lead_us']
                            merged = previous_sd is not None and joins(
                                previous_sd[0], previous_sd[1], sector, sectors,
                                posted, x, lead)
                            price = PRICE.read(s)
                            old_y = y
                            gap = 0 if previous_sd is None else abs(sector - previous_sd[0])
                            skip = (policy['short_skip_us'] if gap <= policy['short_skip_sectors']
                                    else price.jump_us) if gap else 0
                            y = x + row['bytes'] / price.rate_MBps
                            if not merged:
                                y += price.fixed_us + skip
                            row.update(end=y, posted=posted, joined=merged, sector=sector)
                            cardf = y
                            stat['card'] += y - old_y
                            previous_sd = (sector + sectors, sectors)
                        else:
                            previous_sd = None
                        for j in range(grp): read_idx[far[base+j]]=len(reads)-1
                    ptr, f, z = ring.reserve(ptr, b['bytes'])
                    old=[v for v in live if v[0]<f+z and f<v[1]]; live=[v for v in live if v not in old]; freed=max((v[2] for v in old),default=0.); r=reads[read_idx[i]] if i in fs and i in read_idx else None
                    if ring.queue_depth is not None and len(queued) >= ring.queue_depth:
                        freed = max(freed, queued.pop(0))
                    price = PRICE.transfer(b)
                    ready, cause = max(((freed, "landing or queue release"),
                                        (r["end"] if r else 0., "SD completion"),
                                        (gate_end, "route release")), key=lambda item: item[0])
                    x = max(pi_free, ready)
                    if x > pi_free:
                        pi_idle.append((cause, pi_free, x))
                    y = x + price.occupancy(b['bytes'])
                    at = y
                    pi_free = y + price.handover_us
                    pi_busy.append((x, y))
                    handovers.append((y, pi_free))
                    irqs.append((y, price.irq_us))
                    if i in fs:
                        group_done.add(i)
                        if r and all(x[1] in group_done for x in r['names']):
                            r['released']=y
                            pg[r['page']]=y
                if 'handover' in b:
                    stopped, beside = b['handover']
                    ready = max(rspf, cpuf)
                    wait['bus'] += max(0, at - ready)
                    x = max(at, ready) + stopped
                    y = x + b['rsp']
                    rspf = y
                    cpuf = x + beside
                elif overlap and 'parallel_cpu_us' not in b: x=max(at,rspf,cpuf-b['rsp']); wait['bus']+=max(0,at-max(rspf,cpuf-b['rsp'])); y=x+b['rsp']; rspf=y; cpuf=max(cpuf,x)+b['cpu']      # CPU work for a block may run beside its RSP job; it may lag by one job
                else: x=max(at,rspf,cpuf); wait['bus']+=max(0,at-max(rspf,cpuf)); y=x+b['rsp']; rspf=y; cpuf=y+b['cpu']
                stat['rsp']+=b['rsp']; stat['cpu']+=b['cpu']+b.get('parallel_cpu_us',0.)
                uses.append(dict(name=('b',first[b['name']] if i not in fs else i),first=x,last=y,gate_time=gate_end,home=None))
                if i in entry:
                    address, width = entry[i]
                    initial.append(dict(use=n, name=uses[-1]["name"], to=address,
                                        bytes=width, released=y))
                    live.append((address,address+width,y))
                    if ring.queue_depth is not None:
                        queued.append(y)
                elif i not in rs:
                    # Reuse waits until the final modeled consumer of this landing.
                    live.append((f,f+z,y))
                    if ring.queue_depth is not None:
                        queued.append(y)
                    if r is None:
                        source = ca['b',first[b['name']]]
                    else:
                        member = r['names'].index(('b',i))
                        source = r['to'] + sum(up(n,SEC) for n in r['sizes'][:member])
                    tr.append(dict(name=('b',first[b['name']] if r is None else i),use=n,i=i,bytes=b['bytes'],to=f,
                                   source=source,start=pi_busy[-1][0],end=pi_busy[-1][1],released=y))
            stage_end[s['op']]=max(cpuf,rspf)
            if t == repeats-1:
                stage_times[s['op']] = (phase_start / 1000, stage_end[s['op']] / 1000)
                phases.append((s.get('phase','other'),stage_end[s['op']]-phase_start))
        e=max(cpuf,rspf); mark.append(e)
    begin, end = (0., mark[0]) if repeats == 1 else mark[-2:]
    ms = (end-begin)/1e3
    def clipped(rows):
        return sum(max(0.,min(end,b)-max(begin,a)) for a,b in rows)/1e3
    st = {k:round(v/repeats/1e3,1) for k,v in stat.items() if k != 'bus'}
    if PRICE.profile == 'legacy-machine' and not D.get('work_source'):
        st['cpu'] = round((stat['cpu'] + (len(tr)+len(reads))*MC.get('cpu_us_per_start',0.))/repeats/1e3,1)
    st['wait_bus'] = round(wait['bus']/repeats/1e3,1)
    st['pi_busy_ms'] = round(clipped(pi_busy),3)
    st['pi_handover_ms'] = round(clipped(handovers),3)
    st['bus'] = round(st['pi_busy_ms'] + st['pi_handover_ms'],3)
    st['pi_starts'] = sum(begin <= a < end for a,_ in pi_busy)
    st['irq_cpu_ms'] = round(clipped((a,a+irq) for a,irq in irqs if irq is not None),3)
    st['irq_unpriced_jobs'] = sum(begin <= a < end and irq is None for a,irq in irqs)
    st.update({phase + '_ms': round(sum(us for label,us in phases if label == phase)/1e3,3)
               for phase in PHASES})
    if os.environ.get('BREAK'): tr[5]['start']-=2000
    g.check_schedule(dict(homes=hm,uses=uses,transfers=tr,reads=reads,initial_landings=initial))
    if initial:
        ra["initial_landings"] = initial
    ra['geometry'] = g
    ra['elapsed_ms'] = ms
    ra['stage_times_ms'] = stage_times
    if emit:
        pi_idle.append(("final consumer", min(pi_free, end), end))
        ra["pi_idle_intervals_us"] = tuple(
            (cause, max(lo, begin), min(hi, end))
            for cause, lo, hi in pi_idle if max(lo, begin) < min(hi, end)
        )
        ra["pi_idle_ms"] = {
            cause: clipped((lo, hi) for label, lo, hi in pi_idle if label == cause)
            for cause in sorted({label for label, _, _ in pi_idle})
        }
    result = (round(ms,2 if HOMES else 1),st,len(rs),len(far))
    return (a,result,hm,tr,reads,ra,ca,far,uses) if emit else (a,result)

EQUAL_MS=.1                                                                               # the console repeats a token to about this; plans this close are equal, and the one with least CPU work wins
if __name__=='__main__':
    print(f'prices: {PRICE.profile} ({PRICE.source})')
    tot=sum(b['bytes'] for b in B); R=sum(b['rsp'] for b in B)+sum(s['pre_rsp'] for s in S); C=sum(b['cpu'] for b in B)+sum(s['pre_cpu'] for s in S)
    jobs = [job for stage in S for job in stage.get("program", ())]
    R += sum(job["work_us"] for job in jobs if job["resource"] == "RSP")
    C += sum(job["work_us"] for job in jobs if job["resource"] == "CPU")
    carried = len(D.get('landing_at_entry', {}).get('packets', ()))
    bus_floor = sum(PRICE.transfer(b).occupancy(b['bytes']) for b in B[carried:])
    bus_floor += sum(PRICE.transfer(dict(name=job['id'], pi_class=job['pi_class'])).occupancy(
        job['bytes']/job['starts'])*job['starts'] for job in jobs if job['resource'] == 'PI')
    print(f"blocks {N}, {tot/1e6:.1f} MB a token; free RDRAM for slots and blocks {(RAM[1]-RAM[0]-ramfix)/1e6:.2f} MB; cartridge {sum(b-a for a,b in CART)/1e6:.1f} MB, fixed {cartfix/1e6:.1f}\nfloors, ms: bus {bus_floor/1e3:.0f} with nothing in RDRAM, RSP {R/1e3:.0f}, CPU {C/1e3:.0f}, RSP and CPU in turns {(R+C)/1e3:.0f}")
    J=list(itertools.product((2,4,8,12,16,20,24),(1,2,3),(2,4,6,8),('spread','last stage','first'),(0,1)))
    if N:
        with ProcessPoolExecutor(8) as x: out=list(x.map(run,J,chunksize=4))
    else:
        # Ordered programs already carry their device dependencies.
        J = [(1,1,0,'first',0)]
        out = [run(J[0])]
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
        json.dump(dict(model=D['model'],choice=dict(zip(('slots','blocks_a_read','pages','rdram_rule','cpu_beside_rsp'),a)),ms=r[0],busy=r[1],work_source=D.get('work_source'),price_profile=PRICE.profile,price_source=PRICE.source,slot_bytes=SLOT,ring=ra['slot',0],ring_bytes=ra['ring_bytes'],landing_blocks=ra['landing_blocks'],layout_basis=D.get('layout_basis', 'linked' if HOMES else 'packed'),pages=[ca['page',g] for g in range(a[2])] if far else [],
          **({"initial_landings": [dict(x, name=B[x["use"]]["name"]) for x in ra["initial_landings"]]}
             if "initial_landings" in ra else {}),
          homes=[dict(space=s,address=x,bytes=z,name=n[1] if n[0]!='b' else B[n[1]]['name']) for s,x,z,n in sorted(hm,key=lambda q:q[:2])],
          card_order=[B[i]['name'] for i in far],use_order=[dict(name=b['name'],stage=S[b['stage']]['op'],bytes=b['bytes'],home='card' if i in set(far) else 'ram' if ('b',i) in ra else 'cart') for i,b in enumerate(B)]),open(sys.argv[3],'w'),indent=0); print('wrote',sys.argv[3])
