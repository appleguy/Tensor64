"""Deeper ordered K144 prefixes for v6. Frozen cases use the accepted pricer.

Units are Count, 512-byte sectors and aligned cart byte offsets. Policy inputs
stop at the sampling and router boundaries. Results are trace simulations.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import accumulate, product
import json
from statistics import mean
from time import perf_counter

from . import v6_schedule as s
from . import v6_horizon as h
from . import v6_handoff as handoff
from .v6_window import demand_model, DEPTH
from .v6_schedule import PAGE, PI_PAGE_BYTES, BUNDLE, SECTOR, K144, MS, TOP, BANDS
from .v6_discovery import PROFILES

LAYOUT, SLOTS = s.memory(False)
SCRATCH = LAYOUT["cold_scratch"][0]
COLD = s.fragments(0,0,SCRATCH)
ALLOWED = frozenset(SLOTS)
CAP = 4


def inputs(root):
    base = root/"console-cycle-20261227/v6/early-window/measured"
    capture = json.loads((base/"comparison.json").read_bytes())
    score = json.loads((base/"score.json").read_bytes())
    proxy = [row for row in score["cases"] if row["case"].startswith("r8_")]
    return dict(h.inputs(root),file_lba=capture["file_lba"],proxy=proxy,horizon=json.loads(
        (root/"console-cycle-20261227/search/horizon/search.json").read_bytes()))


def bands(hot):
    """K144 end i+d is exactly end i plus d pages. Rebase only the
    aligned hot pieces. The cold logical addresses do not move.
    """
    if len(hot)>CAP or not set(hot)<=ALLOWED or len(set(hot))!=len(hot):
        raise ValueError("invalid hot capacity")
    out = []
    for band in COLD:
        pieces = []
        for addr,size,fence in band:
            page,off = divmod(addr-SCRATCH,PI_PAGE_BYTES)
            if page<len(hot):
                pieces.append((hot[page]+off,size,0))
            else:
                pieces.append((addr,size,fence-len(hot)))
        out.append(pieces)
    return out


def bases(depths):
    if len(depths)!=TOP or any(type(d)!=int or not 0<=d<=CAP for d in depths):
        raise ValueError("expected four ordered depths")
    return [SLOTS[sum(depths[:i]):sum(depths[:i+1])] for i in range(TOP)]


def simulate(service,depths,*,slots=None,split=-1,wrap=350,detail=False,cuts=(6,6,6),
             redispatch=False):
    """Full-band readiness with a single joined PI and scratch lease.

    Dispatch requires idle PI. In guest mode (redispatch=True) idle retries
    and partial synchronous joins also return to the dispatcher. A short
    outgoing list must be completely observed. Each cut is an exclusive
    logical command boundary, counting the already staged prefix pages.
    The joined ACK must clear every byte of the next write.
    """
    defaults = bases(depths)
    if len(cuts)!=TOP-1 or any(type(c)!=int or not d<c<len(K144)
                               for c,d in zip(cuts,depths[1:])):
        raise ValueError("need one interior prefix cut per successor")
    release = tuple(sum(K144[:c]) for c in cuts)
    slots = defaults if slots is None else slots
    if tuple(map(len,slots))!=tuple(depths) or len({a for row in slots for a in row})!=sum(depths):
        raise ValueError("page alias or incomplete allocation")
    parts = [row for group in slots for row in bands(group)]
    jobs = [len(K144)-d for d in depths]
    starts = tuple(accumulate(jobs,initial=0))
    if starts[-1]>s.RING_SLOTS:
        raise ValueError("demand overflow")
    ack = [0]*TOP
    events,raw,posts,launches = [],[],[],[]
    now = seen = peak = 0
    totals = Counter()

    def spend(kind,ticks):
        nonlocal now
        totals[kind] += ticks
        now += ticks

    def post(rank,offset,count,band):
        nonlocal peak
        pos = len(posts)
        first = len(raw)
        joined = ack[rank-1] if rank else 0
        sector = depths[rank]*PAGE+sum(K144[:offset])
        end = sector+sum(K144[offset:offset+count])
        if first!=starts[rank]+offset or end>BUNDLE or first+count-seen>s.RING_SLOTS:
            raise ValueError("descriptor capacity")
        if rank and (end>joined or seen<starts[rank-1]+min(8,jobs[rank-1])):
            raise ValueError("unreleased scratch")
        start = now
        spend("post",service.post[pos]+wrap*(pos==split))
        posts.append((first,count,seen,joined,band))
        peak = max(peak,first+count-seen)
        if detail:
            events.append(dict(kind="post",lo=start,hi=now,rank=rank,first=first,jobs=count,
                               head=seen,ack=joined,band=band,sector=sector,end=end))
        for j in range(offset,offset+count):
            index = 10*rank+j
            begin = max(now,raw[-1]+service.gaps[index]) if raw else now
            raw.append(begin+service.dat[index])
            if detail:
                events.append(dict(kind="sd",lo=begin,hi=raw[-1],visible=raw[-1]+service.visibility,
                                   rank=rank,sector=sector,sectors=K144[j],cart=SCRATCH+sector*SECTOR))
            sector += K144[j]

    def poll():
        nonlocal seen
        if seen<len(raw):
            start = now
            before = seen
            seen = bisect_right(raw,now+service.poll//2-service.visibility,lo=seen)
            spend("poll",service.poll)
            if detail:
                events.append(dict(kind="head",lo=start,hi=now,before=before,after=seen))

    def required(i):
        local = parts[i][-1][2]
        return starts[i//BANDS]+local if local else 0

    def transfer(i,piece,carry):
        rank = i//BANDS
        address,size,_ = piece
        ticks = service.pi[size] if size in service.pi else s._price_pi(size)
        if carry:
            spend("pi",service.launch)
            launches.append(i)
        start = now
        concurrent = service.consumer[i-1] if carry else 0
        spend("consume",concurrent)
        spend("pi",max(0,ticks-concurrent)+(service.join if carry else 0))
        ack[rank] += size//SECTOR
        if detail:
            if carry:
                events.append(dict(kind="consume",band=i-1,slot=(i-1)%2,lo=start,hi=start+concurrent))
            events.append(dict(kind="pi",band=i,lo=start,hi=start+ticks,joined=now,head=seen,
                               required=required(i),cart=address,size=size,ack=ack[rank],
                               slot=i%2,carry=carry))
        poll()

    def dispatch(i,rank):
        # Only the current or next rank can have an unpublished suffix.
        for dest in range(max(1,rank),min(TOP,rank+2)):
            prior = dest-1
            cut = cuts[dest-1]-depths[dest]
            if (len(raw)==starts[dest] and seen>=starts[prior]+min(8,jobs[prior])
                    and ack[prior]>=release[dest-1]):
                post(dest,0,cut,i)
            if len(raw)==starts[dest]+cut and ack[prior]==BUNDLE:
                post(dest,cut,jobs[dest]-cut,i)

    post(0,0,jobs[0],0)
    carried = False
    for i,pieces in enumerate(parts):
        rank,local = divmod(i,BANDS)
        dispatch(i,rank)
        for j in range(int(carried),len(pieces)):
            while seen<required(i):
                if seen==len(raw):
                    raise ValueError("waiting on unpublished suffix")
                spend("idle",s.IDLE_COUNT)
                poll()
                if redispatch:
                    dispatch(i,rank)
            transfer(i,pieces[j],False)
            if redispatch and j+1<len(pieces):
                dispatch(i,rank)
        carried = local+1<BANDS and seen>=required(i+1)
        if carried:
            transfer(i+1,parts[i+1][0],True)
        else:
            if detail:
                events.append(dict(kind="consume",band=i,slot=i%2,lo=now,hi=now+service.consumer[i]))
            spend("consume",service.consumer[i])
            poll()
        if local==15:
            if detail:
                events.append(dict(kind="gate",rank=rank,lo=now,hi=now+service.gates[rank]))
            spend("gate",service.gates[rank])
    if ack!=[BUNDLE]*TOP or seen!=starts[-1] or now!=sum(totals.values()):
        raise ValueError("drain or wall mismatch")
    return dict(ticks=now,posts=posts,peak=peak,jobs=seen,launches=launches,
                totals=dict(totals),events=events,raw=raw[-1])


class Price:
    """Cache by ordered tuple and split publication. One wrap at most."""
    def __init__(self,service,wrap=350,*,redispatch=False):
        self.legacy = demand_model(service,"band",wrap,redispatch=redispatch)
        self.service = service
        self.wrap = wrap
        self.run = lru_cache(None)(lambda d,p: simulate(service,d,wrap=wrap,split=p,redispatch=redispatch))

    def __call__(self,depths,first=0):
        if len(depths)!=TOP or not 0<=min(depths)<=max(depths)<=CAP:
            raise ValueError("invalid depth")
        if max(depths)<=2:
            return self.legacy(sum(d*3**i for i,d in enumerate(depths)),first)
        row = self.run(depths,-1)
        for j,(pos,count,*_) in enumerate(row["posts"]):
            if (first+pos)%DEPTH+count>DEPTH:
                return self.run(depths,j),1
        return row,0


VECTORS = tuple(product(range(CAP+1),repeat=TOP))


def profile(engine):
    """Small finite table. Isolate the outgoing rank and release boundary."""
    start = perf_counter()
    ticks = {}
    for v in VECTORS:
        actual = engine.run(v,-1)
        if max(v)<=2:
            frozen = engine(v)[0]
            if any(actual[k]!=frozen[k] for k in ("ticks","posts","peak","jobs")):
                raise ValueError(f"legacy mismatch {v}")
        ticks[v] = actual["ticks"]
    rows = {}
    for limit in (2,3,4):
        possibilities = [v for v in VECTORS if max(v)<=limit]
        optimum = min(possibilities,key=ticks.get)
        rows[limit] = dict(best=optimum,ticks=ticks[optimum],zero=ticks[(0,0,0,0)],
                           all_warm=ticks[(limit,)*TOP])
    increments = []
    for d in (3,4):
        for r in range(TOP):
            diffs = []
            for v in VECTORS:
                if max(v)<=d and v[r]==d:
                    base = v[:r]+(d-1,)+v[r+1:]
                    diffs.append((ticks[base]-ticks[v])*MS)
            increments.append(dict(depth=d,rank=r,low=min(diffs),mean=mean(diffs),
                                   high=max(diffs),worse=sum(x<0 for x in diffs)))
    return dict(ceiling=rows,marginal=increments,seconds=perf_counter()-start,checked=len(ticks))



def values(engines):
    """Marginal price of pages three and four at each *possible* rank.
    Average over the two profiles and the original 27 surrounding prefixes.
    """
    table = {v:sum(e(v)[0]["ticks"] for e in engines.values()) for v in VECTORS}
    benefit = []
    for r in range(TOP):
        def gain(d):
            return mean(table[v[:r]+(d-1,)+v[r+1:]]-table[v] for v in VECTORS
                        if v[r]==d and max(v[:r]+v[r+1:])<=2)
        benefit.append([gain(d)*MS/len(engines) for d in range(1,CAP+1)])
    return benefit


def ranked(hist,prior,weight,benefit,marginal):
    """Preserve the original ordering for pages 0 and 1. Insert deeper
    candidates by their estimated exposure at historical source ranks.
    """
    rows = []
    for k,base in enumerate(prior):
        count = [hist[r,k]+weight*p for r,p in enumerate(base)]
        total = sum(hist[r,k] for r in range(TOP))+weight*marginal[k]
        scores = [total,.9*total]
        for page in (2,3):
            # Monotone per key, never emit a page without its prefix.
            expected = sum(count[r]*benefit[r][page] for r in range(TOP))
            scores.append(min(scores[-1],expected/6.0))
        rows.extend((-value,k,j) for j,value in enumerate(scores))
    return tuple((k,j) for _,k,j in sorted(rows))


class Tables:
    """Only other prompts train the table, fallback, and prior."""
    def __init__(self,train,weights):
        self.programs = h.Programs(train)
        self.weights = weights
        self.hist = defaultdict(Counter)
        prior = [Counter() for _ in range(s.LAYERS)]
        count = 0
        for seq in train:
            for step in seq[1:]:
                count += 1
                prev = 0
                for i,keys in enumerate(step.layers):
                    pairs = list(enumerate(keys))
                    prior[i].update(pairs)
                    self.hist["fallback",prev,i].update(pairs)
                    if step.input_id in self.programs.post:
                        self.hist["table",step.input_id,i].update(pairs)
                    prev = keys[0]
        self.prior = [[[row[r,k]/count for r in range(TOP)] for k in range(h.KEYS)] for row in prior]
        self.cache = {}

    def order(self,token,i,prev,recent):
        table = token in self.programs.post
        kind = "table" if table else "fallback"
        tag = token if table else prev
        key = kind,tag,i
        if key not in self.cache:
            self.cache[key] = ranked(self.hist[key],self.prior[i],2 if table else 8,
                                     self.weights,self.programs.prior[i])
        row = self.cache[key]
        if not table and recent is not None:
            # Existing recent dispatch uses its previous ordered four keys
            # before table fallback. Use the same rank weights for repeats.
            head = [(k,p) for k in recent[i] for p in (0,1)]
            head += [(recent[i][0],2),(recent[i][1],2),(recent[i][0],3)]
            row = tuple(dict.fromkeys(head+list(row)))
        return row

    def causal(self,seq):
        """Freeze each layer menu before revealing its target route."""
        recent = {}
        for step in seq[1:]:
            token = step.input_id
            tag,last = recent.get(token%h.RECENT,(None,None))
            prev = 0
            rows = []
            for i in range(s.LAYERS):
                rows.append(self.order(token,i,prev,last if tag==token else None))
                prev = step.layers[i][0]
            yield rows
            recent[token%h.RECENT] = token,step.layers


def warm_pages(programs,p,retain):
    n = 63 if retain else 0
    pages = [[0]*h.KEYS for _ in range(s.LAYERS)]
    for i,v in (*programs.order[:h.PINS-n],*p["chosen"]):
        pages[i][v//2] += 1
    if sum(map(sum,pages))!=h.PINS or any(max(row)>2 for row in pages):
        raise ValueError("invalid incoming cache")
    return pages


def slate(order,warm,limit):
    """Use one byte per (key,page). Maximum 48 priority bytes per row.
    Only emit post-input jobs beyond already observed pages.
    """
    chosen = []
    next_page = list(warm)
    checks = 0
    for key,page in order:
        if page>=limit:
            continue
        checks += 1
        if page<next_page[key]:
            continue
        if page!=next_page[key]:
            raise ValueError("prefix gap")
        chosen.append((key,page))
        next_page[key] += 1
        if len(chosen)==h.WIDTH:
            break
    if len(chosen)!=h.WIDTH or checks>48:
        raise ValueError("unpriced capacity")
    return chosen,tuple(next_page),checks


def plan(rows,warm,groups,limit,*,detail=False):
    codes,actions = [],[]
    checks = deep = hits = 0
    for i,(order,pins) in enumerate(zip(rows,warm,strict=True)):
        chosen,depth,work = slate(order,pins,limit)
        keys = groups[i]
        v = tuple(depth[k] for k in keys)
        checks += work
        deep += sum(page>=2 for k,page in chosen)
        hits += sum(depth[k]-pins[k] for k in keys)
        codes.append(v)
        if detail:
            actions.append(chosen)
    return dict(codes=codes,checks=checks,deep=deep,hits=hits,actions=actions)


def oracle(engines):
    """Privileged layer menus with the same warm pages and eight posts."""
    @lru_cache(None)
    def solve(base,limit):
        return min((v for v in VECTORS if max(v)<=limit and sum(v)-sum(base)<=h.WIDTH
                    and all(a>=b for a,b in zip(v,base))),
                   key=lambda v:sum(e(v)[0]["ticks"] for e in engines.values()))
    return solve


def original_codes(p):
    return [tuple(c//3**r%3 for r in range(TOP)) for c in p["codes"]]


def count_traffic(plans,control):
    current = [v for p in plans for v in p["codes"]]
    previous = [v for p in control for v in p["codes"]]
    diffs = [a-b for v,w in zip(current,previous,strict=True) for a,b in zip(v,w)]
    return dict(new=sum(max(0,x) for x in diffs),lost=-sum(min(0,x) for x in diffs),
                net=sum(diffs),deep_issued=sum(p["deep"] for p in plans),
                deep_used=sum(max(0,n-2) for v in current for n in v),
                third=sum(n>=3 for v in current for n in v),fourth=sum(n==4 for v in current for n in v),
                useful=sum(p["hits"] for p in plans),posted=len(current)*h.WIDTH,
                changed=sum(v!=w for v,w in zip(current,previous,strict=True)))


def extra(p,limit):
    # Same list width, static masks, number of matches and remaps. Charge
    # one extra patch per deep request and four depth checks per layer.
    return 0 if limit==2 else h.PATCH*p["deep"]+16*TOP*s.LAYERS


def summarize(values):
    return dict(mean=mean(values),faster=sum(v>0 for v in values),
                slower=sum(v<0 for v in values),p95_penalty=s.summarize([-x for x in values])["p95"])


def run_arm(machine,price,plans,retain,loads,limit,*,privileged=False):
    machine.price = price
    if retain:
        run = machine.score("blend_pair",63,plans,loads=loads)
    else:
        run = machine.score("post",0,plans)
    fees = [0 if privileged else extra(p,limit) for p in plans]
    return dict(gain=[g-cost for g,cost in zip(run["gain"],fees,strict=True)],
                fees=fees,posted=run["drained"],wraps=run["wraps"],peak=run["peak"])


def combine(rows,baseline,wall):
    savings = []
    offsets = []
    prompt = []
    for row,base in zip(rows,baseline,strict=True):
        paired = [(v-w)*MS for v,w in zip(row["gain"],base["gain"],strict=True)]
        prompt.append(mean(paired))
        savings.extend(paired)
        offsets.extend(t*MS for t in row["gain"])
    return dict(vs_matched=summarize(savings),vs_fixed8=mean(offsets),prompt=prompt,
                wall=s.summarize([t-g for t,g in zip(wall,offsets,strict=True)]),
                fee_ms=mean(t*MS for r in rows for t in r["fees"]),
                posted=sum(r["posted"] for r in rows),peak=max(r["peak"] for r in rows),
                wraps=sum(r["wraps"] for r in rows))


def budgets(retain,data):
    # One packed byte still addresses all 24 x 4 pages. The post-input
    # program replaces the original in place. Keep even the extra physical
    # page pointers here, although their slots are already indexed.
    old = data["horizon"]["summary"]["retain" if retain else "static0"]["rdram"]
    extra_bytes = 2*TOP*4+2*h.KEYS*s.LAYERS+128
    if old+extra_bytes>8*h.MIB or h.PINS+h.WIDTH!=len(SLOTS):
        raise ValueError("page or RAM capacity")
    return dict(static=6 if retain else 69,early=63 if retain else 0,temporary=h.WIDTH,
                old=old,extra=extra_bytes,spare=8*h.MIB-old-extra_bytes)


def search(model,samples,engines,data,stats):
    start = perf_counter()
    weights = values(engines)
    perfect = oracle(engines)
    results,steps = {},{}
    metrics = dict(steps=535,vectors=len(VECTORS))
    for retain in (False,True):
        label = "retained" if retain else "fixed"
        traffic = defaultdict(Counter)
        runs = defaultdict(lambda:defaultdict(list))
        for hold,(_,spec,fold) in enumerate(samples):
            tables = Tables([seq for j,seq in enumerate(model.prompts) if j!=hold],weights)
            programs = tables.programs
            seq = model.prompts[hold]
            rows = list(programs.rows(seq))
            orders = list(tables.causal(seq))
            method,n = ("blend_pair",63) if retain else ("static",0)
            old = [h.token_plan(programs.order,row,method,n) for row in rows]
            loads = None
            if retain:
                terminal = h.allocate(programs.order,programs.terminal[method],n)[1]
                loads = h.retained(old,terminal,n)[0]
            warm = [warm_pages(programs,p,retain) for p in old]
            machines = {k:h.Replay(model,fold,spec,k,data) for k in PROFILES}
            for limit in (2,3,4):
                plans = [plan(order,cached,row[-1],limit) for order,cached,row in zip(orders,warm,rows,strict=True)]
                if limit==2:
                    for j,(p,q) in enumerate(zip(plans,old)):
                        if p["codes"]!=original_codes(q) or p["checks"]!=q["checks"]:
                            raise ValueError(f"unchanged cap regression {hold} {j} {label}")
                    baseline = plans
                key = str(limit)
                traffic[key].update(count_traffic(plans,baseline))
                oracle_rows = []
                for p,cached,row in zip(plans,warm,rows,strict=True):
                    vec = [perfect(tuple(layer[k] for k in group),limit) for layer,group in zip(cached,row[-1])]
                    oracle_rows.append(dict(codes=vec,checks=p["checks"]))
                for k,e in machines.items():
                    run = run_arm(e,engines[k],plans,retain,loads,limit)
                    if limit==2:
                        expected = [a["gain"] for a in data["horizon"]["steps"][k] if a["fold"]==hold] if retain else [0]*len(rows)
                        if run["gain"]!=expected:
                            raise ValueError("frozen matched wall changed")
                    runs[key][k].append(run)
                    runs["oracle"+key][k].append(run_arm(e,engines[k],oracle_rows,retain,loads,limit,privileged=True))
        timing = {}
        for key,group in runs.items():
            timing[key] = {}
            for k,rows in group.items():
                wall = [t for fold in data["control"] for t in fold["runs"][k]["wall"]]
                timing[key][k] = combine(rows,runs["2"][k],wall)
        results[label] = dict(traffic=traffic,timing=timing,ram=budgets(retain,data))
        steps[label] = {}
        for k in PROFILES:
            steps[label][k] = {limit:[g for row in runs[limit][k] for g in row["gain"]]
                               for limit in ("2","3","4")}
            for limit in ("3","4"):
                row = timing[limit][k]
                t = traffic[limit]
                if timing["2"][k]["posted"]-row["posted"]!=t["net"]:
                    raise ValueError("descriptor difference disagrees with unique page use")
                metrics[f"{label}_{k}_cap{limit}_gain_ms"] = row["vs_matched"]["mean"]
                row["break_even_ms_per_deep_request"] = row["vs_matched"]["mean"]*535/t["deep_issued"]
            for ref in ("2","3"):
                base = steps[label][k][ref]
                candidate = steps[label][k]["4"]
                timing["4"][k]["vs_"+ref] = summarize([(x-y)*MS for x,y in zip(candidate,base,strict=True)])
        metrics[label+"_pages_saved"] = traffic["4"]["net"]
    for k in PROFILES:
        results["retained"]["timing"]["4"][k]["vs_fixed4"] = summarize(
            [(x-y)*MS for x,y in zip(steps["retained"][k]["4"],steps["fixed"][k]["4"],strict=True)])
    return dict(results=results,profile=stats,weights=weights,seconds=perf_counter()-start,
                metrics=metrics,step_gain_count_vs_fixed8=steps)



def opportunities(model,weights):
    """Select a diagnostic after scoring. Never feed this filter to policy."""
    candidates = []
    prior = []
    vectors = Counter()
    for i,seq in enumerate(model.prompts):
        tables = Tables([t for k,t in enumerate(model.prompts) if k!=i],weights)
        orders = list(tables.causal(seq))
        pins = [[0]*h.KEYS for _ in range(s.LAYERS)]
        for layer,v in tables.programs.order[:h.PINS]:
            pins[layer][v//2] += 1
        sent = 0
        for j,(order,step) in enumerate(zip(orders,seq[1:]),1):
            outcome = step.layers
            p = plan(order,pins,outcome,4,detail=True)
            keys = outcome[0]
            v = p["codes"][0]
            static = [k for k in keys if pins[0][k]]
            if not static:
                vectors[str(v)] += 1
            if (i,j)==(4,21) or (not static and v[0]==4 and v[2:]==(0,0)):
                alternatives = [plan(order,pins,outcome,limit,detail=True) for limit in (2,3)]
                record = dict(fold=i,step=j,token=step.input_id,keys=keys,static=static,
                              start=sent,depths=[q["codes"][0] for q in alternatives+[p]],
                              requests=[q["actions"][0] for q in alternatives+[p]])
                if (i,j)==(4,21):
                    prior.append(record)
                if not static and v[0]==4 and v[2:]==(0,0):
                    candidates.append(record)
            sent += sum(8+40-sum(d) for d in p["codes"])
    return dict(prior=prior,counts=vectors,candidates=candidates)



def fixture(service,pages,depths,base):
    """Trace after the common eight-page observation. Ring starts at zero."""
    hot = [[p for p in pages if p["label"][0]==handoff.RANKS[r] and p["page"]<d]
           for r,d in enumerate(depths)]
    if any([p["page"] for p in row]!=list(range(d)) for row,d in zip(hot,depths)):
        raise ValueError("missing bench page")
    row = simulate(service,depths,slots=[[p["cart"] for p in group] for group in hot],detail=True)
    mask = sum(1<<p["slot"] for group in hot for p in group)
    posts = []
    for event in row["events"]:
        if event["kind"]=="sd":
            sector = handoff.OFFSETS[handoff.RANKS[event["rank"]]]+event["sector"]
            event.update(file_sector=sector,lba=base+sector)
        elif event["kind"]=="post":
            event["first"] += 8
            event["head"] += 8
            event["tail"] = event["first"]+event["jobs"]
            posts.append(event)
        elif event["kind"]=="pi":
            event["head"] += 8
            event["required"] += 8
        elif event["kind"]=="head":
            event["before"] += 8
            event["after"] += 8
    row.update(posts=posts,depths=depths,mask=mask,terminal=8+row["jobs"],carries=len(row["launches"]))
    return row


def freeze(model,samples,engines,data):
    menu = opportunities(model,values(engines))
    chosen, = menu["prior"]
    if chosen["depths"]!=[(2,2,0,0),(3,3,0,0),(4,3,0,0)] or chosen["static"]:
        raise ValueError("changed bench route")
    pages = handoff.landing(dict(slate=chosen["requests"][-1],matches=range(7)),data)
    if [p["cart"] for p in pages]!=SLOTS[-8:]:
        raise ValueError("bench destinations")
    fold = samples[chosen["fold"]][2]
    step = fold["steps"][chosen["step"]-1]
    results = {}
    for index,name in enumerate(PROFILES):
        service = model.services[name]
        costs = model.costs(name)
        window = costs["windows"][0][8]
        proxy = data["proxy"][index]
        if window["ready"]!=8 or window["polls"]!=1:
            raise ValueError("handoff did not finish")
        fixture_start = proxy["stage"]+proxy["post"]+handoff.DEADLINE+service.poll
        prep = (step["lookup"]["table128"]+step["layers"][0]["extra"]["table128"]+
                costs["host"]["table128"][8]+3*h.PATCH+16*TOP)
        cases = {}
        for a,b in ((2,2),(3,2),(4,2),(4,3),(3,3),(2,3)):
            tag = f"A{a}B{b}"
            v = (a,b,0,0)
            run = fixture(service,pages,v,data["file_lba"])
            if run["ticks"]!=engines[name](v,8)[0]["ticks"]:
                raise ValueError("placement drift")
            run.update(fixture=fixture_start+run["ticks"],coupled=window["count"]+prep+run["ticks"])
            cases[tag] = run
            run["gain_count"] = cases["A2B2"]["ticks"]-run["ticks"]
            run["gain_ms"] = run["gain_count"]*MS
        order = [row["mask"] for row in cases.values()]
        if order!=[23,31,95,127,63,55]:
            raise ValueError("mask order")
        results[name] = dict(arms=cases,stage=proxy["stage"],post=proxy["post"],raw=window["jobs"][-1]["raw"],
                             host=prep,fixture_poll=handoff.DEADLINE,coupled_poll=window["first"],
                             poll=service.poll)
    return dict(selected=chosen,pages=pages,counts=menu["counts"],scratch=SCRATCH,
                order=order+order[::-1],
                clock="Count after early HEAD for demand events, absolute ring indices",
                profiles=results)


def evaluate(stream,data,args):
    model,samples = h.setup(stream,data)
    engines = {k:Price(model.services[k]) for k in PROFILES}
    stats = {k:profile(engine) for k,engine in engines.items()}
    if args==["bound"]:
        print(json.dumps(stats))
    elif args==["freeze"]:
        print(json.dumps(freeze(model,samples,engines,data)))
    elif args==["search"]:
        print(json.dumps(search(model,samples,engines,data,stats)))
    else:
        raise ValueError("expected bound or search")
