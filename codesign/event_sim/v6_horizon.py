"""Causal page leases from the previous output projection to v6 expert PI.

The pre-sampling program sees the preceding input and completed routes only.
The post-sampling program remains the .11 table with current warm pages
removed and the same eight new slots per layer. Counts use the .11 clock.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys

from .tinybrain_v6 import LINKED_CONTEXT
from . import buffer_search as bs
from . import v6_discovery as d
from .v6_prefetch import propose, resolve
from .v6_prefetch_table import Table, PATCH, LOOKUP, PROBE, SAVE, classify
from .v6_schedule import LAYERS, TOP, MS, PI_PAGE_BYTES, RING_SLOTS, IDLE_COUNT, memory, summarize
from .v6_schedule import PAGE as PAGE_SECTORS, fragments
from .v6_window import ring_cuts

POOL = "full_usb"
PINS = 69
WIDTH = 8
PAGE = PI_PAGE_BYTES
KEYS = 24


def inputs(root):
    def read(path):
        return json.loads((root/path).read_bytes())
    head = read("pi-full-resident-measured/comparison.json")
    sweeps = []
    for c in head["cases"]:
        if c["mode"]!="adjusted":
            continue
        fragments = [p for b in c["bands"] for p in b["parts"]]
        intervals = [q["launch_lo"]-p["join_hi"] for p,q in zip(fragments,fragments[1:])]
        if not c["ok"] or len(c["bands"])!=250 or len(fragments)!=446:
            raise ValueError("different projection")
        sweeps.append(dict(sweep=c["total"],parts=len(fragments),max_internal_gap=max(intervals),
                           sum_internal_gap=sum(intervals),
                           bytes=sum(p["bytes"] for p in fragments),
                           pi=sum(p["join_hi"]-p["launch_lo"] for p in fragments),
                           last_join=fragments[-1]["join_hi"],compute_end=c["bands"][-1]["compute_hi"]))
    base = read("console-cycle-20261227/search/baseline/full.json")
    control = [f["data"][POOL]["fixed8"] for f in base["folds"]]
    return dict(**d.inputs(root),sweeps=sweeps,control=control)


def setup(stream,data):
    arms,_ = d.read_trace(stream)
    services = [d.Service(**dict(s,pi={int(k):v for k,v in s["pi"].items()}))
                for s in data["services"]]
    model = d.Model(list(arms[8,"free"].values()),services,data["transport"],media=data["media"]["r"],
                    allocation_context=LINKED_CONTEXT)
    samples = []
    for i,spec in enumerate(data["control"]):
        pins,plan = d.control(model,i,POOL,WIDTH)
        if pins!=tuple(spec["pins"]) or plan["methods"]!=spec["plan"]["methods"]:
            raise ValueError("wrong fixed8 layout")
        fold = model.fold(i,pins)
        samples.append((pins,plan,fold))
    return model,samples


def bound(model,samples,data):
    """Favorable route ceiling, not a legal controller. Two prefix pages per
    key is the largest arrangement with the unchanged >=8 observation guard.
    """
    stats = {}
    for s in d.PROFILES:
        costs = model.costs(s)["prefix"]
        oracle = min(costs)
        gaps,available,served = [],[],[]
        base = []
        for i,(pins,plan,fold) in enumerate(samples):
            run = model.replay(fold,plan,s)
            ref = data["reference"][POOL][s][i]
            saved = data["control"][i]["runs"][s]["wall"]
            for tick,layers,fixed,wall in zip(run["ticks"],run["layers"],ref,saved,strict=True):
                if (tick+fixed)*MS != wall:
                    raise ValueError("original .11 time changed")
                warm = sum(sum(a["code"]//3**r%3 for r in range(4)) for a in layers)
                gaps.append(sum(costs[a["code"]]-oracle for a in layers)*MS)
                available.append(2*LAYERS*TOP-warm)
                served.append(warm)
                base.append(wall)
        if len(base)!=535:
            raise ValueError("expected 535 held-out steps")
        stats[s] = dict(wall=summarize(base),extra_pages=summarize(available),
                        served_pages=sum(served),remaining=sum(available),
                        extra_bytes_per_step=mean(available)*PAGE,route_ceiling_ms=summarize(gaps),
                        best_code=costs.index(oracle),count=len(gaps))
    return dict(profiles=stats,sweeps=data["sweeps"],ring=RING_SLOTS)



# Use a full priority order only for the after-sampling table. This is the
# same table128 ranking as .11, with additional entries for duplicate removal.
BUDGETS = (8,16,24,32,48,63)
ORACLES = ("next_input","next_pair")
METHODS = ("previous","transition","recent","last_top","last_pair","blend","blend_pair")+ORACLES
CONTEXT = (2,5,8,11)
MIB = 1<<20
DISPLAY = 320*256*2+64
RECENT = 64


def ordered(groups, prior, weight):
    """One priority row per layer. Never change selected rank order."""
    rows = []
    for i,base in enumerate(prior):
        freq = Counter(k for sample in groups for k in sample[i])
        scores = [freq[k]+weight*p for k,p in enumerate(base)]
        rows.append(tuple(2*k+page for k,page in propose(scores,set(),2*KEYS)))
    return rows


def global_order(groups, prior, *, both=False, weight=2):
    order = []
    for i,base in enumerate(prior):
        count = Counter(k for sample in groups for k in sample[i])
        for k,p in enumerate(base):
            v = count[k]+weight*p
            order.append((-v,i,k,0))
            if both:
                order.append((-.9*v,i,k,1))
    return tuple((i,2*k+page) for _,i,k,page in sorted(order))


def first_pages(routes):
    # Interleave layers so short budgets also cover later layers.
    return tuple((i,2*k) for rank in zip(*routes) for i,k in enumerate(rank))


def frequent(hist):
    return sorted(hist,key=lambda k:(-len(hist[k]),k))[:128]


class Programs:
    """Fit only on entire independent training prompts."""
    def __init__(self, train):
        pairs = [(prev,step) for seq in train for prev,step in zip(seq,seq[1:])]
        outcomes = [s for _,s in pairs]
        prior = [Counter(k for s in outcomes for k in s.layers[i]) for i in range(LAYERS)]
        self.prior = [tuple(row[k]/len(outcomes) for k in range(KEYS)) for row in prior]
        self.order = global_order([],self.prior)
        self.table = Table(outcomes,[set() for _ in range(LAYERS)],128)
        by_input,by_prev,by_last = (defaultdict(list) for _ in range(3))
        neighbors = [defaultdict(list) for _ in range(LAYERS)]
        for prev,s in pairs:
            by_input[s.input_id].append(s.layers)
            by_prev[prev.input_id].append(s.layers)
            by_last[prev.layers[-1][0]].append(s.layers)
            for i in range(1,LAYERS):
                neighbors[i][s.layers[i-1][0]].append(s.layers[i])
        self.post = {t:ordered(by_input[t],self.prior,2) for t in frequent(by_input)}
        self.back = []
        for i,base in enumerate(self.prior):
            layer = []
            for top in range(KEYS):
                counts = Counter(k for row in neighbors[i][top] for k in row)
                scores = [counts[k]+8*p for k,p in enumerate(base)]
                layer.append(tuple(2*k+p for k,p in propose(scores,set(),2*KEYS)))
            self.back.append(layer)
        self.transition = {t:global_order(by_prev[t],self.prior) for t in frequent(by_prev)}
        self.top = {t:global_order(rows,self.prior,weight=8) for t,rows in by_last.items()}
        self.both = {t:global_order(rows,self.prior,both=True,weight=8) for t,rows in by_last.items()}
        # Four byte-score lookups per key. The sum fits in a byte. Ties
        # resolve by layer then key as in the global static order.
        self.blend = {}
        for layer in CONTEXT:
            for top in range(KEYS):
                subset = [s for prev,s in pairs if prev.layers[layer][0]==top]
                freq = Counter((i,k) for s in subset for i,row in enumerate(s.layers) for k in row)
                self.blend[layer,top] = bytes(round(63*(freq[i,k]+8*p)/(len(subset)+8))
                                              for i,row in enumerate(self.prior) for k,p in enumerate(row))
        # This deliberately privileged comparator observes the sampled
        # input ID early. No ground-truth target routes enter the lookup.
        self.next_input = {t:global_order(by_input[t],self.prior) for t in self.post}
        self.next_pair = {t:global_order(by_input[t],self.prior,both=True) for t in self.post}

    def before(self, token, routes, recent):
        history = recent.get(token%RECENT)
        fallback = self.transition.get(token,self.order)
        rows = [self.blend[i,routes[i][0]] for i in CONTEXT]
        votes = sorted((-sum(v),j) for j,v in enumerate(zip(*rows)))
        blend = tuple((j//KEYS,2*(j%KEYS)) for score,j in votes)
        pairs = sorted((score if page==0 else -((-9*score)//10),j,page)
                       for score,j in votes for page in range(2))
        both = tuple((j//KEYS,2*(j%KEYS)+page) for score,j,page in pairs)
        return dict(previous=first_pages(routes), transition=fallback,
                    recent=history[1] if history and history[0]==token else fallback,
                    last_pair=self.both.get(routes[-1][0],self.order),blend=blend,blend_pair=both,
                    last_top=self.top.get(routes[-1][0],self.order))

    def rows(self, seq):
        """Return independent pre/post menus. Never read Prediction.next_id."""
        history = {}
        self.table.recent[:] = b"\xff"*len(self.table.recent)
        for prev,step in zip(seq,seq[1:]):
            eligible = self.before(prev.input_id,prev.layers,history)
            # Sampling boundary. This row is only for the labeled oracle.
            privileged = {m:getattr(self,m).get(step.input_id,self.order) for m in ORACLES}
            selection = self.table.lookup(step.input_id)
            top = 0
            after = []
            for i in range(LAYERS):
                if selection[0]=="table":
                    row = self.post[step.input_id][i]
                else:
                    row = self.back[i][top]
                    if selection[0]=="recent":
                        start = selection[1]+2+i*TOP
                        known = self.table.recent[start:start+TOP]
                        row = tuple(dict.fromkeys([v for k in known for v in (2*k,2*k+1)]+list(row)))
                after.append(row)
                top = step.layers[i][0]
            yield eligible,privileged,after,step.layers
            self.table.remember(step.input_id,step.layers)
            history[prev.input_id%RECENT] = (prev.input_id,first_pages(step.layers))
        self.terminal = self.before(seq[-1].input_id,seq[-1].layers,history)


def allocate(order, offered, n):
    static = frozenset(order[:PINS-n])
    chosen = []
    if n:
        for group in (offered,order):
            for v in group:
                if len(chosen)==n:
                    break
                if v not in static and v not in chosen:
                    chosen.append(v)
    warm = static.union(chosen)
    if len(warm)!=PINS or any(v&1 and (i,v-1) not in warm for i,v in chosen):
        raise ValueError("invalid prefix allocation")
    return static,chosen


def token_plan(order, menus, method, n, *, detail=False):
    """Storage becomes usable after observed HEAD, never on raw completion."""
    before,privileged,after,groups = menus
    if method not in METHODS and (method not in ("static","static_pair") or n):
        raise ValueError("unknown horizon policy")
    offered = privileged[method] if method in ORACLES else before.get(method,())
    static,chosen = allocate(order,offered,n)
    warm = static.union(chosen)
    pages = [set() for _ in range(LAYERS)]
    second = [[] for _ in range(LAYERS)]
    for layer,val in warm:
        if val&1:
            second[layer].append((val//2,1))
        else:
            pages[layer].add(val//2)
    codes = []
    cross_hit = static_hit = post_hit = checks = 0
    used = set()
    rows = []
    for i,(seq,keys) in enumerate(zip(after,groups,strict=True)):
        program = []
        for v in seq:
            checks += 1
            if (i,v) not in warm:
                program.append(v)
            if len(program)==WIDTH:
                break
        if len(program)!=WIDTH:
            raise ValueError("too few distinct post-input pages")
        code,mask = resolve(second[i]+[divmod(v,2) for v in program],pages[i],keys)
        mask >>= len(second[i])
        hit = {k for k in keys if k in pages[i]}
        permanent = sum((i,2*k) in static for k in hit)
        cross_hit += len(hit)-permanent
        for k,_ in second[i]:
            if k in hit:
                used.add((i,2*k+1))
                if (i,2*k+1) in static:
                    static_hit += 1
                else:
                    cross_hit += 1
        static_hit += permanent
        post_hit += mask.bit_count()
        codes.append(code)
        used.update((i,2*k) for k in hit)
        used.update((i,v) for j,v in enumerate(program) if mask>>j&1)
        if detail:
            rows.append(dict(layer=i,static=sorted(k for k in pages[i] if (i,2*k) in static),
                             post=program,keys=keys,code=code,mask=mask))
    if len(used)!=static_hit+post_hit+cross_hit:
        raise ValueError("duplicate page credit")
    return dict(codes=tuple(codes),cross=cross_hit,static=static_hit,post=post_hit,
                checks=checks,used=used,chosen=chosen,rows=rows)


def footprint(method,n):
    # Base fixed8 has 128+24 post rows at width 8 per layer. Store the
    # expanded order for exact backfill. Critical arrays are byte or u16.
    if not n:
        return 2*KEYS*LAYERS if method=="static_pair" else 0
    expanded = (128+KEYS)*LAYERS*(2*KEYS-WIDTH)
    table = {"last_top":KEYS*n*2, "last_pair":KEYS*n*2+2*KEYS*LAYERS,
              "blend":len(CONTEXT)*KEYS*KEYS*LAYERS+2048,
              "blend_pair":len(CONTEXT)*KEYS*KEYS*LAYERS+4096+2*KEYS*LAYERS, "previous":0,
              "transition":128*(2+n*2), "recent":128*(2+n*2)+RECENT*(2+LAYERS*TOP),
              "next_input":128*(2+n*2),"next_pair":128*(2+n*2)+2*KEYS*LAYERS}[method]
    return expanded+table+4*LAYERS+8*n+PINS*2+1024


def leases(method,n,ram):
    """All cross pages stay reserved through the last layer. A second
    independent eight-page bank becomes reusable after each demand drain.
    """
    leases = [bs.Lease("cart",0,26,PINS-n),bs.Lease("ram",0,26,ram+DISPLAY+footprint(method,n))]
    if n:
        leases += [bs.Lease("cart",0,26,n),bs.Lease("ring",0,1,n)]
    return tuple(leases)


def select_menu(prices,ram):
    choices = [bs.Option(key,cost,leases(*key,ram)) for key,cost in prices.items()]
    bands = [choices]
    for i in range(LAYERS):
        begin = 1+2*i
        bands.append([bs.Option(i,0,(bs.Lease("cart",begin,begin+2,WIDTH),
                                     bs.Lease("ring",begin,begin+1,WIDTH),
                                     bs.Lease("ring",begin+1,begin+2,12)))])
    return bs.optimize(bands,dict(cart=len(memory(False)[1]),ram=8*MIB,ring=RING_SLOTS)).choices[0].name


def fees(method,n,checks,*,terminal=False):
    if not n:
        return 16*checks if method=="static_pair" else 0
    probe = 8*PROBE if method in ("transition","recent")+ORACLES else LOOKUP
    if method.startswith("blend"):
        probe += 64*KEYS*LAYERS+16*256  # sum, bucket, scan
    if method=="blend_pair":
        probe += 32*KEYS*LAYERS
    # In addition to .11, conservatively charge one tag lookup, n patches,
    # a direct-mapped history update and a bitmap test per program entry.
    return (probe+n*PATCH+(SAVE if method=="recent" else 0)+
            (0 if terminal else n*PATCH+checks*16))


def head(service,data,n,stress=0):
    """Extrapolate the .9 jumping list. Price one legal poll after the sweep."""
    if not n:
        return dict(raw=0,slack=0,extra=0,pressure=0,post=0,drain=0,poll=0)
    if not 1<=n<=RING_SLOTS:
        raise ValueError("one publication cannot exceed the ring")
    samples = data["media"]["j"][service.name]["8"]
    sweep = data["sweeps"][d.PROFILES.index(service.name)]
    groups,rem = divmod(n,8)
    # Repeat the recorded A/F calendar including all card starts, separating
    # the TAIL-to-raw intervals from the price of issuing a longer list.
    media = groups*samples[-1]+(samples[rem-1] if rem else 0)
    raw = ceil(2*stress/MS)+ceil(media*(1+stress*.1))
    slack = sweep["sweep"]-raw-service.visibility
    period = service.poll+IDLE_COUNT
    drain = max(0,ceil((-slack-service.poll//2)/period))*period
    # One TAIL. Conservatively budget a 10-job stage+post bracket for
    # every started eight descriptors. No release until after the sweep.
    post = ceil(n/8)*service.post[0]
    pressure = ceil(min(media*(1+stress*.1),sweep["pi"])*stress*.01)
    return dict(raw=raw,slack=slack,post=post,poll=service.poll,pressure=pressure,
                drain=drain,extra=post+service.poll+drain+pressure)


def issue(price,codes,first,n,wrap_cost,*,detail=False):
    """Return changed costs only. Normal post-input body stays in fixed8."""
    if not 0<=n<=RING_SLOTS:
        raise ValueError("ring capacity")
    sent = first
    cost = wraps = 0
    records = []
    peak = max(n,WIDTH)
    if n:
        cuts = ring_cuts(sent,n)
        wraps += int(len(cuts)>1)
        cost += (len(cuts)-1)*wrap_cost
        sent += n
        if detail:
            records.append(dict(stage="head",first=first,cuts=cuts,observed=sent))
    for i,code in enumerate(codes):
        cuts = ring_cuts(sent,WIDTH)
        wraps += int(len(cuts)>1)
        cost += (len(cuts)-1)*wrap_cost
        sent += WIDTH
        run,split = price(code,sent)
        wraps += split
        cost += run["ticks"]
        peak = max(peak,run["peak"])
        if detail:
            posts = [dict(first=sent+start,actual_head=sent+seen,jobs=jobs,
                          ack=ack,band=band,cuts=ring_cuts(sent+start,jobs))
                     for start,jobs,seen,ack,band in run["posts"]]
            records.append(dict(layer=i,cuts=cuts,post_input_head=sent,
                                demand=posts,drained=sent+run["jobs"]))
        sent += run["jobs"]
    return cost,sent,wraps,peak,records


def patch_slots(live, target, n):
    """After final PI join, preserve the intersection in its original slots.
    Publish only missing pages. Never overwrite a retained source.
    """
    wanted = set(target)
    if len(wanted)!=n:
        raise ValueError("wrong page count")
    slots = {p:j for p,j in live.items() if p in wanted}
    vacant = iter(sorted(set(range(n))-set(slots.values())))
    missing = []
    for p in target:
        if p not in slots:
            slots[p] = next(vacant)
            missing.append(p)
    return slots,missing


def retained(plans,terminal,n):
    """Causal overwrite plan including one terminal attempt."""
    live = {}
    loads = []
    used = set()
    newly_used = 0
    useful_lifetimes = 0
    for p in [t["chosen"] for t in plans]+[terminal]:
        live,missing = patch_slots(live,p,n)
        used.intersection_update(live)
        if len(loads)<len(plans):
            hits = plans[len(loads)]["used"].intersection(live)
            newly_used += len(hits.intersection(missing))
            useful_lifetimes += len(hits-used)
            used.update(hits)
        loads.append(len(missing))
    return loads,newly_used,useful_lifetimes


class Replay:
    """One fold and service. Reuse the legal .11 whole-band demand graph."""
    def __init__(self,model,fold,plan,s,data):
        self.s = s
        self.service = model.services[s]
        self.data = data
        self.wrap = model.wrap_cost
        self.price = model._demand(s,"band")
        baseline = model.replay(fold,plan,s)
        self.ram = baseline["rdram"]
        self.baseline = []
        sent = 0
        for layers in baseline["layers"]:
            codes = tuple(a["code"] for a in layers)
            cost,sent,_,_,_ = issue(self.price,codes,sent,0,self.wrap)
            self.baseline.append((cost,codes))
        if sent!=baseline["observed"]:
            raise ValueError("ring origin changed")

    def score(self,method,n,plans,*,loads=None,detail_at=None):
        scan = n*64 if loads is not None else 0
        if loads is None:
            loads = [n]*(len(plans)+1)
        if len(loads)!=len(plans)+1 or any(not 0<=k<=n for k in loads):
            raise ValueError("invalid publication counts")
        prices = {k:head(self.service,self.data,k) for k in set(loads)}
        sent = wraps = peak = 0
        samples,raw,host = [],[],[]
        records = []
        for j,(p,(control,codes)) in enumerate(zip(plans,self.baseline,strict=True)):
            if method=="static" and p["codes"]!=codes:
                raise ValueError(f"control changed at {j}")
            k = loads[j]
            t,sent,w,depth,events = issue(self.price,p["codes"],sent,k,self.wrap,detail=j==detail_at)
            if events:
                records = events
            peak = max(peak,depth)
            wraps += w
            host.append(fees(method,n,p["checks"])+prices[k]["extra"]+scan)
            raw.append(control-t)
            samples.append(control-t-host[-1])
        # EOS is unknown at the last launch, even for an all-wrong list.
        end = 0
        if n:
            k = loads[-1]
            split = int(k>0 and len(ring_cuts(sent,k))>1)
            end = fees(method,n,0,terminal=True)+prices[k]["extra"]+split*self.wrap+scan
            sent += k
            wraps += split
            samples[-1] -= end
        return dict(gain=samples,raw=raw,host=host,wraps=wraps,peak=peak,loads=loads,
                    terminal=end,drained=sent,records=records)


def partition(plans,control):
    return dict(new=sum(len(p["used"]-q["used"]) for p,q in zip(plans,control,strict=True)),
                lost=sum(len(q["used"]-p["used"]) for p,q in zip(plans,control,strict=True)),
                cross=sum(p["cross"] for p in plans),static=sum(p["static"] for p in plans),
                post=sum(p["post"] for p in plans))


def label(key):
    return key[0]+str(key[1])


def summarize_runs(runs,base):
    gains = [t*MS for r in runs for t in r["gain"]]
    return dict(gain_ms=mean(gains),before_host_ms=mean(t*MS for r in runs for t in r["raw"]),
                wall_ms=summarize([t-g for t,g in zip(base,gains,strict=True)]),
                per_prompt=[mean(r["gain"])*MS for r in runs],faster=sum(g>0 for g in gains),
                slower=sum(g<0 for g in gains), added_p95=summarize([-g for g in gains])["p95"],
                posted=sum(r["drained"] for r in runs),peak=max(r["peak"] for r in runs),
                wraps=sum(r["wraps"] for r in runs),terminal_ms=sum(r["terminal"] for r in runs)*MS)


def choices():
    return [("static",0)]+[(m,n) for n in BUDGETS for m in METHODS]


def fixed_pair_order(programs):
    """Counterfactual with the same six pins and 63 permanent priority slots."""
    prior = global_order([],programs.prior,both=True)
    _,rest = allocate(programs.order,prior,RING_SLOTS)
    return programs.order[:PINS-RING_SLOTS]+tuple(rest)


def choose(model,hold,ram,data):
    """Select on six inner holdouts. No outer prompt participates in fitting.
    Rank cheaply on no-wrap demand tables. Actual scores include ring phase.
    """
    keys = [key for key in choices() if key[0] not in ORACLES]
    costs = [model.costs(s)["prefix"] for s in d.PROFILES]
    combined = [sum(row) for row in zip(*costs)]
    total = Counter()
    for j,seq in enumerate(model.prompts):
        if j==hold:
            continue
        programs = Programs([t for k,t in enumerate(model.prompts) if k not in (j,hold)])
        rows = list(programs.rows(seq))
        for key in keys:
            method,n = key
            total[key] += len(seq)*sum(head(model.services[s],data,n)["extra"] for s in d.PROFILES)
            total[key] += len(costs)*fees(*key,0,terminal=True)
            for row in rows:
                p = token_plan(programs.order,row,method,n)
                total[key] += sum(combined[code] for code in p["codes"])+len(costs)*fees(*key,p["checks"])
    return select_menu(total,ram),{label(k):v for k,v in total.items()}


def trace(programs,plans,n,replay,index):
    layout,slots = memory(False)
    def entry(pair,j):
        i,k = pair
        return dict(layer=i,key=k//2,page=k%2,cart=slots[j])
    live = {}
    for p in plans[:index+1]:
        live,missing = patch_slots(live,p["chosen"],n)
    example = dict(cold_scratch=layout["cold_scratch"],
                static=[entry(pair,j) for j,pair in enumerate(programs.order[:PINS-n])],
                retained=[entry(pair,PINS-n+j) for pair,j in live.items() if pair not in missing],
                early=[entry(pair,PINS-n+live[pair]) for pair in missing],reusable=slots[PINS:],
                layers=plans[index]["rows"],events=replay["records"])
    # Materialize the first routed layer. Include each local cold fence
    # and its absolute descriptor boundary, even for a split logical band.
    layer = example["layers"][0]
    sources = {(r["key"],r["page"]):r["cart"] for name in ("static","early","retained")
               for r in example[name] if r["layer"]==0}
    sources.update((divmod(v,2),slots[PINS+j]) for j,v in enumerate(layer["post"]))
    start = example["events"][-LAYERS]["post_input_head"]
    example["first_layer_pi"] = []
    for rank,key in enumerate(layer["keys"]):
        size = layer["code"]//3**rank%3
        hot = [sources[key,j] for j in range(size)]
        parts = fragments(size*PAGE_SECTORS,hot or 0,layout["cold_scratch"][0])
        example["first_layer_pi"].append(dict(key=key,hot=hot,first=start,bands=[
            [dict(cart=a,size=b,required=start+f if f else None) for a,b,f in band] for band in parts]))
        start += 10-size
    if start!=example["events"][-LAYERS]["drained"]:
        raise ValueError("PI mapping does not match publication")
    return example


def retained_scores(runs,service,data,s,row):
    """Pair all stress arms by held prompt and step, including terminal waste."""
    steps = [dict(fold=i,step=j+1,reads=run["loads"][j],
                  terminal=run["loads"][-1] if j+1==len(run["gain"]) else 0,
                  gain=ticks) for i,run in enumerate(runs) for j,ticks in enumerate(run["gain"])]
    for level in (1,2):
        delta = {k:head(service,data,k,level)["extra"]-head(service,data,k)["extra"]
                 for k in range(RING_SLOTS+1)}
        base = [t for fold in data["control"] for t in fold["runs"][s+d.STRESS[level]]["wall"]]
        gains = []
        for step in steps:
            value = step["gain"]-delta[step["reads"]]-delta[step["terminal"]]
            step[f"gain_{level*10}"] = value
            gains.append(value*MS)
        if abs(mean(gains)-row[f"gain_{level*10}_ms"])>1e-8:
            raise ValueError("unbalanced stress price")
        row[f"stress_{level*10}"] = dict(wall_ms=summarize([t-g for t,g in zip(base,gains,strict=True)]),
                                         slower=sum(g<0 for g in gains),
                                         added_p95=summarize([-g for g in gains])["p95"])
    return steps


def search(model,samples,data):
    bounds = bound(model,samples,data)
    summary = {}
    training = []
    selected = []
    detail = {}
    usage = []
    labels = classify(model.prompts)
    steps = {}
    runs = defaultdict(lambda:defaultdict(list))
    counts = defaultdict(Counter)
    budgets = defaultdict(list)
    stress = defaultdict(Counter)
    for i,(_,plan,fold) in enumerate(samples):
        engines = {s:Replay(model,fold,plan,s,data) for s in d.PROFILES}
        ram = max(e.ram for e in engines.values())
        key,inner = choose(model,i,ram,data)
        selected.append(label(key))
        training.append(inner)
        programs = Programs([seq for j,seq in enumerate(model.prompts) if j!=i])
        rows = list(programs.rows(model.prompts[i]))
        control = [token_plan(programs.order,row,"static",0) for row in rows]
        for method,n in choices()+[("static_pair",0)]:
            candidate = method,n
            name = label(candidate)
            example = 20 if i==4 and candidate==key else None
            order = fixed_pair_order(programs) if method=="static_pair" else programs.order
            plans = [token_plan(order,row,method,n,detail=j==example)
                     for j,row in enumerate(rows)] if method!="static" else control
            traffic = partition(plans,control)
            traffic["issued"] = (len(plans)+1)*n
            names = [name]+(["selected"] if candidate==key else [])
            for tag in names:
                counts[tag].update(traffic)
                budgets[tag].append(ram+DISPLAY+footprint(method,n))
            if candidate==key:
                terminal = allocate(programs.order,programs.terminal.get(method,()),n)[1]
                loads,newly_used,useful = retained(plans,terminal,n)
                usage.extend(loads)
                counts["retain"].update(dict(traffic,issued=sum(loads),fresh_hits=newly_used,
                                             used_during_lifetime=useful,terminal=loads[-1]))
                budgets["retain"].append(budgets["selected"][-1]+2*KEYS*LAYERS+2*PINS)
            for s,e in engines.items():
                result = e.score(method,n,plans)
                if candidate==key:
                    kept = e.score(method,n,plans,loads=loads,detail_at=example)
                    runs["retain"][s].append(kept)
                    if example is not None:
                        detail[s] = trace(programs,plans,n,kept,example)
                        detail[s]["window"] = head(e.service,data,loads[example])
                    for level in (1,2):
                        for count,freq in Counter(loads).items():
                            extra = head(e.service,data,count,level)["extra"]-head(e.service,data,count)["extra"]
                            stress["retain"][s,level] += freq*extra
                for tag in names:
                    runs[tag][s].append(result)
                    for level in (1,2):
                        extra = head(e.service,data,n,level)["extra"]-head(e.service,data,n)["extra"]
                        stress[tag][s,level] += (len(plans)+1)*extra
    for name,run in runs.items():
        traffic = counts[name]
        traffic["waste"] = traffic["issued"]-traffic.get("used_during_lifetime",traffic["cross"])
        traffic["net"] = traffic["new"]-traffic["lost"]
        if sum(traffic[k] for k in ("static","cross","post"))!=bounds["profiles"][d.DEFAULT]["served_pages"]+traffic["net"]:
            raise ValueError("mismatched page partition")
        timing = {}
        for s in d.PROFILES:
            base = [t for fold in data["control"] for t in fold["runs"][s]["wall"]]
            timing[s] = row = summarize_runs(run[s],base)
            if name in ("selected","retain","next_input63","next_pair63"):
                groups = defaultdict(list)
                for (_,_,lead,seen),value in zip(labels,(g*MS for r in run[s] for g in r["gain"]),strict=True):
                    groups["lead" if lead!="suffix" else "suffix"].append(value)
                    groups[seen].append(value)
                row["groups"] = {k:dict(steps=len(v),mean_gain_ms=mean(v)) for k,v in groups.items()}
            for level in (1,2):
                row[f"gain_{level*10}_ms"] = row["gain_ms"]-stress[name][s,level]*MS/len(base)
            if name=="retain":
                steps[s] = retained_scores(run[s],model.services[s],data,s,row)
        summary[name] = dict(traffic=traffic,timing=timing,rdram=max(budgets[name]))
    timing = {s:{n:[head(model.services[s],data,n,j) for j in range(3)]
                 for n in BUDGETS} for s in d.PROFILES}
    metrics = dict(steps=535,control_pages=counts["static0"]["static"]+counts["static0"]["post"],
                   net_pages=counts["selected"]["net"],ram=summary["retain"]["rdram"])
    for s in d.PROFILES:
        metrics[s+"_gain_ms"] = summary["selected"]["timing"][s]["gain_ms"]
        metrics[s+"_stress20_gain_ms"] = summary["selected"]["timing"][s]["gain_20_ms"]
        metrics[s+"_retain_gain_ms"] = summary["retain"]["timing"][s]["gain_ms"]
        metrics[s+"_retain_stress20_gain_ms"] = summary["retain"]["timing"][s]["gain_20_ms"]
    metrics["retain_reads"] = counts["retain"]["issued"]
    if max(row["rdram"] for row in summary.values())>8*MIB:
        raise ValueError("exceeded RDRAM")
    return dict(bounds=bounds,head=timing,summary=summary,selected=selected,inner_total=training,
                retained_loads=Counter(usage),trace=dict(fold=4,step=21,method=selected[4],profiles=detail),
                steps=steps,
                metrics=metrics)



def study(stream,data,mode):
    model,samples = setup(stream,data)
    if mode=="bound":
        return bound(model,samples,data)
    return search(model,samples,data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--mode",choices=["bound","search"],default="search")
    args = parser.parse_args()
    print(json.dumps(study(sys.stdin,inputs(args.root),args.mode)))


if __name__=="__main__":
    main()
