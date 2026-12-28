"""Iterative c128 cache placement over the existing linked-token clocks.

The linked scorer supplies position costs with all queues, early jobs, and
head/attention overlap. Only the expert window is replayed for RDRAM hits.
Every hit retains the logical SD list and all visibility and release fences.
An expert line is filled directly on the ordinary first PI, never by an
uncharged copy. Cold state is explicit at every prompt boundary.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict, OrderedDict
from dataclasses import dataclass, asdict
from functools import cache
from itertools import product
import json
from math import ceil
from multiprocessing import get_context
from platform import node
from statistics import mean
from time import perf_counter

from . import v6_linked_token as linked
from . import v6_event_trial as trial
from .v6_pi_lookahead import geometry
from .v6_schedule import BANDS, BUNDLE, PAGE, SECTOR, MS, TOP, LAYERS

BASE = 3 << 20
DECODE = 699360
STAGE = 53248
CONTROLLER = 4096
LINE_META = 16
LINE_LIMIT = 128  # Remaining 2 KiB for descriptor shadow, index and state.
TAG_BASE = 0x8032B000
POOL_BASE = TAG_BASE+CONTROLLER
PROMPT_BASE = 0x80043000
SECTOR_GUARD = 512
# Before first TAIL, while choosing which cold PI slots to address.
# Per line checks / direct fill registration / read-only invalidation.
LOOKUP = 128
FILL = 256
EVICT = 64
DONORS = ("resident1","resident6")
DEFAULT_ISSUE = (0,"av_exit")
OBJECTS = ("band", "page", "expert")
REPLACEMENTS = ("static", "layer", "global", "admit")
STATE = None


def trace(src):
    """Preserve route ownership and the causal descriptor cursor at each layer."""
    result = []
    for (prompt,step),r in zip(src["positions"],src["route_details"],strict=True):
        if r["prefill"]+step+1>128 or (step==1)!=r["prompt_start"]:
            raise ValueError("invalid prompt boundary")
        result.append([prompt,step,[[layer["keys"],layer["depths"],
                                     (layer["first_early"]+8)%64] for layer in r["layers"]]])
    return result


def inputs(root, tag):
    """Load the paired linked run and the same component donors once."""
    if tag not in {"q8-matched","v8-matched","q8-free","v8-free","v8-matched-slow",
                   "v8-matched-padded","v8-ares-unpack","v8-ares-fused"}:
        raise ValueError("unknown linked source")
    read = lambda p: json.loads(p.read_bytes())
    folder = root/"console-cycle-20261227"/"search"
    linked_run = read(folder/"c128"/"linked"/(tag+".json"))
    mixed = tag.startswith("v8")
    layout = linked.layout(read(root.parent/"v6-weight-c128-20261227"/"layout"/"layout.json")) if mixed else None
    table = read(folder/"event-cost"/"schedule.json")
    event = trial.inputs(root)
    prediction = read(root/"projection-issue-20261227"/"full"/"fixed"/"measured"/"comparison.json")
    mirrors = [c for c in prediction["cases"] if c["mode"]=="p" and c["ok"]]
    if len(mirrors)!=2:
        raise ValueError("two P sweeps required")
    # No training on the scored free continuations.
    training = (read(folder/"c128"/"linked"/(tag[:2]+"-matched.json"))
                if tag.endswith("-free") else linked_run)
    series = {}
    for key,rows in linked_run["results"].items():
        series[key] = {arm:cost["positions_ms"] for arm,cost in rows.items()
                       if "_head0_" in arm or
                       (arm.startswith("wo0_av_exit_") and arm.endswith("_p0"))}
    return dict(tag=tag,layout=layout,positions=trace(linked_run),training=trace(training),
                readahead=read(folder/"c128"/"readahead"/"evidence.json")[tag[:2]],
                mirrors=mirrors,results=series,masks=table["masks"],donors=event["donors"],
                range_ledger=event["ledger"]["range"],sizing=linked_run["sizing"])


def extent(unit, local, start, size):
    if unit=="band":
        return local==0
    if unit=="page":
        if start<PAGE and start+size//SECTOR>PAGE:
            raise ValueError("PI transfer straddles cached page")
        return start<PAGE
    if unit!="expert":
        raise ValueError(unit)
    return True


@cache
def shapes(unit, kind):
    """One direct line. Each PI fragment has its own aligned destination."""
    q8 = kind==0
    layer = dict(gate=432,up=432,down=kind)
    position = payload = 0
    _, bands = geometry((0,0,0,0),None)
    fragments = []
    for i,(_,parts) in enumerate(bands[:BANDS]):
        for addr,n,_,off in parts:
            if not extent(unit,i,off,n):
                continue
            at = off*SECTOR
            wire = n if q8 else 2*ceil((linked.packed_at(at+n,layer)-linked.packed_at(at,layer))/2)
            position = ceil(position/16)*16
            fragments.append((off,n,position,wire))
            position += wire
            payload += wire
    return ceil(position/16)*16,payload,tuple(fragments)


def kinds(data):
    return tuple(v["down"] for v in data["layout"]) if data["layout"] else (0,)*LAYERS


def footprints(data,unit):
    return tuple(shapes(unit,k)[0] for k in kinds(data))


def priority(positions):
    """Fit immutable frequency ranks excluding the complete scored prompt."""
    allkeys = list(product(range(LAYERS),range(24)))
    by_fold = defaultdict(Counter)
    total = Counter()
    for fold,_,layers in positions:
        for layer,(keys,_,_) in enumerate(layers):
            by_fold[fold].update((layer,k) for k in keys)
    for row in by_fold.values():
        total.update(row)
    return {fold:tuple(sorted(allkeys,key=lambda k:(own[k]-total[k],k)))
            for fold,own in by_fold.items()}


class Lines:
    """Lock hits and direct fills for the whole four-rank consumer.

    Bypass when all slots are live. Evictions need no writeback. Global
    LRU uses a fixed stride and per-layer sets can use their own stride.
    """
    def __init__(self, replacement, budget, sizes, ranks, log=None):
        self.mode = replacement
        self.pin = set()
        self.data = [OrderedDict() for _ in range(LAYERS)]
        self.limits = [0]*LAYERS
        self.slack = budget
        self.log = log
        self.frequencies = [bytearray(24) for _ in range(LAYERS)]
        self.age = [0]*LAYERS
        limit = LINE_LIMIT
        if replacement=="static":
            for i,k in ranks:
                if self.slack >= sizes[i] and len(self.pin)<limit:
                    self.pin.add((i,k))
                    self.slack -= sizes[i]
        elif replacement=="global":
            self.limits[0] = min(budget//max(sizes),limit)
            self.slack -= self.limits[0]*max(sizes)
        elif replacement in ("layer","admit","exposure"):
            order = list(dict.fromkeys(i for i,_ in ranks))
            for _ in range(24):
                if self.slack<min(sizes):
                    break
                for i in order:
                    if sizes[i]<=self.slack and sum(self.limits)<limit:
                        self.limits[i] += 1
                        self.slack -= sizes[i]
        else:
            raise ValueError("unknown replacement")
        self.capacity = len(self.pin)+sum(self.limits)
        if log is not None:
            self.pin_slots = {key:slot for slot,key in enumerate(sorted(self.pin))}
            self.starts = [sum(self.limits[:i]) for i in range(LAYERS)]

    def step(self,layer,keys,step=None,depths=None):
        if len(set(keys))!=TOP:
            raise ValueError("rank group must have four distinct keys")
        index = 0 if self.mode=="global" else layer
        rows = self.data[index]
        limit = self.limits[index]
        queries = tuple((layer,key) for key in keys)
        hits = fills = evicted = 0
        self.extra = 0
        if self.mode in ("admit","exposure"):
            weighted = self.mode=="exposure"
            if weighted and (depths is None or len(depths)!=TOP):
                raise ValueError("exposure requires current dispatch depths")
            # TinyLFU-style admission with an exact byte count per candidate.
            # Age every 16 complete visits, with no future routing information.
            counts = self.frequencies[layer]
            if self.age[layer]==16:
                for j in range(24):
                    counts[j] >>= 1
                self.extra += 24*12
                self.age[layer] = 0
            self.age[layer] += 1
            for r,key in enumerate(keys):
                # An initial or cold first band cannot use a warm rank bridge.
                # Give it four votes. The decayed byte saturates below 128.
                counts[key] += 4 if weighted and (r==0 or depths[r]==0) else 1
            self.extra += TOP*24
            if weighted:
                self.extra += TOP*6
        for r,key in enumerate(queries):
            if key in rows:
                hits |= 1<<r
                if self.log is not None:
                    rows[key][4] += 1
                    rows[key][5] = step
                rows.move_to_end(key)
        for r,key in enumerate(queries):
            if (hits>>r)&1:
                continue
            slot = None
            if self.mode=="static":
                if key not in self.pin:
                    continue
                if self.log is not None:
                    slot = self.pin_slots[key]
            elif len(rows)==limit:
                old = next((t for t in rows if t not in queries),None)
                if old is None:
                    continue
                if self.mode in ("admit","exposure") and counts[old[1]]>=counts[key[1]]:
                    continue
                if self.log is not None:
                    rows[old][6] = step
                    slot = rows[old][7]
                del rows[old]
                evicted += 1
            record = None
            if self.log is not None:
                if slot is None:
                    slot = self.starts[index]+len(rows)
                record = [layer,key[1],step,r,0,None,None,slot]
                self.log.append(record)
            rows[key] = record
            fills |= 1<<r
        if hits & fills or (self.mode!="static" and len(rows)>limit):
            raise ValueError("line lifetime overlap")
        return hits,fills,evicted


def line_clock(data, donor, unit):
    """Replace demand at the original layer anchor, including displaced waits."""
    timing = trial.fit(data["range_ledger"],continuous=True)
    service = next(trial.idle.prices(x,"phase")[0] for x in data["donors"]
                   if trial.idle.prices(x,"phase")[0].name==donor)
    mixed = data["layout"]
    kind = kinds(data)
    tag = data["tag"]
    debit = {"v8-ares-unpack":976,"v8-ares-fused":2544}.get(tag,0)

    @cache
    def model(d, which):
        layer = mixed[kind.index(which)] if mixed else None
        return linked.expert_model(service,timing,d,layer,slow=tag.endswith("-slow"),
                                   compact_sd=not tag.endswith("-padded"),tile_debit=debit)

    @cache
    def ticks(d,split,which,hits):
        sd,clock,wire = model(d,which)
        task = trial.task(d,data["masks"][trial.index(d)],"range",split)
        def hit(i,off,size):
            return bool((hits>>(i//BANDS))&1) and extent(unit,i%BANDS,off,size)
        row = trial.simulate(sd,**task,timing=clock,fast_idle=True,transport=wire,
                             resident=hit if hits else None)
        if row["stats"].get("resident_bytes",0)!=hits.bit_count()*shapes(unit,which)[1]:
            raise ValueError("cache hit byte count disagrees with logical fragments")
        return (row["ticks"],row["stats"]["exposed"],row["stats"].get("idle_wait",0),
                row["stats"]["work"])

    @cache
    def gain(i,d,first,hits):
        split = trial.idle.phase_cuts(d)[first]
        old = ticks(d,split,kind[i],0)
        new = ticks(d,split,kind[i],hits)
        return tuple(a-b for a,b in zip(old,new,strict=True))

    return gain


def replay_lines(positions, ranks, sizes, payloads, policy, budget, clocks):
    totals = Counter()
    capacities = {}
    gains = {name:[] for name in clocks}
    for fold,step,layers in positions:
        if step==1:
            tags = Lines(policy,budget,sizes,ranks[fold])
            capacities[fold] = (tags.capacity,tags.slack)
        win = dict.fromkeys(clocks,0)
        for i,(keys,d,first) in enumerate(layers):
            hits,fills,evictions = tags.step(i,keys)
            charge = TOP*LOOKUP+fills.bit_count()*FILL+evictions*EVICT+tags.extra
            totals["bypasses"] += TOP-hits.bit_count()-fills.bit_count()
            totals["lookup_fill_count"] += charge
            totals["hits"] += hits.bit_count()
            totals["fills"] += fills.bit_count()
            totals["evictions"] += evictions
            totals["hit_bytes"] += hits.bit_count()*payloads[i]
            totals["fill_bytes"] += fills.bit_count()*payloads[i]
            for name,f in clocks.items():
                if hits:
                    delta,exposed,idle,work = f(i,tuple(d),first,hits)
                    win[name] += delta
                    totals[name+"_pi"] += exposed
                    totals[name+"_idle"] += idle
                    totals[name+"_work"] += work
                win[name] -= charge
        for name in clocks:
            gains[name].append(win[name])
    return dict(count=gains,totals=dict(totals),capacity=capacities)


def line_job(task):
    unit,policy,budgets = task
    data,ranks = STATE
    shape = kinds(data)
    sizes = footprints(data,unit)
    payloads = [shapes(unit,k)[1] for k in shape]
    clocks = {s:line_clock(data,s,unit) for s in DONORS}
    # Identical capacity and keys yield the same direct-fill history.
    used = {}
    out = {}
    for budget in sorted(set(budgets)):
        key = []
        for rank in ranks.values():
            state = Lines(policy,budget,sizes,rank)
            key.append((tuple(state.limits),tuple(sorted(state.pin))))
        key = tuple(key)
        if not any(sum(x)+len(y) for x,y in key):
            continue
        if key not in used:
            used[key] = replay_lines(data["positions"],ranks,sizes,payloads,policy,budget,clocks)
        recent = used[key]
        first = recent.setdefault("budget",budget)
        out[budget] = dict(recent,budget=budget,capacity={
            k:(x,budget-first+y) for k,(x,y) in recent["capacity"].items()})
    return unit,policy,out


@dataclass(frozen=True, order=True)
class Plan:
    persistent: int = 0
    temporary: int = 0
    policy: str = "none"
    depth: int = 0
    issue: str = "av_exit"
    order: str = "suffix"


def allocation(p,band):
    """Reserve one boundary sector per bank, narrow packed PI destinations.

    Try to stage Wo in the expired prompt first. Persistent lines survive
    until the next prompt and can never occupy prefill storage.
    """
    h = p.persistent*band+int(p.persistent>0)*SECTOR_GUARD
    temp = p.temporary*band+int(p.temporary>0)*SECTOR_GUARD
    if h>BASE or temp>DECODE:
        return None
    n = min(p.depth,(DECODE-temp)//STAGE)
    ordinary = h+(p.depth-n)*STAGE
    reclaim = temp+n*STAGE
    if ordinary>BASE:
        return None
    return dict(budget=BASE-ordinary, prompt_spare=DECODE-reclaim,
                persistent_head=h, expired_head=temp, prompt_wo=n*STAGE,
                permanent_wo=(p.depth-n)*STAGE,
                page_reserve_fit=(ceil(p.persistent*band/4096)*4096+
                                 (p.depth-n)*STAGE+SECTOR_GUARD*bool(h)<=BASE and
                                 reclaim<=692224),
                controller_extra=CONTROLLER)


def menu(mixed, pilot=False):
    heads = ((0,30,38,39) if mixed else (0,24,30)) if pilot else (
            (0,1,2,3,4,5,6,7,8,9,10,11,12,16,20,24,28,30,32,34,36,37,38,39) if mixed
            else (0,4,8,12,16,20,22,24,26,27,28,29,30))
    transient = (0,8 if mixed else 6) if pilot else (
                (0,4,6,7,8) if mixed else (0,3,5,6))
    stages = ((0,"av_exit"),(1,"av_exit"),(2,"av_exit"),(1,"av_entry"),(2,"av_entry"))
    policies = ("none",)+tuple(u+"_"+p for u,p in product(OBJECTS,REPLACEMENTS))
    return heads,transient,stages,policies,("suffix","scattered")


def head_gain(data,ids,original):
    if len(set(ids))!=len(ids) or any(type(i) is not int or not 0<=i<250 for i in ids):
        raise ValueError("invalid frozen band IDs")
    return tuple(original[k]-linked.head_replay(data["mirrors"][k],len(ids),
        row_bytes=630 if data["layout"] else 816, cached_ids=ids,
        debit=5000 if data["tag"].endswith("-slow") else 0)["count"] for k in range(2))


def head_windows(data,numbers):
    """Price singleton changes with P0 only, then replay each complete set.

    Re-evaluate each selected set on P1 without using it for selection.
    All hits pay the same 256 Count handoff in the linked scorer. A scattered
    selector also pays one lookup for every band, including misses.
    """
    row = 630 if data["layout"] else 816
    def elapsed(k,n,ids=None):
        return linked.head_replay(data["mirrors"][k],n,row_bytes=row,
                                  debit=5000 if data["tag"].endswith("-slow") else 0,
                                  cached_ids=ids)["count"]
    original = [elapsed(k,0) for k in range(2)]
    # An explicit empty set also enables parity checks on earlier scorers.
    # Preserve a possible lease penalty in all deltas against those clocks.
    correction = [elapsed(k,0,())-original[k] for k in range(2)]
    if any(c<0 for c in correction):
        raise ValueError("parity reservation advanced launch")
    ranks = sorted(range(250),key=lambda j:(elapsed(0,0,(j,)),j))
    wins = {}
    for n in sorted(numbers):
        for kind in ("suffix","scattered"):
            ids = None if kind=="suffix" else tuple(sorted(ranks[:n]))
            saved = [original[k]-elapsed(k,n,ids) for k in range(2)]
            wins[kind,n] = tuple(saved)
    for key,positions in data["results"]["resident1/nominal"].items():
        if key.startswith("wo0_av_exit_head") and key.endswith("_p0"):
            n = int(key.split("head")[1].split("_")[0])
            if ("suffix",n) in wins:
                baseline = data["results"]["resident1/nominal"]["wo0_av_exit_head0_p0"]
                if any(abs(b-a-wins["suffix",n][0]*MS)>1e-6 for a,b in zip(positions,baseline,strict=True)):
                    raise ValueError("head replay differs from linked token")
    return wins,ranks,original,correction


def arm(stage,mirror):
    depth,issue = stage
    return f"wo{depth}_{issue}_head0_p{mirror}"


def selector(search_space,score):
    """One ordered pass, later passes and paired coordinate moves at stalls."""
    heads,temp,stages,policies,orders = search_space
    groups = (("persistent",("persistent",),[(x,) for x in heads]),
              ("decode",("temporary",),[(x,) for x in temp]),
              ("replace",("policy",),[(x,) for x in policies]),
              ("buffers",("depth","issue"),stages),
              ("head_order",("order",),[(x,) for x in orders]))
    def explore(p,*indices):
        cols = [k for i in indices for k in groups[i][1]]
        for args in product(*(groups[i][2] for i in indices)):
            values = [v for a in args for v in a]
            yield Plan(**(asdict(p)|dict(zip(cols,values,strict=True))))

    log = []
    def move(p,options,label):
        target = p
        for proposed in options:
            if score(proposed)>score(target)+1e-7:
                target = proposed
        log.append(dict(move=label,plan=asdict(target),score=score(target),
                        delta=score(target)-score(p)))
        return target

    p = Plan()
    rounds = 0
    while True:
        rounds += 1
        old = p
        for i,(label,_,_) in enumerate(groups):
            p = move(p,explore(p,i),f"{rounds}/{label}")
        if rounds==1:
            once = p
        if p!=old:
            continue
        p = move(p,(q for i in range(len(groups)) for j in range(i)
                    for q in explore(p,i,j)),f"{rounds}/coupled")
        if p==old:
            break
    # A bounded exhaustive comparison detects local optima needing three
    # simultaneous changes. Do not imply optimality beyond this menu.
    grid = move(p,explore(p,*range(len(groups))),"bounded_grid")
    return once,p,grid,log


def study(data, workers, pilot=False, freeze=None):
    global STATE
    begin = perf_counter()
    rows = data["positions"]
    n = len(rows)
    warm = [step!=1 for _,step,_ in rows]
    prompts = n-sum(warm)
    band = data["sizing"]["head_band"]
    mixed = bool(data["layout"])
    space = menu(mixed,pilot)
    heads,temporary,stages,policies,orders = space
    mem = {}
    for h,t,d in product(heads,temporary,range(3)):
        a = allocation(Plan(h,t,depth=d),band)
        if a is not None:
            mem[h,t,d] = a
    pools = sorted({a["budget"] for a in mem.values()})
    STATE = data, priority(data["training"])
    jobs = [(unit,rule,pools) for unit,rule in product(OBJECTS,REPLACEMENTS)]
    with get_context("fork").Pool(workers) as pool:
        background = pool.map_async(line_job,jobs,chunksize=1)
        head,ranks,original,parity = head_windows(data,{h+t for h,t,d in mem})
        lines = {u+"_"+r:cost for u,r,cost in background.get()}
    window = {}
    for label,records in data["results"].items():
        donor,stress = label.split("/")
        for mirror in range(2):
            base = records[arm(DEFAULT_ISSUE,mirror)]
            for stage in stages:
                test = records[arm(stage,mirror)]
                window[donor,stress,mirror,stage] = mean(
                    a-b for a,b in zip(base,test,strict=True))
    means = {(rule,budget,s):mean(r["count"][s])*MS
             for rule,cost in lines.items() for budget,r in cost.items() for s in DONORS}
    # Charge the in-order cold scan to the first decode. No off-clock
    # prefetch opportunity credited on any of the seven prompt boundaries.
    def head_delta(p,k,saved=None):
        count = p.persistent+p.temporary
        lookup = 250*16 if p.order=="scattered" and count else 0
        if saved is None:
            saved = head[p.order,count]
        return (saved[k]*(n-prompts)/n-lookup)*MS

    @cache
    def value(p):
        a = mem.get((p.persistent,p.temporary,p.depth))
        if a is None or (p.order!="suffix" and not (p.temporary or p.persistent)):
            return float("-inf")
        budget = a["budget"]
        if p.policy!="none" and budget not in lines[p.policy]:
            return float("-inf")
        return head_delta(p,0)+min(
            window[s,"nominal",0,(p.depth,p.issue)]+means.get((p.policy,budget,s),0)
            for s in DONORS)

    def detail(p,fixed_ids=None):
        if not value(p)>float("-inf"):
            raise ValueError(f"infeasible plan {p}")
        total = p.persistent+p.temporary
        a = mem[p.persistent,p.temporary,p.depth]
        item = lines.get(p.policy,{}).get(a["budget"])
        ids = sorted(ranks[:total]) if p.order=="scattered" else list(range(250-total,250))
        saved_head = head[p.order,total]
        if fixed_ids is not None:
            if len(fixed_ids)!=total or (p.order=="suffix" and ids!=fixed_ids):
                raise ValueError("frozen plan and selected bands disagree")
            ids = sorted(fixed_ids)
            saved_head = head_gain(data,ids,original)
        gains = {}
        for label,arms in data["results"].items():
            donor,stress = label.split("/")
            out = {}
            for k in range(2):
                r = arms[arm((p.depth,p.issue),k)]
                base = arms[arm(DEFAULT_ISSUE,k)]
                expert = item["count"][donor] if item else [0]*n
                lookup = 250*16 if p.order=="scattered" and total else 0
                diff = [b-x+(g+int(w)*saved_head[k]-lookup)*MS
                        for b,x,g,w in zip(base,r,expert,warm,strict=True)]
                by = defaultdict(list)
                for (fold,_,_),gain in zip(rows,diff,strict=True):
                    by[fold].append(gain)
                out["p"+str(k)] = dict(gain_ms=mean(diff),wall_ms=mean(base)-mean(diff),
                    first_ms=mean(g for g,w in zip(diff,warm,strict=True) if not w),
                    by_fold_ms=[mean(group) for group in by.values()],
                    slower=sum(d<0 for d in diff),faster=sum(d>0 for d in diff),
                    worst_ms=min(diff),best_ms=max(diff),head_ms=head_delta(p,k,saved_head),
                    wo_ms=window[donor,stress,k,(p.depth,p.issue)],expert_ms=mean(expert)*MS)
            gains[label] = out
        realized = min(gains[s+"/nominal"]["p0"]["gain_ms"] for s in DONORS)
        if abs(value(p)-head_delta(p,0)+head_delta(p,0,saved_head)-realized)>1e-6:
            raise ValueError("terms did not close")
        extra = item["totals"] if item else {}
        moved = extra.get("fill_bytes",0)
        saved = extra.get("hit_bytes",0)
        charge = extra.get("lookup_fill_count",0)*MS/n
        return dict(plan=asdict(p),score=realized,allocation=a,
                    bands=ids,head_cold_bytes=total*band*prompts,head_hit_bytes=total*band*(n-prompts),
                    expert_fill_bytes=moved,expert_hit_bytes=saved,
                    pi_saved_per_position=(saved+total*band*(n-prompts))/n,
                    extra_tag_ms=charge,lines=item["capacity"] if item else {},
                    totals=extra,clocks=gains)

    one,final,grid,log = selector(space,value)
    selected = dict(one_pass=one,iterated=final,grid=grid)
    if freeze is not None:
        if set(freeze)!={"plan","bands"}:
            raise ValueError("a frozen comparison needs both plan and literal band IDs")
        selected["frozen"] = Plan(**freeze["plan"])
    for p in [Plan(),Plan(0,0,"none",1),Plan(0,0,"none",2,"av_entry"),
              Plan(30,6),Plan(30,6,depth=1),Plan(38,8,depth=1),Plan(39,8),
              Plan(39,8,depth=1),Plan(38,0,depth=1),Plan(39,0)]:
        if value(p)>float("-inf"):
            selected["base_"+str(p.persistent)+"_"+str(p.temporary)+"_"+str(p.depth)+"_"+p.issue] = p
    for rule in policies[1:]:
        if value(Plan(policy=rule))>float("-inf"):
            selected[rule] = Plan(policy=rule)
    best = {}
    for key in ("none",*policies[1:]):
        options = (Plan(h,t,key,d,issue,layout)
                   for h,t,(d,issue),layout in product(heads,temporary,stages,orders))
        best[key] = max(options,key=value)
    return dict(tag=data["tag"],positions=n,prompts=prompts,seconds=perf_counter()-begin,
                host=node(),workers=workers,menu=space,controller=CONTROLLER,
                costs=dict(lookup=LOOKUP,fill=FILL,evict=EVICT,scatter=16),
                decision="maximin mean gain over both nominal residency clocks on P0, P1 held out",
                measurements="conditional joined-clock replay, no new hardware",
                seed_head_counts=original,empty_set_adjustment=parity,
                history=log,checked=value.cache_info().currsize,
                placement_ranking=ranks,selected={k:detail(p,freeze["bands"] if k=="frozen" else None)
                                                   for k,p in selected.items()},
                best={k:detail(p) for k,p in best.items() if value(p)>float("-inf")})


def evaluate(stream,data,args):
    parser = ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--fixed",type=json.loads)
    options = parser.parse_args(args)
    print(json.dumps(study(data,options.workers,options.pilot,options.fixed),allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.5
