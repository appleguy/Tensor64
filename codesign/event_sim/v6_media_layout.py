"""V6 Image C SD request size and queue timing on the original two-slot schedule.

Only observed HEAD retires a descriptor. The cut choice cannot change source
ownership, PI pages, activation order or the 1424/2448 scratch lease contract.
The saved 535-position population is a historical replay, never a console run.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import accumulate, product
import json
from math import isclose
from multiprocessing import get_context
from platform import node
from statistics import mean
from time import perf_counter

from . import v6_event_trial as event
from . import v6_prefix_depth as depth
from . import v6_lease_routes as leases
from .v6_cart_leases import repartition
from .v6_pi_lookahead import geometry, simulate, Policy
from .v6_schedule import BUNDLE, K144, PAGE, MS, TOP, SECTOR, LAYERS
from .v6_trace import read_trace

OFFSETS = (102, 50, 100, 48, 98)
MODES = ("k144", "group_two", "aligned_prefix", "exact_first")
CONTROL = ("k144",)*TOP
VARIANTS = (*MODES, "exact_two", "k204", "split68", "split102")
FRAME = 976.875
WRAP = 350
HOST_DELTA = (158, 203, 0, 165, 0, 165, 0)
FEATURES = (*event.FEATURES, "raw_dat", "nominal_gaps", "idle", "polls")
RING = 64


def inputs(root):
    data = event.inputs(root)
    base = root / "console-cycle-20261227" / "search"
    saved = json.loads((base/"event-cost/schedule.json").read_bytes())
    target = json.loads((base/"media-layout/geometry/candidates.json").read_bytes())
    for d in range(5):
        for name in VARIANTS:
            check = target["depths"][str(d)][name]
            cuts = commands(d, name)
            if (list(cuts) != check["prefix"]+check["tail"] or
                    list(cuts) != [j["sectors"] for j in check["jobs"]]):
                raise ValueError("different split design")
            ds = (d,)*TOP
            first, rows = geometry(ds, None, (cuts,)*TOP)
            if (first[1] != len(cuts) or
                    [a for a,_ in rows[:len(rows)//4]] != check["whole_band_local_head"]):
                raise ValueError("different whole-band HEAD thresholds")
    if FRAME != target["archived_timing_inputs"]["framing_count_per_sector"]:
        raise ValueError("changed framing")
    return dict(routes=data["routes"], outside=data["outside"], half=data["half"],
                masks=saved["masks"], donors=data["donors"],
                ledger={name:data["ledger"][name] for name in ("choice","range")},
                weights=json.loads((base/"depth/search.json").read_bytes())["weights"],
                reference={k:saved["summary"]["range_"+k]["retune_gain"]["mean_ms"]
                           for k in ("resident1", "resident6")})


@lru_cache(None, typed=True)
def commands(d, name):
    if type(d) is not int or not 0 <= d <= 4:
        raise ValueError("depth outside frozen menu")
    x = OFFSETS[d]
    y = x+102
    tail = (PAGE,)*(4-d)
    first = {"k144": (144,256), "split68": (68,76,256), "split102": (102,42,256),
             "exact_first": (x,144-x,256), "exact_two": (x,102,400-y),
             "group_two": (y,400-y), "k204": (204,196)}
    prefix = (PAGE,)*(5-d)+(144,) if name=="aligned_prefix" else first[name]+tail
    if sum(prefix) != 1424-PAGE*d:
        raise ValueError("first claim must end at 1424")
    return prefix+(PAGE,)*4


def remap(v, mode):
    return tuple(commands(d,m) for d,m in zip(v,mode,strict=True))


def publication_split(first, sizes):
    """A post ending at slot 64 needs no second stage."""
    cursor = first
    for i,n in enumerate(sizes):
        if cursor < RING < cursor+n:
            return i
        cursor += n
    return -1


@lru_cache(4096)
def split_table(v, mode):
    groups = repartition(v,remap(v,mode)).releases
    sizes = tuple(g.jobs for g in groups)
    return sum(sizes), tuple(publication_split(i,sizes) for i in range(RING))


def prices(s, v, mode, *, extra=15600, slope=FRAME, gaps=True,
           floor=False, penalty=0, locality=()):
    """Reuse the original 144/256 durations per rank, changing only byte time.

    Keep all donor overhead for the existing commands. An added command
    inherits a separately priced non-byte remainder and 105 Count boundary.
    Round at cumulative endpoints so neutral repartitions cost zero net DAT.
    Optional locality costs affect demand service only, never the host clock.
    """
    result = remap(v,mode)
    dat, intervals = [], []
    for rank,(d,jobs) in enumerate(zip(v,result,strict=True)):
        prior = K144[:10-d]
        added = len(jobs)-len(prior)
        if added not in (0,1):
            raise ValueError("unsupported job delta")
        starts = 10*rank
        used = base_end = prev = 0
        for j, size in enumerate(jobs):
            used += size
            fresh = j==1 and added
            if fresh:
                charge, gap = extra,105
            else:
                src = j-int(added and j>1)
                base_end += prior[src]
                charge, gap = s.dat[starts+src], s.gaps[starts+src]
            adj = round((used-base_end)*slope)
            elapsed = charge+adj-prev
            if floor:
                elapsed = round(used*FRAME)-round((used-size)*FRAME)
            if locality:
                elapsed += penalty*locality[len(dat)]
            if elapsed <= 0:
                raise ValueError("nonpositive DAT")
            dat.append(elapsed)
            intervals.append(gap if gaps else 0)
            prev = adj
        if used != base_end or used+d*PAGE != BUNDLE:
            raise ValueError("unbalanced SD bytes")
    if locality and len(locality)!=len(dat):
        raise ValueError("missing command origin")
    return replace(s,dat=tuple(dat),gaps=tuple(intervals))


def publication_clock(timing, v, cmd, fee=1):
    """Price an extra descriptor on top of its own donor post, once."""
    posts = None
    for r, row in enumerate(cmd):
        base = 10-v[r]
        if len(row)==base:
            continue
        if posts is None:
            posts = dict(timing.posts)
        i = 0 if r==0 else 2*r-1
        n = base-(4 if r else 0)
        posts[i,n+1] = timing.post(i,n)+round(fee*HOST_DELTA[i])
    return replace(timing, posts=posts) if posts is not None else timing


def layer(s,t,v,mask,mode,split=-1,*,detail=False,fee=1,**options):
    cmd = remap(v,mode)
    clock = publication_clock(t,v,cmd,fee)
    service = prices(s,v,mode,**options)
    row = simulate(service, v, Policy(longer=True, rank_mask=mask),
                   split=split, commands=cmd, timing=clock, redispatch=True, detail=detail)
    row["stats"].update(raw_dat=sum(service.dat),nominal_gaps=sum(service.gaps[1:]))
    return row


def vectors():
    return product(range(5), repeat=4)


def fixed(mode):
    return (mode,)*4


def calibrate(data):
    """Keep the actual .19 clock out of lookup selection."""
    return ({key:event.fit(rows,continuous=True) for key,rows in data["ledger"].items()},
            [event.idle.prices(x,"phase")[0] for x in data["donors"]])


def evaluate_step(v, mask, mode, clock, donors, **kw):
    return [layer(s,clock,v,mask,mode,**kw)["ticks"] for s in donors]


_CONTEXT = None


def optimize(v):
    """No held-out routes or phase frequencies enter this minimax choice."""
    timing, donors, masks = _CONTEXT
    idx = event.index(v)
    mask = masks[idx]
    a = evaluate_step(v,mask,CONTROL,timing,donors)
    best = []
    for test in product(MODES,repeat=4):
        values = a if test==CONTROL else evaluate_step(v,mask,test,timing,donors)
        margin = min(x-y for x,y in zip(a,values,strict=True))
        best.append((-margin,sum(x!=y for x,y in zip(test,CONTROL)),test))
    win,edits,selected = min(best)
    neutral = min(r for r in best if "exact_first" not in r[2])
    if idx % 4==0:
        geometry.cache_clear()
        repartition.cache_clear()
    return idx,selected,-win,neutral[2],-neutral[0]


def choose(data, workers, pilot=False):
    global _CONTEXT
    clocks,donors = calibrate(data)
    _CONTEXT = clocks["choice"],donors,data["masks"]
    dims = [(3,2,2,2),(3,3,2,0),(2,2,2,2)] if pilot else list(vectors())
    with get_context("fork").Pool(workers) as pool:
        result = sorted(pool.imap_unordered(optimize,dims,chunksize=3))
    return result


def compare(cells, baseline, routes):
    totals = []
    by_fold = {}
    for i,(a,b) in enumerate(zip(cells["ticks"],baseline["ticks"],strict=True)):
        diff = (b-a)*MS
        totals.append(diff)
        by_fold.setdefault(routes[i][0],[]).append(diff)
    terms = {name:(baseline["sums"][name]-cells["sums"][name])*MS/len(routes)
             for name in event.FEATURES}
    return dict(mean_ms=mean(cells["ticks"])*MS, gain_ms=mean(totals),
                by_fold_ms=[mean(d) for d in by_fold.values()],
                faster=sum(d>0 for d in totals), slower=sum(d<0 for d in totals),
                worst_ms=min(totals), best_ms=max(totals),
                p05_ms=sorted(totals)[int(.05*len(totals))],
                median_ms=sorted(totals)[len(totals)//2],
                p95_ms=sorted(totals)[int(.95*len(totals))],
                jobs=cells["jobs"],wraps=cells["wraps"],peak=cells["peak"],
                terms_gain_ms=terms,raw_dat_gain_ms=(baseline["sums"]["raw_dat"]-
                        cells["sums"]["raw_dat"])*MS/len(routes),
                retries=cells["sums"]["idle"], reads=cells["sums"]["polls"])


def resolve(v, table):
    return table[event.index(v)] if isinstance(table,list) else table


def replay(data,s,t,table,*,debit=0,reference=False,adapt=None,**options):
    """Carry queue phase through all layers and positions of the same prompt."""
    outside = data["outside"][s.name]
    result,stats = [],Counter()
    cursor = prior = wraps = jobs = peak = 0
    @lru_cache(8192)
    def cached(v,mode,split,markers):
        mask = data["masks"][event.index(v)]
        r = layer(s,t,v,mask,mode,split,locality=markers,**options)
        if reference:
            old = simulate(s,timing=t,**event.task(v,mask,"range",split))
            if any(old[k]!=r[k] for k in ("ticks","peak","jobs")) or any(
                    old["stats"].get(k)!=r["stats"].get(k) for k in event.FEATURES):
                raise ValueError("issued control and archived control disagree")
        return r
    for i,(fold,step,*rows) in enumerate(data["routes"]):
        if step==1:
            cursor = prior = 0
        wall = outside[i]+data["half"][s.name][i]
        for j,(*depths,first) in enumerate(rows):
            v = tuple(depths)
            mode = resolve(v,table)
            early = cursor % RING+8 > RING
            adjust = WRAP*(int(early)-int(prior%RING+8>RING))
            cursor += 8
            prior += 8
            if prior%RING!=first:
                raise ValueError("wrong archived phase")
            count,splits = split_table(v,mode)
            split = splits[cursor%RING]
            marks = adapt(i,j,v,mode) if adapt else ()
            q = cached(v,mode,split,marks)
            if q["jobs"]!=count:
                raise ValueError("wrong published count")
            wraps += int(early)+int(split!=-1)
            cursor += count
            prior += 40-sum(v)
            jobs += count+8
            peak = max(peak,q["peak"])
            wall += q["ticks"]+256+adjust+debit
            stats.update({k:q["stats"].get(k,0) for k in FEATURES})
            stats["publish"] += adjust+debit
        result.append(wall)
    if reference and not isclose(mean(result)*MS,data["reference"][s.name],rel_tol=0,abs_tol=1e-8):
        raise ValueError("did not recover frozen schedule")
    return dict(ticks=result, sums=stats, jobs=jobs, wraps=wraps, peak=peak)


def profile(job):
    label,table,settings = job
    data,t,donors,base = _CONTEXT
    result = {}
    for s in donors:
        current = replay(data,s,t,table,**settings)
        result[s.name] = compare(current,base[s.name],data["routes"])
    geometry.cache_clear()
    repartition.cache_clear()
    return label,result


def study(data,workers):
    global _CONTEXT
    clock,donors = calibrate(data)
    t = clock["range"]
    base = {s.name:replay(data,s,t,CONTROL,reference=True) for s in donors}
    options = [(name,fixed(name),{}) for name in VARIANTS]
    options += [("gaps_zero",CONTROL,dict(gaps=False)),("frame_only",CONTROL,dict(floor=True)),
                ("frame_no_gaps",CONTROL,dict(floor=True,gaps=False))]
    for mode in ("exact_first","exact_two"):
        for cost in (0,9000,26000):
            options.append((mode+"_extra"+str(cost),fixed(mode),dict(extra=cost)))
    book = choose(data,workers)
    if [r[0] for r in book]!=list(range(625)):
        raise ValueError("incomplete table")
    for col,name in ((1,"selected"),(3,"neutral")):
        table = [row[col] for row in book]
        options += [(name,table,dict(debit=256)),(name+"_fee1024",table,dict(debit=1024)),
                    (name+"_slope950",table,dict(debit=256,slope=950)),
                    (name+"_slope1020",table,dict(debit=256,slope=1020)),
                    (name+"_margin10k",[row[col] if row[col+1]>10000 else CONTROL for row in book],
                     dict(debit=256))]
        if col==1:
            options += [(name+"_extra"+str(cost),table,dict(debit=256,extra=cost))
                        for cost in (9000,26000)]
    _CONTEXT = data,t,donors,base
    with get_context("fork").Pool(workers) as pool:
        rows = dict(pool.map(profile,options))
    return dict(comparisons=rows, book=book,
                matched_control={k:v["ticks"] for k,v in base.items()},
                population=len(data["routes"]), modes=MODES, host=node(),
                scoring="choice slope selector, range slope test, positive = faster than k144")


# Addresses are logical sectors in a proposed dense pack. Only relative
# offsets are known. The card's absolute 2 MiB phase is swept separately.
KEYS = leases.horizon.KEYS
REGION = 4096
SHIFT = tuple(range(0,REGION,PAGE))
SOURCES = ("bundle", "prefix_layer", "prefix_global", "stripe")
COST = round(115.91 / (MS*1000))  # u3 difference, microseconds -> Count


@lru_cache(None)
def sources(layout):
    """Return a complete non-overlapping sector map per (layer,expert).

    The prefix ends at 1168 so it contains all four early pages and meets
    a K144 demand cut at every supported hot depth. The stripe layout uses
    aligned_prefix cuts for all ranks, including a short 144 before tail.
    """
    if layout not in SOURCES:
        raise ValueError("unsupported pack")
    ids = list(product(range(LAYERS),range(KEYS)))
    result = {key:[] for key in ids}
    extents = [(0,BUNDLE)]
    if layout.startswith("prefix_"):
        extents = [(0,1168),(1168,BUNDLE)]
    elif layout=="stripe":
        ends = tuple(accumulate(commands(0,"aligned_prefix"),initial=0))
        extents = list(zip(ends,ends[1:]))
    stride = KEYS if layout=="prefix_layer" else len(ids)
    start = 0
    for base in range(0,len(ids),stride):
        for lo,hi in extents:
            for key in ids[base:base+stride]:
                result[key].append((lo,hi,start))
                start += hi-lo
    if start != len(ids)*BUNDLE:
        raise ValueError("wrong file extent")
    return result


def sector(extents, at, n):
    for lo,hi,physical in extents:
        if lo <= at < at+n <= hi:
            return physical+at-lo
    raise ValueError("descriptor crosses a file extent")


def crosses(previous, current, shift):
    """First jobs unpriced. Exact physical continuation stays fast."""
    if previous is None:
        return False
    left,n = previous
    return left+n != current and (left+shift)//REGION != (current+shift)//REGION


def owners(fp,data):
    raw,_ = read_trace(fp)
    prompts = list(raw[8,"free"].values())
    result = []
    lengths = []
    for fold,seq in enumerate(prompts):
        tables = leases.fit(prompts,fold,data["weights"])
        pins,_ = leases.layout(tables,seq,0)
        warm = [[(row>>k)&1 for k in range(KEYS)] for row in pins]
        lengths.append([seq[0].n_input,len(seq)-1])
        for step,(order,row) in enumerate(zip(tables.causal(seq),seq[1:],strict=True),1):
            plan = depth.plan(order,warm,row.layers,depth.CAP,detail=True)
            old = data["routes"][len(result)]
            if old[:2] != [fold,step] or [tuple(v[:4]) for v in old[2:]]!=plan["codes"]:
                raise ValueError("different prefix owner")
            result.append(tuple(zip(row.layers,plan["actions"],strict=True)))
    if len(result)!=len(data["routes"]):
        raise ValueError("missing positions")
    return result,lengths


def subpopulation(data,lengths):
    # Prediction zero belongs to prefill. Prediction s occupies position
    # input_length+s+1 in one-based numbering, including the stop.
    keep = [i for i,(f,step,*_) in enumerate(data["routes"]) if lengths[f][0]+step+1<=128]
    narrowed = dict(data,routes=[data["routes"][i] for i in keep])
    for key in ("outside","half"):
        narrowed[key] = {s:[v[i] for i in keep] for s,v in data[key].items()}
    return keep,narrowed


def file_stream(keys, order, layer_id, v, layout):
    mapping = sources(layout)
    early = [(sector(mapping[layer_id,k],p*PAGE,PAGE),PAGE) for k,p in order]
    demand = []
    mode = "aligned_prefix" if layout=="stripe" else "k144"
    for k,d in zip(keys,v,strict=True):
        offset = d*PAGE
        for n in commands(d,mode):
            demand.append((sector(mapping[layer_id,k],offset,n),n))
            offset+=n
    return early,demand


def marking(jobs, shift):
    return tuple(i>0 and crosses(jobs[i-1],address,shift)
                 for i,(address,n) in enumerate(jobs))


def locality_job(job):
    layout,shift = job
    data,t,donors,base,rows = _CONTEXT
    mode = fixed("aligned_prefix") if layout=="stripe" else CONTROL
    hist = Counter()
    marks = {}
    for i,(_,_,*depths) in enumerate(data["routes"]):
        for j,(v,(keys,order)) in enumerate(zip(depths,rows[i],strict=True)):
            early,demand = file_stream(keys,order,j,v[:4],layout)
            marks[i,j] = marking(demand,shift)
            hist.update(early=sum(marking(early,shift)),sorted_early=sum(marking(sorted(early),shift)),
                        demand=sum(marks[i,j]))
    def adapt(i,j,*_):
        return marks[i,j]
    # Model additional locality charges only on demand. Avoid crediting
    # media work that could easily be hidden under earlier computation.
    results = {}
    for s in donors:
        cell = replay(data,s,t,mode,adapt=adapt,penalty=COST)
        results[s.name] = dict(compare(cell,base[s.name],data["routes"]),ticks=cell["ticks"])
    return (layout,shift,dict(hist),results)


def file_study(fp,data,workers):
    global _CONTEXT
    rows,lengths = owners(fp,data)
    keep,data = subpopulation(data,lengths)
    clocks,donors = calibrate(data)
    t = clocks["range"]
    base = {s.name:replay(data,s,t,CONTROL) for s in donors}
    _CONTEXT = data,t,donors,base,[rows[i] for i in keep]
    with get_context("fork").Pool(workers) as pool:
        costs = pool.map(locality_job,product(SOURCES,SHIFT),chunksize=1)
    ref = {(o,k):r[k]["ticks"] for layout,o,_,r in costs if layout=="bundle" for k in r}
    results = {}
    for layout,o,hist,r in costs:
        for name,record in r.items():
            ticks = record.pop("ticks")
            matched = [(a-b)*MS for a,b in zip(ref[o,name],ticks,strict=True)]
            record.update(paired_ms=mean(matched),positive=sum(x>0 for x in matched),
                          negative=sum(x<0 for x in matched))
        results.setdefault(layout,[]).append(dict(phase=o,counts=hist,clocks=r))
    return dict(host=node(),positions=len(keep),lengths=lengths,penalty=COST,results=results,
                score="c128 subset of archived fit; unchanged early service, same-phase paired demand",
                baseline={s:mean(r["ticks"])*MS for s,r in base.items()})


def evaluate(fp,data,args):
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--pilot",action="store_true")
    opt = parser.parse_args(args)
    start = perf_counter()
    if fp is not None:
        out = file_study(fp,data,opt.workers)
    elif opt.pilot:
        out = dict(pilot=choose(data,opt.workers,True),host=node())
    else:
        out = study(data,opt.workers)
    out["seconds"] = perf_counter()-start
    print(json.dumps(out,indent=2,allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.17
