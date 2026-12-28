"""Retain actual line lifetimes and replay PI placement against c128 demand.

Only compute-arithmetic-neutral experiments are compared here. The ordinary
control measures all four ranks and both donors. A warm bridge transfers the
first band of a missing expert during the prior rank's terminal consumer.
Use the same logical SD descriptors, consumption fences, and PI reservations.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import cache
import json
from math import ceil
from multiprocessing import get_context
from statistics import mean
from time import perf_counter

from . import v6_cache_search as cs
from . import v6_linked_token as linked
from . import v6_event_trial as trial
from .v6_pi_lookahead import RankBridge, geometry
from .v6_schedule import BANDS, BUNDLE, TOP, LAYERS, MS

MIB = 1 << 20
LINE = 27648
BAND = 80640
PROMPT_END = 0x800EDB60
PROMPT_HEAD = cs.PROMPT_BASE+cs.STAGE
HOT = (0x8062C000,0x80646000)
FIELD = 526
DUTY = 256/FIELD
STATE = None
BASE = "no_cache"
CASES = ("admit3","layer4","static4","layer3","admit4","exposure3","exposure4",
         "exposure8","exposure10","exposure12","exposure16","exposure39")
LOG = ("fold","layer","key","first","rank","hits","last_hit","evicted","slot","address")


def inputs(root, tag):
    if tag not in ("v8-matched","v8-free","v8-matched-padded"):
        raise ValueError("packed V8 only")
    data = cs.inputs(root,tag)
    folder = root/"console-cycle-20261227"
    it = folder/"search/c128/iterate"
    vi = folder/"joint/placement"
    metrics = [json.loads((d/"tracking-metrics.json").read_bytes()) for d in (vi,vi/"scanout")]
    data["placement"] = [mean(m[f"pi{k}_active_mean_us"] for m in metrics)*46.875
                         for k in (16,64)]
    frozen = json.loads((it/"v8-refine.json").read_bytes())
    data["ids"] = frozen["placement_ranking"]
    data["reference"] = {mode: {k:value["totals"][k] for k in ("hits","fills","evictions")}
                         for mode,value in json.loads((it/"stress/evidence.json").read_bytes()).items()
                         if mode in ("admit","layer","static")}
    return data


def overlap(address, length, bank):
    """Exact bytes in a physical MiB bank, for an aligned or crossing request."""
    if bank is None:
        return 0
    start = address & 0x1fffffff
    return max(0,min(start+length,(bank+1)*MIB)-max(start,bank*MIB))


def price(sample, payload):
    """Extra Count per shared byte. Sizes outside 16--64 KiB clamp at the edge."""
    if len(sample)==3:
        if payload <= LINE:
            return sample[0]/LINE
        if payload >= BAND:
            return sample[2]/BAND
        a,b=(0,1) if payload<=52224 else (1,2)
        widths=(LINE,52224,BAND)
        f=(payload-widths[a])/(widths[b]-widths[a])
        return (1-f)*sample[a]/widths[a]+f*sample[b]/widths[b]
    s,l = sample
    frac = max(0,min(1,(payload-16384)/49152))
    return (1-frac)*s/16384+frac*l/65536


def align(value,step):
    return ((value+step-1)//step)*step


def allocation(h, page=False, pool=cs.POOL_BASE):
    """Use the dead prompt rows only after prefill, never for static tags."""
    stride = align(LINE,4096 if page else 16)
    start = align(pool+h*BAND+int(h>0)*cs.SECTOR_GUARD,4096 if page else 16)
    limit = pool+cs.BASE
    n = min(cs.LINE_LIMIT,(limit-start)//stride)
    if n<0 or pool < cs.TAG_BASE+cs.CONTROLLER or limit>HOT[0]:
        raise ValueError("overlapping cache or stage")
    high = PROMPT_HEAD+8*BAND+cs.SECTOR_GUARD
    if high>PROMPT_END or HOT[1]-HOT[0]<104448 or HOT[1]+0x1a000>0x80700000:
        raise ValueError("expired or hot arena overflow")
    return dict(start=start, stride=stride, lines=n, high=start+n*stride,
                spare=limit-start-n*stride, controller=[cs.TAG_BASE,cs.TAG_BASE+cs.CONTROLLER],
                stage=[cs.PROMPT_BASE,PROMPT_HEAD], expired=[PROMPT_HEAD,high],
                end_spare=PROMPT_END-high, persistent=[pool,pool+h*BAND])


def history(data, mode, h, *, page=False, swap=False):
    """Make choices once, using only keys already routed when the line is admitted.

    The swap exchanges slot zero with the first LINE bytes of the expired Q0
    lease. No contents need moving at prefill because tags reset on every fold.
    """
    layout = allocation(h,page)
    ranks = cs.priority(data["training"])
    sizes = cs.footprints(data,"band")
    if sizes!=(LINE,)*LAYERS or data["sizing"]["head_band"]!=BAND:
        raise ValueError("incorrect V8 width")
    totals = Counter()
    visits, log, hist, folds = [], [], [], []
    def address(slot):
        return (cs.PROMPT_BASE if swap and slot==0 else
                layout["start"]+slot*layout["stride"])
    if swap and not layout["lines"]:
        raise ValueError("an expert line is required for a swap")
    for fold,step,layers in data["positions"]:
        if step==1:
            log = []
            hist.append((fold,log))
            tags = (cs.Lines(mode,layout["lines"]*LINE,sizes,ranks[fold],log)
                    if mode and layout["lines"] else None)
            if tags and tags.capacity!=layout["lines"]:
                raise ValueError("unaccounted slots")
            folds.append(dict(fold=fold,first=len(visits),limit=tags.capacity if tags else 0))
        visit = []
        for layer,(keys,d,first) in enumerate(layers):
            old = len(log)
            hits = fills = fee = evict = 0
            if tags:
                hits,fills,evict = tags.step(layer,keys,step,d)
                fee = TOP*cs.LOOKUP+fills.bit_count()*cs.FILL+evict*cs.EVICT+tags.extra
            lines = [0]*TOP
            for line in log[old:]:
                r = line[3]
                if line[7]>=layout["lines"] or not fills>>r&1:
                    raise ValueError("invalid redirected line")
                lines[r] = address(line[7])
            totals.update(hits=hits.bit_count(),fills=fills.bit_count(),evictions=evict,
                          bypass=TOP-hits.bit_count()-fills.bit_count(),control_count=fee)
            visit.append((layer,tuple(d),first,hits,tuple(lines),fee))
        visits.append((step==1,visit))
    records = [(fold,*line,address(line[7])) for fold,log in hist for line in log]
    touches = Counter(p[5] for p in records)
    zero = sum(1 for p in records if not p[5] and p[7] is not None)
    discard = sum(1 for p in records if not p[5] and p[7] is None)
    if (totals["hits"]!=sum(p[5] for p in records) or totals["fills"]!=len(records)
            or totals["evictions"]!=sum(p[7] is not None for p in records)
            or totals["hits"]+totals["fills"]+totals["bypass"]!=len(visits)*TOP*LAYERS):
        raise ValueError("line history did not reconcile")
    totals.update(zero_evictions=zero, zero_at_reset=discard, zero_eviction_bytes=zero*LINE,
                  hit_bytes=totals["hits"]*LINE,fill_bytes=totals["fills"]*LINE,
                  first_fill_count=sum(p[3]==1 for p in records),
                  slot0_fills=sum(p[8]==0 for p in records))
    detail = dict(totals=dict(totals),capacity=layout,histogram=sorted(touches.items()),
                  hits_per_fill=totals["hits"]/len(records) if records else 0,
                  swap=swap,slot0=address(0) if records else None,folds=folds)
    return visits, detail, records


def mask_for(d, hits):
    """Only a ready, full, single PI obligation can cross a rank boundary."""
    _,bands=geometry(d,None)
    mask=0
    for r in (1,2,3):
        need,pieces=bands[r*BANDS]
        if need==0 and not hits>>r&1 and len(pieces)==1 and pieces[0][1]==52224:
            mask |= 1<<(r-1)
    return mask


@cache
def body_clock(donor, media):
    data = STATE
    service = next(trial.idle.prices(x,"phase")[0] for x in data["donors"]
                   if trial.idle.prices(x,"phase")[0].name==donor)
    timing = trial.fit(data["range_ledger"],continuous=True)
    kinds = cs.kinds(data)

    @cache
    def model(d,which):
        layer = data["layout"][kinds.index(which)]
        sd,clock,wire = linked.expert_model(service,timing,d,layer,
                                           compact_sd=not data["tag"].endswith("-padded"))
        if media:
            sd=replace(sd,dat=tuple(ceil(x*(100+media)/100) for x in sd.dat))
        return sd,clock,wire

    @cache
    def costs(d,which,split,hits,mask,first_cost,slot_rates):
        sd,clock,wire = model(d,which)
        task = trial.task(d,data["masks"][trial.index(d)],"range",split)
        def resident(i,off,n):
            return i%BANDS==0 and bool(hits>>(i//BANDS)&1)
        def delta(i,part,off,n,ticks):
            if i%BANDS==0:
                if part or n!=LINE:
                    raise ValueError("invalid first piece")
                return first_cost[i//BANDS]
            return round(n*slot_rates[i%2]*price(data["placement"],n))
        terminal = data.get("terminal",False)
        r = trial.simulate(sd,**task,timing=clock,fast_idle=True,transport=wire,detail=terminal,
                           bridge=RankBridge(mask=mask) if mask else None,
                           wire_delta=delta if any(first_cost) or any(slot_rates) else None,
                           resident=resident if hits else None)
        s = r["stats"]
        if s.get("resident_bytes",0)!=hits.bit_count()*LINE or s.get("warm_bridge",0)!=mask.bit_count():
            raise ValueError("resident/carry double count")
        result=tuple([r["ticks"]]+[s.get(k,0) for k in TERMS[1:]])
        return result + (last_window(r),) if terminal else result

    @cache
    def split(d,origin):
        return trial.idle.phase_cuts(d)[origin]

    def run(i,d,origin,hits,mask,first_cost,slot_rates):
        return costs(d,kinds[i],split(d,origin),hits,mask,first_cost,slot_rates)
    return run


TERMS=("wall","exposed","idle_wait","work","host_gap","publish","read_cost","gate_cost",
       "wire_delta","warm_bridge","resident_bytes","idle")
ZERO = (0,0,0,0)
NEUTRAL = (0,0)


def last_window(row):
    """Certify Q0 issue at the final Down with HEAD, PI and ACK observed."""
    last = row["pi"][-1]
    if last["band"]!=TOP*BANDS-1 or last["ack"]!=BUNDLE:
        raise ValueError("missing final ACK")
    t = 0
    window = None
    for kind,key,gap,cost in row["timeline"]:
        t += gap
        if kind=="consume" and key==(TOP*BANDS-1,):
            window=(t,t+cost)
        t += cost
    if window is None or t != row["ticks"]:
        raise ValueError("missing terminal consumer")
    lo,hi=window
    head=max((h for _,end,h in row["reads"] if end<=lo),default=0)
    if (head!=row["jobs"] or any(p["joined"]>lo for p in row["pi"])
            or any(a<hi and lo<b for a,b,_ in row["reads"])
            or any(p[-2]<hi and lo<p[-1] for p in row["posts"])):
        return (0,0)
    return (hi-lo,t-hi)


def score(data, visits, *, bridge, donor="resident1", media=0, vi_bank=None, duty=0,
          home=HOT, donor_shared=0, include_rows=False):
    """Compare to the unmodified ordinary demand calendar at matching SD pressure."""
    run = body_clock(donor,media)
    gains, cold, details = [],[],Counter()
    base = []
    gates = Counter()
    per_fill = price(data["placement"],LINE)
    # Both slots are placed so that all payloads remain in their assigned bank.
    if any((addr>>20)!=((addr+52224-1)>>20) for addr in home):
        raise ValueError("crossing ordinary slot requires explicit geometry")
    rates = tuple(duty*(overlap(x,LINE,vi_bank)/LINE-donor_shared) for x in home)
    def first_delta(where):
        return round(per_fill*duty*(overlap(where,LINE,vi_bank)-LINE*donor_shared))
    regular = tuple(first_delta(x) for x in home)
    for initial,visit in visits:
        win = bare = 0
        for i,d,origin,hits,lines,fee in visit:
            old = run(i,d,origin,0,0,ZERO,NEUTRAL)
            bare += old[0]
            mask = mask_for(d,hits) if bridge else 0
            shifts = tuple(0 if hits>>rank&1 else
                           first_delta(addr) if addr else regular[0] for rank,addr in enumerate(lines))
            new = run(i,d,origin,hits,mask,shifts,rates)
            if data.get("terminal") and i<LAYERS-1:
                gates[(i+1,*new[-1])] += 1
            win += old[0]-new[0]-fee
            for j,key in enumerate(TERMS):
                details[key] += new[j]-old[j]
            details["control"] += fee
            if vi_bank is not None:
                for addr in lines:
                    if addr:
                        shared = overlap(addr,LINE,vi_bank)
                        details["fill_shared_bytes"] += shared
                        details["partial_fills"] += int(0<shared<LINE)
        gains.append(win*MS)
        base.append(bare)
        if initial:
            cold.append(win*MS)
    if sum(details[k] for k in TERMS[1:8])!=details["wall"]:
        raise ValueError("incomplete elapsed costs")
    stats = dict(gain_ms=mean(gains), cold_ms=mean(cold), faster=sum(g>0 for g in gains),
                 p05_ms=sorted(gains)[int(.05*len(gains))], worst_ms=min(gains),
                 cost_ms={k:details[k]*MS/len(gains) for k in (*TERMS[:9],"control")},
                 counters={k:v for k,v in details.items() if k not in TERMS[:9] and k!="control"})
    if include_rows:
        stats["positions_ms"] = gains
        if data.get("absolute"):
            stats["bare_count"] = base
    if gates:
        stats["terminal_histogram"]=[(*k,v) for k,v in sorted(gates.items())]
    return stats

def plan_job(spec):
    data = STATE
    name,mode,h,page,swap,deep = spec
    visits, detail, records = history(data,mode,h,page=page,swap=swap)
    if data["tag"]=="v8-matched" and not page and name in ("admit3","static4","layer4"):
        if any(detail["totals"][k]!=v for k,v in data["reference"][mode].items()):
            raise ValueError("does not recover stress replay hit/fill/eviction counts")
    n = len(visits)
    cold = sum(v[0] for v in visits)
    ids = sorted(data["ids"][:h+8]) if mode else []
    if ids:
        initial = [linked.head_replay(m,0,row_bytes=630)["count"] for m in data["mirrors"]]
        head = cs.head_gain(data,ids,initial)
        head = [(x*(n-cold)/n-250*16)*MS for x in head]
    else:
        head = [0,0]
    detail.update(mode=mode,persistent=h,ids=ids,head_ms=head,search={})
    results = detail["search"]
    for donor in cs.DONORS:
        for bridge in (False,True):
            for media in ((0,10,20) if deep else (0,)):
                s=score(data,visits,bridge=bridge,media=media,donor=donor,include_rows=deep)
                s["with_head_ms"]=[s["gain_ms"]+hgain for hgain in head]
                results[f"{donor}/{media}/{int(bridge)}"]=s
    if deep:
        detail["lines"] = records
        # Conditioned on warm bridge eligibility and ordinary hot launches in
        # bank 6. These prices isolate fills before the system-level comparison.
        detail["redirect"] = {}
        for bank in (0,3,4,5,6,7):
            for duty,label in ((DUTY,"duty"),(1,"active")):
                key = f"{bank}/{label}"
                s = score(data,visits,bridge=True,vi_bank=bank,duty=duty)
                s["delta_ms"] = results["resident1/0/1"]["gain_ms"] - s["gain_ms"]
                detail["redirect"][key] = s
        total=detail["totals"]["fills"]
        detail["copy_sensitivity"]=dict(extra_read_write_bytes=2*LINE*total,
            serial_ms_per_token_at_MBps={str(v):2*LINE*total/(v*1000*n) for v in (100,250,500,1000)})
    return name,detail


def study(data,workers,full,*,focus=False):
    global STATE
    STATE=data
    body_clock.cache_clear()
    start=perf_counter()
    plans = [(BASE,None,0,False,False,not focus)]
    for prefix in ("admit","layer","static","exposure"):
        for h in (range(40) if full else (3,4,8,10,39)):
            if h==39 and prefix!="exposure":
                continue  # All 39-band variants are identical with no expert lines.
            name=f"{prefix}{h}"
            if focus and name not in ("layer4","admit3","exposure4","exposure8","exposure10","exposure39"):
                continue
            plans.append((name,prefix,h,False,False,name in CASES and not focus))
    for prefix,h in (("admit",3),("layer",4),("static",4),("exposure",3),
                     ("exposure",4),("exposure",8),("exposure",10)):
        if focus:
            break
        for tag,page,swap in (("page",True,False),("swap",False,True)):
            plans.append((f"{prefix}{h}_{tag}",prefix,h,page,swap,True))
    with get_context("fork").Pool(workers) as pool:
        out=dict(pool.map(plan_job,plans,chunksize=1))
    order={}
    for bridge in (0,1):
        def value(k):
            return min(out[k]["search"][f"{d}/0/{bridge}"]["with_head_ms"][0] for d in cs.DONORS)
        order[str(bridge)] = sorted([[k,value(k)] for k in out if "_" not in k],
                                     key=lambda item:-item[1])
    switches={}
    for bridge in (0,1):
        for mirror in (0,1):
            for donor in cs.DONORS:
                key=f"{donor}/0/{bridge}"
                def gain(k):
                    return out[k]["search"][key]["with_head_ms"][mirror]
                def fills(k):
                    return out[k]["totals"]["fills"]
                denom=fills("layer4")-fills("admit3")
                diff=gain("layer4")-gain("admit3")
                switches[f"{key}/p{mirror}"]=dict(layer_minus_admit_ms=diff,
                    incremental_fills=denom,us_per_extra_fill_to_tie=1000*diff*len(data["positions"])/denom
                    if denom else None)
    return dict(tag=data["tag"],positions=len(data["positions"]),line_fields=LOG,results=out,
                winners=order,comparisons=switches,seconds=perf_counter()-start,
                active_count=data["placement"],inactive_count=0,frame_duty=DUTY,
                assumptions="fixed logical visibility, physical active price interpolated for 27,648 B. "
                "No Q0 or extra head placement credit in these rankings.")


def evaluate(stream,data,args):
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--focus",action="store_true")
    options=parser.parse_args(args)
    print(json.dumps(study(data,options.workers,options.full,focus=options.focus),
                     allow_nan=False,separators=(",",":")))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.5
