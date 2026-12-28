"""Reprice held-out V8 expert placements with real PI cuts and byte fences.

The storage side is prospective. Rates and host operations transfer from the
two Image C donors, with a separate media sensitivity. Only relative times
at fixed attention code, cache policy, math and prefill are comparable.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from itertools import pairwise, product
import json
from math import ceil
from multiprocessing import get_context
from statistics import fmean

from . import v6_cache_audit as audit, v6_cache_map as display
from . import v6_consumer_pack as v6c, v6_event_trial as trial, v6_packed_experts as px
from . import v6_lease_routes as leases, v6_prefix_depth as depth, v6_trace
from .v6_cache_pins import rebind
from .v6_cache_search import DONORS
from .v6_cart_prefix import FIXED, WRAP, read, verify_geometry
from .v6_pi_lookahead import ExpertPrep, InlineIssue, Policy, RankBridge, SplitProbe, simulate
from .v6_prefetch_table import PATCH
from .v6_schedule import BANDS, BUNDLE, K144, SECTOR, LAYERS, MS, PAGE, TOP


@dataclass(frozen=True)
class Arm:
    cap: int
    width: int
    stride: int
    repack: bool=False
    ranked: bool=True
    mode: str="native"
    groups: bool=False

    def slots(self):
        if px.extra_slots(self.mode):
            if (self.width,self.stride,self.repack,self.ranked,self.groups)!=(108,108,True,True,True):
                raise ValueError("retired pages need the original 213 whole-band layout")
            return px.tail_slots(self.cap,self.mode)
        return px.bind_slots(self.cap,self.width,self.stride,repack=self.repack,
                             ranked=self.ranked,groups=self.groups)


ARMS={
    "aligned0":Arm(0,136,256), "aligned62":Arm(62,136,256),
    "dense62":Arm(62,136,136,ranked=False),
    "dense116":Arm(116,136,136,ranked=False), "rank116":Arm(116,136,136),
    "dense176":Arm(176,136,136,True,False), "rank176":Arm(176,136,136,True),
    "half124":Arm(124,128,128), "half193":Arm(193,128,128,True),
    "band62":Arm(62,108,256), "band124":Arm(124,108,128),
    "band193":Arm(193,108,128,True), "band146":Arm(146,108,108),
    "band219":Arm(219,108,108,True),
    **{f"seven{cap}":Arm(cap,108,108,cap>138,mode="slots",groups=True)
       for cap in (124,138,193,213,219)},
    "seven_linear219":Arm(219,108,108,True,mode="bands",groups=True),
    **{f"tail{cap}":Arm(cap,108,108,True,mode="tail",groups=True)
       for cap in range(213,220)},
    **{f"pocket{cap}":Arm(cap,108,108,True,mode="pocket",groups=True)
       for cap in range(213,220)},
    **{f"{mode}{cap}":Arm(cap,108,stride,repack,mode=mode)
       for mode in ("bands","slots")
       for cap,stride,repack in ((0,256,False),(62,256,False),(124,128,False),(146,108,False),
                                 (193,128,True),(219,108,True))}
}
RATE=23027*MS
STATE=None


def observations(root):
    folder=root/"console-cycle-20261227/joint/placement/wide"
    data=display.inputs(root,"v8-matched")
    primary=read(folder/"packed/capacity/price.json")
    extra=read(folder/"packed/extra/price.json")
    geom=read(folder/"packed/geometry/geometry.json")
    body=read(folder/"tight-body/price.json")
    if (primary["positions"]!=extra["positions"] or primary["positions"]!=body["positions"] or
            primary["input_ids"]!=extra["input_ids"] or data["layout"]!=primary["body_inputs"]["layer_geometry"]):
        raise ValueError("mismatched V8 input history or precision")
    for cap in ("0","62"):
        if primary["schedules"][cap]!=extra["schedules"][cap]:
            raise ValueError("crossover schedules differ")
    cal=body["geometry"]["tight_plus1024"]
    verify_geometry(cal)
    if cal["occupied_extents"]!=[list(px.LAYOUT)]:
        raise ValueError("wrong attention map")
    data["schedules"]={**primary["schedules"],**extra["schedules"]}
    data["prompts"]=primary["prompt_lengths"]
    data["routes"]=(root.parent/"v6-weight-c128-20261227/routes/routes.tsv").read_text().splitlines()
    data["weights"]=read(root/"console-cycle-20261227/search/depth/search.json")["weights"]
    data["early"]={k:primary["body_inputs"][k] for k in DONORS}
    data["sources"]=geom["layer_layout"]
    score=folder/"packed/crossing/physical/score.json"
    if score.is_file():
        data["crossings"]=read(score)["shapes"]
    issue=folder/"packed/issue/physical/score.json"
    if issue.is_file():
        measured=read(issue)
        data["issue"]={k:measured[k] for k in ("price","whole","by_left","words","starts","view")}
    data["limits"]={}
    for donor,clock in product(DONORS,("donor","wide")):
        prices=body["donors"][donor][clock]["tight_plus1024"]
        case=prices["cases"]["62"]
        if case["router_extra_poll_idle_sum_count"] or case["router_late_jobs"]:
            raise ValueError("reference has visible early wait")
        data["limits"][donor+"/"+clock]=dict(
            slack=case["min_router_slack_by_layer"],
            required=[a["pieces"][0]["terminal_or_combine_min"] for a in prices["timing"]],
            base=[row[0]-row[4] for row in case["rows"]])
    return data


def selection(prompts,weights,cap,deferred=(), *, predictor=None):
    """Generate capacities with held-out selection or a supplied fixed predictor.

    No prospective destination is treated as populated before the original
    eight-job observation. Keep the logical IDs until physical binding. A
    supplied predictor must have been trained independently of the scored
    prompts; this function does not fit it or validate its provenance.
    """
    if not 0<=cap<=LAYERS*24-FIXED:
        raise ValueError("unsupported number of extra keys")
    if len(set(deferred))!=len(deferred) or any(not 0<=j<FIXED for j in deferred):
        raise ValueError("unknown initial pin")
    tape=dict(rows=[],pins_by_fold=[],eligible_slot_by_fold=[],early_landing=[],
              prior_fill_consumers=[],controller_inputs=[])
    for fold,seq in enumerate(prompts):
        tables=leases.fit(prompts,fold,weights) if predictor is None else predictor
        ranked=tables.programs.order[:FIXED+cap]
        if len(ranked)!=FIXED+cap or any(k%2 for i,k in ranked):
            raise ValueError("missing or non-prefix selection")
        pins=[[i,k//2,px.PINS[j] if j<FIXED else None,(i*24+k//2)*BUNDLE]
              for j,(i,k) in enumerate(ranked)]
        tape["pins_by_fold"].append(pins)
        extra=[[i,k,j,sector,px.FULL] for j,(i,k,_,sector) in enumerate(pins[FIXED:])]
        tape["eligible_slot_by_fold"].append(extra)
        owners={(i,k) for i,k,*_ in extra}
        valid=[[0]*24 for _ in range(LAYERS)]
        for j,(i,k,_,_) in enumerate(pins[:FIXED]):
            if j in deferred:
                owners.add((i,k))
            else:
                valid[i][k]=1
        seen={}
        cursor=0
        for step,(orders,item) in enumerate(zip(tables.causal(seq),seq[1:],strict=True),1):
            layers,arrivals,prior=[],[],[]
            fees=Counter(page0_checks=0,fills=0,deep_patches=0,body_wraps=0)
            for i,(order,keys) in enumerate(zip(orders,item.layers,strict=True)):
                choices,ready,_=depth.slate(order,valid[i],4)
                depths=[ready[k] for k in keys]
                layers.append([list(keys),depths,cursor,[list(c) for c in choices]])
                prior.append([[k,None,seen[i,k]] for k in keys if (i,k) in seen])
                jobs=[[j,k,None,cursor+j+1,cursor+8,(24*i+k)*BUNDLE]
                      for j,(k,p) in enumerate(choices) if p==0 and (i,k) in owners]
                arrivals.append(jobs)
                for j,k,_,minimum,_,_ in jobs:
                    if valid[i][k]:
                        raise ValueError("duplicate redirect")
                    valid[i][k]=1
                    seen[i,k]=minimum
                fees["page0_checks"]+=sum(p==0 for k,p in choices) if owners else 0
                fees["fills"]+=len(jobs)
                fees["deep_patches"]+=sum(p>=2 for k,p in choices)
                fees["body_wraps"]+=cursor%64+8>64
                cursor+=8+TOP*len(K144)-sum(depths)
            tape["rows"].append([fold,step,layers])
            tape["early_landing"].append(arrivals)
            tape["prior_fill_consumers"].append(prior)
            tape["controller_inputs"].append(dict(fees))
    if deferred:
        tape["deferred"]=deferred
    return tape


def deferred_slots(arm,boot):
    """Only an identical prefix at its existing address may survive transition."""
    if boot=="empty":
        return tuple(range(FIXED))
    if boot=="existing":
        return tuple(j for j,x in enumerate(arm.slots()[:FIXED]) if x!=px.PINS[j])
    if boot!="installed":
        raise ValueError("unknown initialization policy")
    return ()


def extend_schedules(data,names,boot):
    required={}
    for name in names:
        arm=ARMS[name]
        deferred=deferred_slots(arm,boot)
        if required.setdefault(arm.cap,deferred)!=deferred:
            raise ValueError("incompatible start states for one capacity")
    caps=set(required)
    missing={cap for cap in caps if str(cap) not in data["schedules"]}
    if not missing and not any(required.values()):
        return
    trace,_=v6_trace.read_trace(data["routes"])
    prompts=list(trace[4,"matched"].values())
    if [p[0].n_input for p in prompts]!=data["prompts"]:
        raise ValueError("unexpected prompt lengths")
    # Check both ends of the new interval against the independent exports.
    for cap in sorted(missing|{193,219}):
        tape=selection(prompts,data["weights"],cap)
        if cap not in missing:
            old=data["schedules"][str(cap)]
            for key,values in tape.items():
                if key=="controller_inputs":
                    if any(any(row[k]!=other[k] for k in row)
                           for row,other in zip(values,old[key],strict=True)):
                        raise ValueError(f"controller mismatch at {cap}")
                elif values!=old[key]:
                    raise ValueError(f"selector mismatch in {key} at {cap}")
        else:
            data["schedules"][str(cap)]=tape
    for cap,deferred in required.items():
        if deferred:
            data["schedules"][str(cap)]=selection(prompts,data["weights"],cap,deferred)


def ownership(arm,tape,positions,sources,*,native=False):
    """Redirect only an existing page-zero read and require the full-list HEAD."""
    slots=arm.slots()
    deferred=tape.get("deferred",())
    eligible=arm.cap+len(deferred)
    warm=v6c.warm(arm.width) if native else px.warm(arm.width,arm.mode)
    reserved=px.extra_slots(arm.mode)
    px.check_writer(arm.mode,((addr,addr+warm[1]*SECTOR) for addr in slots),outstanding=0)
    if native and (slots[:FIXED] != tuple(px.PINS[:FIXED]) or
                   any(a+warm[1]*SECTOR>b for a,b in pairwise(sorted(slots)))):
        raise ValueError("native placement changes legacy starts or overlaps")
    fills=Counter()
    uses=Counter()
    result=[]
    extra={"loads":Counter(),"uses":Counter(),"first":{}}
    for j,((f,step,base),(fold,s,layers)) in enumerate(zip(positions,tape["rows"],strict=True)):
        if (fold,s)!=(f,step) or len(layers)!=LAYERS:
            raise ValueError("wrong position")
        if step==1:
            mapping={}
            valid={}
            seen={}
            cursor=0
            for index,((layer,k,old,logical),addr) in enumerate(zip(tape["pins_by_fold"][f],slots,strict=True)):
                if (not 0<=layer<LAYERS or not 0<=k<24 or (layer,k) in mapping or
                        logical!=(layer*24+k)*BUNDLE):
                    raise ValueError("invalid source selection")
                if index<FIXED:
                    if old!=px.PINS[index]:
                        raise ValueError("legacy address mismatch")
                    if index not in deferred:
                        valid[layer,k]=addr
                else:
                    entry=tape["eligible_slot_by_fold"][f][index-FIXED]
                    if entry!=[layer,k,index-FIXED,logical,136]:
                        raise ValueError("new member changed")
                mapping[layer,k]=addr
        deep=checks=wraps=updates=0
        sequence=[]
        for layer,(keys,depth,first,slate) in enumerate(layers):
            if first!=cursor or len(slate)!=8 or keys!=base[layer][0]:
                raise ValueError("rank or phase changed")
            source=sources[layer]
            if source["layer"]!=layer:
                raise ValueError("unexpected physical source order")
            homes={k:[valid[layer,k]] if (layer,k) in valid else [] for k in range(24)}
            arrivals=[]
            jobs=[]
            wraps+=first%64+8>64
            for ix,(k,p) in enumerate(slate):
                if not 0<=p<4 or p!=len(homes[k]):
                    raise ValueError("not a contiguous warm prefix")
                checks+=p==0
                deep+=p>=2
                addr=px.SLATE[ix]
                if p==0 and (layer,k) in mapping:
                    addr=mapping[layer,k]
                    arrivals.append([ix,k,first+ix+1,first+8,(24*layer+k)*BUNDLE])
                homes[k].append(addr)
                n=warm[p+1]-warm[p]
                if not 0<n<=PAGE:
                    raise ValueError("unsupported SD job")
                jobs.append((source["bases_by_key"][k]+warm[p],n,addr))
            pending=[[i,k,a,b,e] for i,k,_,a,b,e in tape["early_landing"][j][layer]]
            prior=sorted([k,seen[layer,k]] for k in keys if (layer,k) in seen)
            saved=sorted([k,h] for k,_,h in tape["prior_fill_consumers"][j][layer])
            if saved!=prior or pending!=arrivals or [len(homes[k]) for k in keys]!=depth:
                raise ValueError("early observation or route changed")
            writes=sorted((a,a+n*SECTOR) for _,n,a in jobs)
            if any(end>start for (_,end),(start,_) in pairwise(writes)):
                raise ValueError("overlapping writes")
            # Use after the ordinary full HEAD poll, never on raw completion.
            for ix,k,min_head,head,logical in arrivals:
                if not min_head<=head==first+8 or (layer,k) in valid:
                    raise ValueError("invalid admission")
                seen[layer,k]=min_head
                valid[layer,k]=mapping[layer,k]
                if mapping[layer,k] in reserved:
                    index=reserved.index(mapping[layer,k])
                    extra["loads"][index]+=1
                    extra["first"][f"{f}/{index}"]=[step,layer,k,min_head,head,logical]
                updates+=1
                fills[f,layer,k]+=1
            for k in keys:
                if (layer,k) in seen:
                    uses[f,layer,k]+=1
                    if mapping[layer,k] in reserved:
                        extra["uses"][reserved.index(mapping[layer,k])]+=1
            owners=tuple(tuple(homes[k]) for k in keys)
            sequence.append((owners,jobs))
            cursor=first+8+40-sum(depth)
        c=tape["controller_inputs"][j]
        if ((eligible and checks!=c["page0_checks"]) or
                (updates,deep,wraps)!=(c["fills"],c["deep_patches"],c["body_wraps"])):
            raise ValueError("tariffs differ")
        tariff=(16*checks+128*updates+192*(step==1)) if eligible else 0
        result.append((sequence,(PATCH*deep,WRAP*wraps,tariff)))
    if any(n!=1 for n in fills.values()):
        raise ValueError("duplicate persistent fill")
    summary=dict(fills=len(fills),no_use=sum(uses[k]==0 for k in fills),
                 uses=sum(uses.values()),never_filled=len(tape["pins_by_fold"])*eligible-len(fills))
    if reserved:
        summary["tail"]=extra
    return result,summary


def tariff_service(service,down,width,d,media,mode="native",*,native=False,release="logical"):
    dat=list(service.dat)
    for rank,depth in enumerate(d):
        cuts=(v6c.demand_edges(down,width,depth,rank,release)[0] if native
              else px.cold(down,width,depth,mode))
        for j,(lo,hi) in enumerate(pairwise(cuts)):
            k=10*rank+j
            actual=max(1,dat[k]-round((K144[j]-(hi-lo))*SECTOR/RATE))
            dat[k]=ceil(actual*(100+media)/100) if media else actual
    return replace(service,dat=tuple(dat))


@cache
def splits(depths):
    return trial.idle.phase_cuts(depths)


@cache
def tape_for(cap,policy):
    data=STATE
    tape=data["schedules"][str(cap)]
    positions,_=rebind(data["positions"],tape["rows"])
    if not cap and not tape.get("deferred") and positions!=data["positions"]:
        raise ValueError("changed original depths")
    mode,h=display.PLANS[policy]
    visits,hist,_=audit.history(dict(data,positions=positions),mode,h)
    return visits,hist["totals"]


@cache
def bindings(arm):
    data=STATE
    tape=data["schedules"][str(arm.cap)]
    return ownership(arm,tape,data["positions"],data["sources"])

TERMS=("exposed","work","idle_wait","host_gap","publish","read_cost","gate_cost")
EXTRA=("resident_bytes","warm_bridge","idle","polls","wire_delta","pi","three_piece",
       "split_first","split_second","split_third","lost_bridge","pi_bytes","demand_sectors",
       "crossing","page_debit","sync_bytes","sync_service","sync_requests",
       "carried_bytes","carried_service","carried_requests","reentries","reentry_fee",
       "address_reads","address_cost","matched_second","second_cost",
       "left_14336","left_1024","left_14848","left_1536","address_misses","miss_cost",
       "descriptor_cost","cold_jobs")


ISSUE=("legacy","direct","lookup","low","center","high","after","mean","tail")


def issue_prices(measured,case):
    """Transfer observed marginal charges only. Keep the two controls separable.

    direct changes only the second launch. lookup changes only the address
    source. Tail applies each pooled p95 on every operation as a stress test.
    """
    if case=="legacy":
        return None
    if (case not in ISSUE or measured["words"]!=6193152 or measured["starts"]!=1408 or
            measured["view"]["width"]!=320):
        raise ValueError("unrecognized issue27 calibration")
    def price(record,stats,n):
        if (stats["n"]!=n or not 0<=record["low"]<=record["center"]<=record["high"]):
            raise ValueError("incomplete paired issue27 timing")
        if case in ("mean","tail"):
            return round(stats["mean" if case=="mean" else "p95"])
        return round(record[case if case in ("low","high") else "center"])
    raw=measured["price"]
    lookup=price(raw["lookup"],measured["whole"]["lookup"]["all"],192)
    second={(27648,int(k)):price(row,measured["by_left"][k]["second"]["all"],64)
            for k,row in raw["second"].items()}
    if set(second)!={(27648,n) for n in (14336,1024,14848,1536)}:
        raise ValueError("unverified owner lengths")
    return InlineIssue({} if case=="lookup" else second,0 if case=="direct" else lookup,
                       case=="after")


def crossing_prices(shapes,edge):
    """Use only the measured service difference. The host is already timed.

    The two endpoints give a sampling sensitivity, not a confidence interval.
    A negative marginal estimate earns no speedup over an ordinary request.
    """
    prices={}
    for key,row in shapes.items():
        n,left=map(int,key.split("/"))
        pair=row["cross_minus_plain"]
        if (not 0<left<n<=65536 or (n|left)&7 or pair["wire"]["n"]!=4):
            raise ValueError("missing or invalid paired seam measurement")
        lo,hi=pair["median_interval"]
        center=pair["wire"]["median"]
        if not lo<=center<=hi:
            raise ValueError("unordered crossing brackets")
        prices[n,left]=max(0,round({"early":lo,"center":center,"late":hi}[edge]))
    if not prices:
        raise ValueError("no crossing control")
    return prices


@cache
def engine(donor,media,width,order,mode,reissue,reentry=None,issue="legacy",
           miss_cost=0,descriptor_cost=0,consumer=None,detail=False,*,native=False,release="logical",
           prep=None,row_probe=None):
    """Bind the native expert clock, optionally with an ExpertPrep or factory(down)."""
    if prep is not None and (not native or not (isinstance(prep, ExpertPrep) or callable(prep))):
        raise ValueError("expert prep requires native replay")
    if row_probe is not None and (not native or not isinstance(row_probe, SplitProbe)):
        raise ValueError("row probe requires native replay")
    data=STATE
    service=next(s for x in data["donors"] if (s:=trial.idle.prices(x,"phase")[0]).name==donor)
    timing=trial.fit(data["range_ledger"],continuous=True)
    table=crossing_prices(data["crossings"],reissue) if isinstance(reissue,str) else None
    shapes=frozenset(table) if table else reissue>=0
    inline=isinstance(reentry,str)
    if inline:
        reentry=int(reentry.removeprefix("inline"))
    calibration=issue_prices(data.get("issue"),issue)
    if native and (width != 111 or reentry is not None or reissue != -1):
        raise ValueError("native runs require 111 sectors and explicit split joins")
    if release != "logical" and not native:
        raise ValueError("release variants require native packing")
    warm=v6c.warm(width) if native else px.warm(width,mode)

    @cache
    def channel(down,d,bound):
        return tariff_service(service,down,width,d,media,mode,native=native,release=bound)

    @cache
    def prep_for(down):
        plan = prep(down) if callable(prep) else prep
        if not isinstance(plan, ExpertPrep) or (down != 420 and plan.q6_setup):
            raise ValueError("expert prep must match the native down format")
        # A zero-cost Q6 upload still changes the image and requires a reload.
        return replace(plan, q6_setup=(plan.q6_setup or 0) if down == 420 else None)

    @lru_cache(32000)
    def run(down,d,phase,hits,shared,owners,indexed,misses,short_ranks=(),*,problem=False):
        local_timing=timing if consumer is None else consumer(timing,down)
        if not native and short_ranks:
            raise ValueError("a variable prefix needs native ownership")
        bound=v6c.bind_staging(owners,release,short_ranks) if native else release
        service_now=channel(down,d,bound)
        if native:
            if hits or any(shared) or indexed or misses:
                raise ValueError("native replay does not price RDRAM placement or address cache")
            placement,plan=px.v6c_transfers(down,owners,release=bound)
        else:
            placement,plan=px.transfers(down,width,owners,hits,mode,shapes)
        mask=px.bridge_mask(plan,hits)
        original=trial.index(d)
        priority=data["masks"][original] if order=="saved" else (15 if order=="long" else 0)
        def resident(i,off,n):
            return not i%BANDS and bool(hits>>(i//BANDS)&1)
        crossed=page_cost=0
        def delta(i,part,off,n,ticks):
            nonlocal crossed,page_cost
            addr=plan.rows[i][1][part][0]
            left=px.PI_PAGE_BYTES-addr%px.PI_PAGE_BYTES
            fee=0
            if left<n:
                if not shapes:
                    raise ValueError("unexpected cross-page request")
                fee=table[n,left] if table else reissue
                crossed+=1
                page_cost+=fee
            if i%BANDS or not shared[i//BANDS]:
                return fee
            address=shared[i//BANDS]+plan.rows[i][1][part][2]
            return fee+round(display.FRACTION*audit.price(data["placement"],n)*audit.overlap(address,n,3))
        opts=dict(
                     placement=placement,packed=plan,redispatch=True,split=phase,
                     timing=local_timing,bridge=RankBridge(mask=mask) if mask else None,
                     resident=resident if hits else None,wire_delta=delta if any(shared) or shapes else None,
                     reentry=reentry,inline=inline,issue_cost=calibration,indexed=indexed,detail=detail,
                     misses=misses,miss_cost=miss_cost,descriptor_cost=descriptor_cost,
                     prep=prep_for(down) if prep is not None else None,
                     row_probe=row_probe if down == 420 else None)
        policy=Policy(longer=True,rank_mask=priority)
        if problem:
            return service_now,d,policy,opts
        row=simulate(service_now,d,policy,**opts)
        stats=row["stats"]
        stats.update(crossing=crossed,page_debit=page_cost,cold_jobs=row["jobs"])
        if (sum(stats.get(k,0) for k in TERMS)!=row["ticks"] or
                stats.get("resident_bytes",0)!=hits.bit_count()*audit.LINE or
                stats.get("warm_bridge",0)!=mask.bit_count()):
            raise ValueError("wire, cache or clock ownership mismatch")
        stats["pi"]=sum(len(ps) for _,ps in plan.rows)-hits.bit_count()
        stats["pi_bytes"]=TOP*plan.bundle_bytes-hits.bit_count()*audit.LINE
        if (stats.get("carried_bytes",0)+stats.get("sync_bytes",0)!=stats["pi_bytes"] or
                stats.get("carried_requests",0)+stats.get("sync_requests",0)!=stats["pi"]):
            raise ValueError("split byte or request count discrepancy")
        stats["three_piece"]=sum(len(parts)>2 for _,parts in plan.rows)
        ends=bound.ends if isinstance(bound,v6c.StagedCut) else tuple(warm[depth] for depth in d)
        stats["demand_sectors"]=TOP*(plan.bundle_bytes//SECTOR)-sum(ends)
        for j,k in enumerate(("first","second","third")):
            stats["split_"+k]=sum(len(plan.rows[r*BANDS+j][1])>1 for r in range(TOP))
        stats["lost_bridge"]=sum(bool(d[r] and not (hits>>r)&1) for r in range(1,TOP))-mask.bit_count()
        terms=TERMS+EXTRA
        if native:
            stats["matched_carries"]=local_timing.matched_carries
            stats["unmatched_carries"]=local_timing.unmatched_carries+stats.get("warm_bridge",0)
            stats["paired_work_delta"]=local_timing.paired_work_delta
            terms+=NATIVE_TERMS
            if prep is not None and prep_for(down).activation_carry is not None:
                terms+=ACTIVATION_TERMS
            if row_probe is not None:
                terms+=ROW_PROBE_TERMS
        result=(row["ticks"],tuple(stats.get(k,0) for k in terms),stats.get("terminal_window",0))
        if native and detail:
            row["demand_dat"]=[service_now.dat[rank*10+j]
                               for rank,depth in enumerate(d) for j in range(10-depth)]
            row["visibility"]=service_now.visibility
        return (*result,row) if detail else result
    return run


NATIVE_TERMS=("matched_carries","unmatched_carries","paired_work_delta")
ACTIVATION_TERMS=("activation","activation_prep_delta","gate_checks","gate_ready")
ROW_PROBE_TERMS=("row_checks","row_hits")


def clock_equivalent(owners,width):
    """Canonicalize only the addresses with identical transfer lengths.

    The service model has no absolute cartridge-bank term. Every early page
    after page zero is page-aligned. Keep each page-zero seam phase exactly
    if it can split a request. Assign distinct representative address ranges.
    """
    result=[]
    for r,hot in enumerate(owners):
        if not hot:
            result.append(())
        else:
            phase=hot[0]%px.PI_PAGE_BYTES
            base=px.EXTENT[0]+r*5*px.PI_PAGE_BYTES
            if phase+width*SECTOR<=px.PI_PAGE_BYTES:
                phase=0
            result.append((base+phase,*(base+(i+1)*px.PI_PAGE_BYTES for i in range(1,len(hot)))))
    return tuple(result)


def early_margin(data,donor):
    """Lower bound on first observation time using the same eight-job control."""
    profile=data["early"][donor]
    raw=profile["sd_raw_count"]
    # The baseline first four warm jobs each cost at least 135 sectors
    # under the fractional proxy. Use this lower limit for all eight jobs.
    earliest=raw[-1]-len(raw)*round((PAGE-135)*SECTOR/RATE)
    variants=[data["limits"][donor+"/"+clock] for clock in ("donor","wide")]
    return [earliest+min(r["slack"][i] for r in variants) for i in range(LAYERS)]


def cold_mask(owners,slots,seen,scope):
    """Counterfactual indexed-load stalls, never a measured hit prediction.

    The 16-byte aligned array of 32-bit cart addresses holds four per line.
    Resolve once per retained prefix in rank order, before its first PI.
    """
    mask=0
    for rank,hot in enumerate(owners):
        if not hot or hot[0] in px.SLATE:
            continue
        slot=slots[hot[0]]
        line=slot//4
        if (scope=="all" or (scope=="tail" and px.SCRATCH<=hot[0]<px.LIMIT)
                or (scope in ("prompt","step") and line not in seen)):
            mask|=1<<rank
        seen.add(line)
    return mask


def score(spec):
    donor,name,media,policy,frame,order=spec[:6]
    reissue=spec[6] if len(spec)>6 else -1
    reentry=spec[7] if len(spec)>7 else None
    issue=spec[8] if len(spec)>8 else "legacy"
    miss_scope,miss_cost=spec[9:11] if len(spec)>9 else (None,0)
    descriptor_cost=spec[11] if len(spec)>11 else 0
    data=STATE
    arm=ARMS[name]
    refs,summary=bindings(arm)
    visits,cache_counts=tape_for(arm.cap,policy)
    run=engine(donor,media,arm.width,order,arm.mode,reissue,reentry,issue,miss_cost,descriptor_cost)
    slot_id={a:j for j,a in enumerate(arm.slots())}
    seen=set()
    kinds=audit.cs.kinds(data)
    minimum=early_margin(data,donor)
    service=data["early"][donor]
    window=10**9
    margin=10**9
    accounting=Counter()
    gains=[]
    hist=Counter()
    early=service["sd_raw_count"]
    for pos,((issued,fees),(_,layers)) in enumerate(zip(refs,visits,strict=True)):
        if data["positions"][pos][1]==1 or miss_scope=="step":
            seen.clear()
        ticks=0
        counters=Counter()
        for i,d,origin,hits,lines,fee in layers:
            owners,jobs=issued[i]
            if tuple(map(len,owners))!=d:
                raise ValueError("warm depth mismatch")
            end=early[-1]-sum(round((PAGE-n)*SECTOR/RATE) for _,n,_ in jobs)
            # Also stress the full early-list envelope. Continue only
            # when the ordinary first router sample sees every job.
            margin=min(margin,minimum[i]-ceil(end*(100+media)/100))
            shared=tuple(a if frame and a and audit.overlap(a,audit.LINE,3) else 0 for a in lines)
            index=splits(d)[origin]
            # Resolve only a retained first page. Temporary slate destinations
            # use the existing fixed addresses. Classify before canonicalizing.
            indexed=(sum(1<<r for r,hot in enumerate(owners) if hot and hot[0] not in px.SLATE)
                     if issue!="legacy" else 0)
            misses=cold_mask(owners,slot_id,seen,miss_scope) if miss_scope else 0
            total,parts,term=run(kinds[i],d,index,hits,shared,
                                 clock_equivalent(owners,arm.width),indexed,misses)
            if i<LAYERS-1:
                window=min(window,term)
                hist[i+1,term]+=1
                if term<max(data["limits"][donor+"/"+c]["required"][i+1] for c in ("wide","donor")):
                    raise ValueError("terminal preissue unavailable")
            ticks+=total+fee
            counters["cache_control"]+=fee
            for k,n in zip(TERMS+EXTRA,parts,strict=True):
                counters[k]+=n
            counters["early_sectors"]+=sum(n for _,n,_ in jobs)
        patch,wrap,tariff=fees
        counters.update(patch=patch,wrap=wrap,tariff=tariff)
        ticks+=sum(fees)
        if sum(counters[k] for k in (*TERMS,"cache_control","patch","wrap","tariff"))!=ticks:
            raise ValueError("clock does not sum")
        if counters["pi_bytes"]+counters["resident_bytes"]!=66960*SECTOR:
            raise ValueError("missing routed bytes")
        accounting.update(counters)
        gains.append([ticks,counters["early_sectors"],counters["demand_sectors"],counters["pi"]])
    if margin<=0 or sum(hist.values())!=len(visits)*(LAYERS-1):
        raise ValueError("unpriced visibility or missing terminal")
    return "/".join(map(str,spec)),dict(rows=gains,terms=dict(accounting),admissions=summary,
                rdram=cache_counts,min_router_slack=margin,min_terminal=window,
                terminals=[[*k,n] for k,n in sorted(hist.items())])


def evaluate(stream,data,args):
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    parser.add_argument("--boot",choices=("installed","existing","empty"),default="installed",
                        help="Begin with all 69 installed, only unchanged starts, or zero valid pins")
    parser.add_argument("--policy",choices=display.PLANS,default="exposure8")
    parser.add_argument("--donors",nargs="+",choices=DONORS,default=DONORS)
    parser.add_argument("--media",nargs="+",type=int,default=[0])
    parser.add_argument("--frame",nargs="+",type=int,choices=(0,1),default=[1])
    parser.add_argument("--order",nargs="+",choices=("saved","long","low"),default=["saved"])
    choices=parser.add_mutually_exclusive_group()
    choices.add_argument("--reissue",type=int,nargs="+",
                        help="Sensitivity only, constant extra Count for all contiguous crossings")
    choices.add_argument("--crossing",nargs="+",choices=("early","center","late"),
                         help="Measured paired Count, software splits outside measured shapes")
    parser.add_argument("--reentry",type=int,nargs="+",
                        help="Allow extra PI pieces on one consumer, with this additional Count per checkpoint")
    parser.add_argument("--inline",action="store_true",
                        help="Skip intervening outer loop and HEAD during already-ready reads")
    parser.add_argument("--issue",nargs="+",choices=ISSUE,
                        help="Apply measured warm lookup and low-first two-owner marginal costs")
    parser.add_argument("--miss-scope",choices=("prompt","step","all","tail"),nargs="+",
                        help="Charge once per line at prompt/step, on every access, or on six tail slots")
    parser.add_argument("--miss-count",type=int,nargs="+",
                        help="Hypothetical *additional* Count per lookup miss, before first actual PI")
    parser.add_argument("--descriptor-count",type=int,nargs="+",
                        help="Additional Count per demand descriptor on the CPU before publication")
    opt=parser.parse_args(args)
    global STATE
    STATE=data
    extend_schedules(data,opt.arms,opt.boot)
    for fn in (bindings,tape_for,engine):
        fn.cache_clear()
    specs=list(product(opt.donors,opt.arms,opt.media,[opt.policy],opt.frame,opt.order))
    if opt.reissue is not None:
        if min(opt.reissue)<0:
            parser.error("reissue costs must be nonnegative")
        specs=[(*s,cost) for s,cost in product(specs,opt.reissue)]
    if opt.crossing:
        if "crossings" not in data:
            parser.error("the verified physical crossing score is required")
        specs=[(*s,edge) for s,edge in product(specs,opt.crossing)]
    if opt.reentry:
        if min(opt.reentry)<0:
            parser.error("negative checkpoint fee")
        fees=[f"inline{f}" for f in opt.reentry] if opt.inline else opt.reentry
        specs=[(*s,fee) if len(s)==7 else (*s,-1,fee) for s,fee in product(specs,fees)]
    elif opt.inline:
        parser.error("--inline requires --reentry")
    if opt.issue:
        if ("issue" not in data or not opt.inline or opt.reentry!=[0] or opt.order!=["low"]):
            parser.error("--issue requires issue27 evidence, --order low --inline --reentry 0")
        specs=[(*s,case) for s,case in product(specs,opt.issue)]
    if opt.miss_scope or opt.miss_count:
        if (not opt.miss_scope or not opt.miss_count or min(opt.miss_count)<0
                or opt.issue!=["center"]):
            parser.error("use --issue center with both miss scope and nonnegative Count")
        specs=[(*s,scope,cost) for s,scope,cost in product(specs,opt.miss_scope,opt.miss_count)]
    if opt.descriptor_count:
        if min(opt.descriptor_count)<0 or opt.issue!=["center"]:
            parser.error("use --issue center with a nonnegative --descriptor-count")
        specs=[(*s,cost) if len(s)==11 else (*s,"none",0,cost)
               for s,cost in product(specs,opt.descriptor_count)]
    with get_context("fork").Pool(opt.workers) as pool:
        results=dict(pool.map(score,specs,chunksize=1))
    initial=({} if opt.boot=="installed" else dict(boot=opt.boot,
             deferred={k:deferred_slots(ARMS[k],opt.boot) for k in opt.arms}))
    if opt.issue:
        initial["issue"]=data["issue"]["price"]
    print(json.dumps(dict(**initial,cohort=[row[:2] for row in data["positions"]],
                          prompts=data["prompts"],arms={k:dict(**vars(ARMS[k]),slots=ARMS[k].slots()) for k in opt.arms},
                          fields=["ticks","early_sectors","demand_sectors","pi_requests"],
                          results=results),separators=(",",":"),allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.37
