"""Frozen-weight pre-attention SD scheduling on real V8 token histories.

The speculative network never chooses an expert for inference. Rank order,
stops, post-attention routing, arithmetic and prefix ownership come from
the reference reader. Launches and all cold falls-through use the same
native command, byte-fence, PI and consumer calendars as the control.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import replace
from functools import cache
import gzip
from itertools import pairwise
import json
import multiprocessing
from pathlib import Path

from . import v6_broad_experts as broad, v6_packed_replay as p
from . import v6_resource_limits as joined, v6_resource_run as runner
from . import v6_projection as projection, v6_trace, v6_service_order as service_order
from . import v6_readout_fill as fill
from .v6_pi_lookahead import ActivationCarry, ExpertPrep, SplitProbe
from .v6_schedule import LAYERS, SECTOR, MS

POLICIES = ("fixed", "one", "two", "short1", "short2", "round", "front", "all")
WARM = p.v6c.warm(111)
DOWNS = tuple(420 if i in joined.DOWNS else 288 for i in range(LAYERS))
SOURCES = broad.native_sources(DOWNS)
FIELDS = p.TERMS + p.EXTRA + p.NATIVE_TERMS
DONORS = ("resident1", "resident6")
RELEASE = "taper888"
KEY = "retain38/{}/signed-d"
ARM = KEY + "/d-complete"

# Each variable prefix maintains its existing logical K144 boundaries. Only
# the SD cuts and their addresses change. PI still splits at owner/page ends.
ALIGNED=("aligned","aligned-fused",*p.v6c.STAGED)
FUSED=("fused","aligned-fused",*p.v6c.STAGED)
WIDE=("wide","wide3","wide4","tablewide","aligned","fused","aligned-fused",*p.v6c.STAGED)
SLAB=256
POOL=p.px.SLATE
# Forecasts eligible for a shorter tail, work after a missed poll, round up.
LIMITS={"trim611":(1,False,False),"handoff611":(0,True,False),"budget611":(1,True,False),
        "cascade611":(4,False,False),"cascadehold611":(4,True,False),"fit611":(4,False,True)}
# Body variants first keep precisely the fit611 list so that PI scheduling
# is isolated. The final variant recalculates it for the shorter body.
LANDINGS={"ring611":(4,None,False),"value611":(2,"v",False),"part611":(2,"u",False),
          "query611":(2,"q",False),"ringvalue611":(4,"v",False),"ringpart611":(4,"u",False),
          "ringquery611":(4,"q",False),"refit611":(4,"v",True)}
LIMITS.update(dict.fromkeys(LANDINGS,LIMITS["fit611"]))
ISOLATE={"probe4only611":288,"probe6only611":420,**dict.fromkeys(LIMITS,288)}
TAIL=p.v6c.STAGED["stage611"]-p.v6c.STAGED["stage555"]
RETRY_SLOTS=12
HOT_CASES=("hot611","carry611","probe611","cautious611",*ISOLATE)
PREP_CASES=dict.fromkeys(("posted611","eager611",*HOT_CASES),"stage611")
CHECKPOINTS={"b106":("nominal",106),"row32":("nominal",None),"row32c":("cautious",None)}


def schedule_parts(label):
    """The first-readout selector is independent of decode and rank order."""
    core,sep,mode=label.partition("__")
    if sep and (mode not in ("phase",*fill.MODES[1:]) or core.split("+")[0].split(".")[0] not in ISOLATE):
        raise ValueError("unknown first-readout schedule "+label)
    return (*service_order.schedule(core),mode or "none")


def configuration(label):
    """Distinguish a PI scheduling change from a change to the prefetch policy."""
    base,arm,_=schedule_parts(label)
    name,sep,probe=base.partition("+")
    if arm and name not in ISOLATE:
        raise ValueError("rank pricing requires a staged control")
    if name not in POLICIES+WIDE+tuple(PREP_CASES) or (
            sep and (name not in ISOLATE or probe not in CHECKPOINTS)):
        raise ValueError("unknown schedule "+label)
    return name,probe


def pieces(layer,key,start,stop,lazy,edges=WARM):
    """Physical costs for a single expert in an at-most-eight-command list."""
    cold=start==0 and stop>0 and (layer,key) in lazy
    n=edges[stop]-edges[start+int(cold)]
    return int(cold)+(n+SLAB-1)//SLAB


def wide_issue(layer,cursor,valid,lazy,order,cap=4,*,front=False,align=False,edges=WARM):
    """Build a list using only forecasts, current valid owners and prefix lengths.

    One temporary cart page per SD command, with contiguous runs cut at
    page boundaries. A new persistent prefix always has its own command.
    No consumer enters until the full list HEAD has been observed.
    """
    if cap not in (3,4) or len(set(order[:8]))!=8 or len(POOL)!=8:
        raise ValueError("need eight ranked keys and physical pages")
    if any(y-x!=SLAB*SECTOR for x,y in pairwise(POOL)):
        raise ValueError("need contiguous staging")
    initial=[list(valid.get((layer,k),())) for k in range(24)]
    base=list(map(len,initial))
    ends=base[:]
    priority=order[:4]
    count=0

    def extend(k,target):
        nonlocal count
        while ends[k]<target:
            prev=pieces(layer,k,base[k],ends[k],lazy,edges)
            new=pieces(layer,k,base[k],ends[k]+1,lazy,edges)
            if count+new-prev>8:
                break
            count+=new-prev
            ends[k]+=1

    for depth in ((cap,) if front else range(1,cap+1)):
        for k in priority:
            extend(k,depth)
    # Use spare whole commands on later predictions. Do not replace a
    # leading forecast when its first page is already committed.
    for k in order[4:8]:
        if count==8:
            break
        extend(k,min(cap,ends[k]+1))
    if count<1:
        raise ValueError("no eligible missing page")

    jobs,admitted,pages=[],[],[]
    for k in order[:8]:
        a,b=base[k],ends[k]
        pages.extend((k,q) for q in range(a,b))
        origin=SOURCES[layer]["bases_by_key"][k]
        if a==0 and b>0 and (layer,k) in lazy:
            ix=len(jobs)
            addr=lazy[layer,k]
            jobs.append([origin,WARM[1],addr])
            admitted.append(dict(slot=ix,key=k,required_head=cursor+ix+1,full_head=cursor+count))
            initial[k].append(addr)
            a=1
        if a==b:
            continue
        start=edges[a]
        pad=0
        if align and edges[b]-start>SLAB:
            # Two 28,416 B Q4 bands are exactly 111 sectors. Start the
            # first read late enough to land on a complete pair at the
            # next physical page. Never spend another page or command.
            end_pair=(start+SLAB)//111*111
            space=(-(edges[b]-start))%SLAB
            if start+SLAB-end_pair<=space:
                pad=start+SLAB-end_pair
        addr=POOL[len(jobs)]+pad*SECTOR
        for q in range(a,b):
            initial[k].append(addr+(edges[q]-start)*SECTOR)
        off=start
        while off<edges[b]:
            n=min(SLAB-pad,edges[b]-off)
            jobs.append([origin+off,n,POOL[len(jobs)]+pad*SECTOR])
            pad=0
            off+=n
    spans=sorted((a,a+n*SECTOR) for _,n,a in jobs)
    if (len(jobs)!=count or any(b>c for (_,b),(c,_) in pairwise(spans)) or
            sum(n for _,n,_ in jobs)!=sum(edges[q+1]-edges[q] for k,q in pages)):
        raise ValueError("invalid grouped writes")
    for fill in admitted:
        key=layer,fill["key"]
        valid[key]=(lazy[key],)
    return initial,jobs,admitted,pages


def policy_order(policy, predicted, already, fallback):
    """Generate at most eight hints. Only examine the top eight proxy ranks.

    one/two replace at most one page per distinct forecast expert, then
    spend the remainder on the untouched causal lookup. short1/short2
    leave the rest of the list unissued. No overlapping page fills.
    """
    if policy not in POLICIES:
        raise ValueError("unknown hint policy")
    if policy=="fixed":
        return p.depth.slate(fallback,already,4)[0]
    if len(predicted)<8 or len(set(predicted[:8]))!=8:
        raise ValueError("need eight distinct forecasts")
    pages=list(already)
    jobs=[]
    def take(k):
        if pages[k]<4 and len(jobs)<8:
            jobs.append((k,pages[k]))
            pages[k]+=1

    if policy in ("one","two","short1","short2"):
        limit=1 if policy in ("one","short1") else 2
        for key in predicted[:8]:
            take(key)
            if len(jobs)==limit:
                break
        if policy.startswith("short") and jobs:
            return jobs
    else:
        # Round robin to depth 3 or exhaust the first two keys first.
        for end in (range(1,4) if policy!="front" else (3,)):
            for k in predicted[:4]:
                while pages[k]<end and len(jobs)<8:
                    take(k)
        for k in predicted[:8]:
            take(k)
    for k,page in fallback:
        if len(jobs)==8:
            break
        if page==pages[k]:
            take(k)
    if len(jobs)!=8:
        raise ValueError("lookup did not yield a complete slate")
    return jobs


def allocation(arena):
    fixed={(l,k):a for l,k,a in arena["fixed_starts"]}
    lazy={(l,k):a for l,k,a in arena["lazy_starts"]}
    homes={(h["layer"],h["key"]):h for h in arena["gap_slots"]}
    starts=tuple(fixed.values())+tuple(lazy.values())
    if (starts!=p.v6c.slots("stable213")[1] or len(fixed)!=69 or len(lazy)!=213
            or set(fixed)&set(lazy) or not set(homes)<=fixed.keys()):
        raise ValueError("invalid stable slot map")
    return fixed,lazy,homes


def initial(owner,turn):
    fixed,lazy,homes=owner
    state={key:(a,) for key,a in fixed.items()}
    for layer,key,depth in turn["seeded"]:
        tag=layer,key
        if tag in homes:
            h=homes[tag]
            if depth!=h["depth"] or WARM[depth]>h["sectors"]:
                raise ValueError("natural prefix too short")
            state[tag]=tuple(h["start"]+s*SECTOR for s in WARM[:depth])
        else:
            if depth!=1 or tag not in lazy:
                raise ValueError("illegal seeded prefix")
            state[tag]=(lazy[tag],)
    return state


def issue(layer,cursor,valid,lazy,slate):
    """Only the observed end of the entire early list makes a fill reusable."""
    initial=[list(valid.get((layer,k),())) for k in range(24)]
    jobs,admitted=[],[]
    for ix,(key,page) in enumerate(slate):
        if page!=len(initial[key]) or page>=4:
            raise ValueError("invalid or duplicate early page")
        addr=p.px.SLATE[ix]
        if page==0 and (layer,key) in lazy:
            addr=lazy[layer,key]
            admitted.append(dict(slot=ix,key=key,required_head=cursor+ix+1,full_head=cursor+len(slate)))
        first=SOURCES[layer]["bases_by_key"][key]+WARM[page]
        jobs.append([first,WARM[page+1]-WARM[page],addr])
        initial[key].append(addr)
    spans=sorted((a,a+n*SECTOR) for _,n,a in jobs)
    if any(b>c for (_,b),(c,_) in pairwise(spans)):
        raise ValueError("overlapping early writers")
    # Joined decode explicitly stalls if the full list HEAD is late.
    for fill in admitted:
        tag=layer,fill["key"]
        if tag in valid:
            raise ValueError("duplicate lazy admission")
        valid[tag]=(lazy[tag],)
    return initial,jobs,admitted


def release_for(case):
    case=PREP_CASES.get(case,case)
    if case in p.v6c.STAGED:
        return case
    return "taper888-fused" if case in FUSED else RELEASE


def staging_edges(case):
    return (*WARM[:-1],p.v6c.STAGED.get(case,WARM[-1]))


def pending_clock(decode,donor,slots=2):
    """Known layer, history length, previous Q0 and current descriptor sizes only."""
    src=decode["discovery"]
    pi=src["transport"][donor]
    svc=joined.Service(**next(s for s in src["services"] if s["name"]==donor))
    proj=decode["projection_clock"]
    reader=joined.reader_programs(pi,decode["physical"],proj)
    endpoints=decode["endpoints"][donor]

    @cache
    def raw(sizes):
        return joined.raw_service(endpoints,[(0,s,0) for s in sizes])[-1]

    def pending(layer,live,prev,jobs,landing=None):
        price=projection.v6_owned_window.enabled(proj,layer,slots,True,False,landing)
        action,_=joined.preissue(prev,layer,"auto",pi,decode["mix"],proj,price["q"] if price else 0)
        count=reader(layer,live,"grouped",action!="none",slots,"long",False,landing=landing)["count"]
        return raw(tuple(n for _,n,_ in jobs))-count-svc.poll//2
    return pending,svc


def trim_tails(layer,order,slate,jobs,pending,limit=1,round_up=False):
    """Reduce speculative suffixes in reverse prediction order, keeping all starts."""
    short=[]
    marginal=TAIL*SECTOR/p.RATE
    for key in reversed(order[4-limit:4]):
        if pending<=0 or (pending<marginal and not round_up):
            break
        if (key,3) not in slate:
            continue
        end=SOURCES[layer]["bases_by_key"][key]+p.v6c.STAGED["stage611"]
        pos,=[i for i,(src,n,_) in enumerate(jobs) if src+n==end]
        src,n,addr=jobs[pos]
        if n<=TAIL or not POOL[0]<=addr<POOL[-1]+SLAB*SECTOR:
            raise ValueError("prefix must end inside a temporary command")
        jobs[pos]=[src,n-TAIL,addr]
        pending-=marginal
        short.append(key)
    return tuple(short)


def hint_parts(panel,price):
    """Use the two middle whole calls to estimate stage boundaries on their shared wall."""
    mode="v6-router-hint"
    if (panel["target"]!=mode or panel["rom_zhash"]!=joined.PINS[mode]
            or panel["evidence"]!="MEASURED-PHYS" or panel["hz"]!=46875000):
        raise ValueError("need a calibrated W8 hint")
    a,b,c,d=sorted((r for r in panel["cases"] if r["fixture"]=="regular"),key=lambda r:r["wall"])
    total=b["wall"]+c["wall"]
    if total<=0 or total!=2*panel["clocks"]["regular"]["wall"]:
        raise ValueError("wrong median hint")
    elapsed=prev=0
    parts=[]
    for key,resource,text in (("act","cpu","prepare A12 input and write back"),
                              ("setup","consumer","load RSP program"),
                              ("work","consumer","RSP products and eight returns"),
                              ("drain","consumer","final SP return"),
                              ("rank_count","cpu","reduce and rank eight hints")):
        elapsed+=b[key]+c[key]
        end=round(elapsed*price/total)
        if end>prev:
            parts.append((end-prev,resource,text))
        prev=end
    if elapsed!=total or prev!=price:
        raise ValueError("unbalanced hint")
    return parts


def landing_hint(panel,proj,layer,role):
    """Return a single joined V6HL command at the matched fragment length."""
    if not role or not layer:
        return None
    bases=projection.addresses(proj["placement"])
    if role in ("v","u"):
        split=len(next(s for kind,b,s in projection.parts(layer,bases) if kind=="v" and b==0))>1
        if role=="u" and not split:
            return None
        role="u" if split else "v"
    fragment=projection.landing_part(layer,bases,role)
    clock=panel["clocks"][role]
    parts=clock["parts"]
    rows=[(parts[k],lane,text) for k,lane,text in (
        ("issue","cpu","body PI length write"),("pre_hint","cpu","enter hint"),
        ("act","cpu","prepare A12 input and write back"),
        ("setup","consumer","load RSP program"),("work","consumer","RSP products and eight returns"),
        ("drain","consumer","final SP return"),("rank_count","cpu","reduce and rank eight hints"),
        ("pre_join","cpu","enter PI join"),("join","cpu","PI status through idle"),
        ("clear","cpu","PI clear and leave")) if parts[k]>0]
    if clock["bytes"]!=fragment[3] or sum(t for t,_,_ in rows)!=clock["wall"]:
        raise ValueError("W8 PI window must close on its exact fragment")
    owned=projection.v6_owned_window.enabled(proj,layer,4,True,False,fragment)
    if owned:
        rows.insert(0,(owned["v"],"cpu","V0 clean-tag maintenance before LEN"))
    return fragment,sum(row[0] for row in rows),rows


def prep_plan(setup,case):
    """Schedule exactly the same measured input and image costs as layer_price."""
    if case not in PREP_CASES:
        return None,0
    active=setup["stream_panel"]["details"]
    gate=active["gate4"]["prep"]
    signed=setup["signed_panel"]["details"]["dn6/signed"]["prep"]
    early=gate["act"] if case=="eager611" else 0
    plans={}
    for down,dn in ((288,active["dn4"]["prep"]),(420,signed)):
        serial,port=dn["act"],None
        if case in HOT_CASES:
            clock=setup["activation_panel"]["clocks"]["dn4" if down==288 else "dn6"]
            serial=clock["serial"]
            if case!="hot611" and ISOLATE.get(case,down)==down:
                port=ActivationCarry(**clock["cautious" if case=="cautious611" else "carry"],
                                     gate_check=case!="carry611",measured_bytes=clock["bytes"])
        plans[down]=ExpertPrep(normalized=gate["act"]-early,q4_setup=gate["setup"],
                               down_activation=serial,q6_setup=dn["setup"] if down==420 else None,
                               activation_carry=port)
    return plans.__getitem__,early


def new_engine(physical,donor,detail,release=RELEASE,prep=None,row_probe=None):
    p.STATE=dict(donors=physical["donors"],range_ledger=physical["range_ledger"])
    clock=broad.bank_prices(physical["active"],"signed-d",signed=physical["signed"])
    return p.engine(donor,0,111,"long","native",-1,consumer=clock,detail=detail,
                    native=True,release=release,prep=prep,row_probe=row_probe)


def same_layer(row,ref):
    for k in ("early_slate","early_jobs","depths","cursor","keys","admitted","expert_count",
              "controller_count","body_wrap_count","terminal_window","terminal_eligible"):
        if ref[k]!=row[k]:
            raise ValueError(f"control mismatch at {row['id']}/{row['step']}/{row['layer']} {k}: {row[k]} vs {ref[k]}")


def first_fills(data,donor,valid,mode,start):
    """Drain a new list before granting any new ownership or reading the winner."""
    decode=data["decode"]
    service=joined.Service(**next(s for s in decode["discovery"]["services"] if s["name"]==donor))
    plan=fill.select(data["owner"],valid,data["selector"],"none" if mode=="phase" else mode,cursor=start)
    def price(**options):
        return fill.charge(plan,decode["endpoints"][donor],service,**options)
    cost=price()
    # Only the readout wall changes. Every scenario drains the same list
    # and leaves an identical phase, regardless of the final winner.
    costs={"high":price(profile="high")["count"],
           "stress":price(profile="high",work_scale=1.05,pi_scale=1.05,sd_scale=1.05)["count"]}
    return plan,dict(cost,mode=mode,start=start,keys=plan.keys,jobs=plan.jobs,sensitivity=costs)


def visits(case,donor,names,probe="",order_arm="",fill_mode="none",*,target=None,capture=None):
    """Use the unmodified true top four only after constructing each slate."""
    data=STATE
    base=data["archive"][ARM.format(donor)]
    prior=data["owner"]
    lazy=prior[1]
    prep,original_act=prep_plan(data["decode"],case)
    trim,handoff,round_up=LIMITS.get(case,(0,False,False))
    slots,land,refit=LANDINGS.get(case,(2,None,False))
    moves=[landing_hint(data.get("land_panel"),data["decode"]["projection_clock"],i,land)
           for i in range(LAYERS)] if land else [None]*LAYERS
    if trim or handoff:
        nominal,clock=pending_clock(data["decode"],DONORS[0],slots if refit else 2)
        if handoff:
            actual,device=pending_clock(data["decode"],donor)
            span=RETRY_SLOTS*(clock.poll+joined.IDLE_COUNT)
            def prepared(down):
                return replace(prep(down),normalized=0)
    active_down={d for d in (288,420) if prep and prep(d).activation_carry is not None}
    case=PREP_CASES.get(case,case)
    policy=release_for(case)
    # Layer zero retains the original single-page job cuts. Its temporary
    # homes need not be adjacent, so do not extend their byte frontiers.
    first_release="taper888-fused" if case in p.v6c.STAGED else policy
    engines={r:(new_engine(data["physical"],donor,False,r,prep),new_engine(data["physical"],donor,True,r,prep))
             for r in {first_release,policy}}
    if probe:
        if handoff:
            raise ValueError("price the gate handoff separately")
        style,band=CHECKPOINTS[probe]
        checkpoint=SplitProbe(**data["split_clock"][style],band=band)
        probe_engines={r:tuple(new_engine(data["physical"],donor,detail,r,prep,checkpoint)
                              for detail in (False,True)) for r in engines}
    if handoff:
        ready_engines=tuple(new_engine(data["physical"],donor,detail,policy,prepared) for detail in (False,True))
    totals,rows,trace=Counter(),[],[]
    fills={}
    for name in names:
        prompt=data["admission"][ARM.format(donor)]["turns"][name]
        valid=initial(prior,prompt)
        cursor=0
        if fill_mode!="none":
            plan,fills[name]=first_fills(data,donor,valid,fill_mode,prompt["prefill"]["prefill_jobs"])
            valid,cursor=plan.valid.copy(),plan.cursor
            unused=set(plan.keys)
        seq=data["scored"][name]
        orders=data["selector"].causal(seq)
        for step,(hints,token) in enumerate(zip(orders,seq[1:],strict=True),1):
            live=joined.live.live_length(seq[0].n_input,step)
            for layer,order in enumerate(hints):
                tag=name,step,layer
                ref=base["rows"][data["indices"][tag]]
                pages=tuple(len(valid.get((layer,k),())) for k in range(24))
                chosen=case if layer or case=="all" else "fixed"
                release=policy if layer else first_release
                enabled=bool(probe) and DOWNS[layer]==420 and (probe!="b106" or layer==11)
                run,detail=(probe_engines if enabled else engines)[release]
                edges=staging_edges(chosen)
                early_k=data["ranks"][tag] if chosen not in ("fixed","tablewide") else ()
                if chosen in WIDE:
                    ranked=early_k or tuple(dict.fromkeys(k for k,q in order if q>=pages[k]))
                    initial_pages,early,admitted,slate=wide_issue(
                        layer,cursor,valid,lazy,ranked,3 if chosen=="wide3" else 4,
                        front=chosen in ("wide4",*ALIGNED,*FUSED),align=chosen in ALIGNED,edges=edges)
                else:
                    slate=policy_order(chosen,early_k,pages,order)
                    initial_pages,early,admitted=issue(layer,cursor,valid,lazy,slate)
                short=()
                early_act,skip=original_act,0
                visit_prep=prep
                if layer and (trim or handoff):
                    prior_move=moves[layer][0] if refit and moves[layer] else None
                    gap=nominal(layer,live,rows[-1],early,prior_move)
                    if trim:
                        short=trim_tails(layer,early_k,slate,early,gap,trim,round_up)
                        if short:
                            totals.update(shortened=len(short),short_lists=1)
                            gap=nominal(layer,live,rows[-1],early,prior_move)
                    # The static list and live length permit the handoff. The first
                    # actual HEAD sample must then report an incomplete list.
                    if handoff and gap>=span and actual(layer,live,rows[-1],early)+device.visibility>0:
                        run,detail=ready_engines
                        visit_prep=prepared
                        early_act,skip=prep(DOWNS[layer]).normalized,RETRY_SLOTS
                        totals.update(handoffs=1,prep_moved=early_act)
                # Only now can we use the real top four. Rebind every source,
                # cut and owner in service order. Keep the route in logical order.
                keys=token.layers[layer]
                if tuple(ref["keys"])!=keys:
                    raise ValueError("changed token route")
                if fill_mode!="none":
                    unused.difference_update((layer,k) for k in keys)
                logical=tuple(tuple(initial_pages[k]) for k in keys)
                down=DOWNS[layer]
                perm,extra,selector=service_order.bind(data.get("order_cal"),order_arm,down,logical)
                served=[keys[i] for i in perm]
                owners=tuple(logical[i] for i in perm)
                short_ranks=tuple(i for i,k in enumerate(served) if k in short)
                if order_arm:
                    totals.update(order_layers=1,order_changed=int(perm!=service_order.IDENTITY),
                                  order_fee=extra,order_selector=selector)
                if short_ranks:
                    totals.update(short_hits=len(short_ranks))
                bound=p.v6c.bind_staging(owners,release,short_ranks)
                depths=tuple(map(len,owners))
                first=cursor+len(early)
                phase=p.splits(depths)[first%64]
                args=down,depths,phase,0,(0,0,0,0),owners,0,0,short_ranks
                elapsed,terms,last=run(*args)
                term_names=FIELDS+p.ACTIVATION_TERMS if down in active_down else FIELDS
                if enabled:
                    term_names+=p.ROW_PROBE_TERMS
                fields=dict(zip(term_names,terms,strict=True))
                if enabled:
                    totals.update({k:fields[k] for k in p.ROW_PROBE_TERMS})
                if down in active_down:
                    projection_tag="dn4" if down==288 else "dn6"
                    totals.update({projection_tag+"_"+k:fields[k] for k in p.ACTIVATION_TERMS})
                useful=sum(edges[q+1]-edges[q] for k,q in slate if k in keys)-TAIL*len(short_ranks)
                if case in p.v6c.STAGED:
                    prefix=sum(WARM[pages[k]] for k in keys)
                    if prefix+useful+fields["demand_sectors"]!=4*p.v6c.offsets(down)[-1]//SECTOR:
                        raise ValueError("staged sector gap or duplicate demand")
                checks=sum(q==0 for k,q in slate)
                deep=sum(q>=2 for k,q in slate)
                fee=16*checks+128*len(admitted)+192*(step==1 and layer==0)+p.PATCH*deep+extra
                wrap=p.WRAP*(cursor%64+len(early)>64)
                requirement=ref["terminal_required"]
                row=dict(id=name,step=step,layer=layer,keys=list(keys),depths=list(depths),
                    early_slate=[list(x) for x in slate],cursor=cursor,early_jobs=early,owners=owners,
                    expert_count=elapsed+fee,body_wrap_count=wrap,terminal_window=last,
                    terminal_required=requirement,terminal_eligible=(requirement is not None and last>=requirement),
                    combine_count=ref["combine_count"],components=fields,controller_count=fee,admitted=admitted,
                    prediction_count=data["cost"] if early_k else 0,
                    prediction_parts=data.get("hint_parts",()) if early_k else (),
                    demand_sector_edges=[p.v6c.demand_edges(down,111,d,r,bound)[0] for r,d in enumerate(depths)])
                if order_arm:
                    row.update(service_keys=served, service_to_logical=list(perm),
                               logical_to_service=[perm.index(i) for i in range(4)],
                               order_fee=extra, order_selector=selector)
                if slots!=2:
                    row["body_slots"]=slots
                if moves[layer]:
                    fragment,clock,parts=moves[layer]
                    row.update(landing=fragment,prediction_count=clock,prediction_parts=parts)
                    totals.update(landings=1,land_bytes=fragment[-1])
                if prep is not None:
                    plan=visit_prep(down)
                    if skip:
                        row["skip_polls"]=skip
                    row.update(early_activation=early_act,
                               embedded_prep=plan.normalized+4*plan.down_activation+fields.get("activation_prep_delta",0)+plan.q4_setup+
                                   (3*plan.q4_setup+4*plan.q6_setup if plan.q6_setup is not None else 0))
                if (sum(fields[k] for k in p.TERMS)!=elapsed or last!=ref["terminal_window"]
                        or fields["pi_bytes"]!=ref["components"]["pi_bytes"]):
                    raise ValueError("different terminal, PI payload or unbalanced clock")
                if case=="fixed":
                    same_layer(row,ref)
                if tag[:2]==(target or ("b01",1)):
                    if capture is not None:
                        capture.append((detail(*args,problem=True), bound))
                    t,u,v,info=detail(*args)
                    if (t,u,v)!=(elapsed,terms,last):
                        raise ValueError("trace changes expert clock")
                    native=broad.native_trace((t,u,v),info,down,SOURCES[layer],served,depths,
                                              cursor,early,owners,release=bound)
                    if order_arm:
                        native.update({k:row[k] for k in ("keys","service_keys","service_to_logical",
                                       "logical_to_service","order_fee","order_selector")})
                    joined.trace_export.detail(dict(native,layer=layer,controller_count=fee),row,0,[],[])
                    trace.append(dict(layer=layer,controller_count=fee,body_wrap_count=wrap,**native))
                rows.append(row)
                totals.update(early_jobs=len(early),early_used=useful,early_all=sum(j[1] for j in early),
                              page_count=len(slate),max_lists=int(len(early)==8),
                              demand=fields["demand_sectors"],warm=sum(depths),checks=checks,admissions=len(admitted),
                              phases=bool(early_k),delayed=fields["idle_wait"],exposed=fields["exposed"],
                              expert=row["expert_count"],prediction=row["prediction_count"],
                              cold_jobs=fields["cold_jobs"],pieces=fields["pi"],opportunities=len(keys))
                cursor=first+40-sum(depths)
            if target==(name,step):
                break
        if fill_mode!="none":
            fills[name]["unused"]=len(unused)
    return dict(rows=rows,totals=dict(totals),trace=trace,fills=fills)

def schedule(task):
    label,donor=task
    case,probe=configuration(label)
    data=STATE
    release=release_for(case)
    key=KEY.format(donor)+"/"+release
    names=data["names"]
    _,order_arm,fill_mode=schedule_parts(label)
    result=visits(case,donor,names,probe,order_arm,fill_mode)
    fills=result.pop("fills")
    total=result["totals"]
    if data["smoke"]:
        return label,donor,dict(total=total)
    detail=dict(id="b01",step=1,route_source=data["path"],results={key:result.pop("trace")})
    ledger=dict(schema="broad64-native-release-v1",release_variant="d-prefix888-taper-v1",pin_sectors=111,
                cohort=names,training_prompts=data["training_prompts"],route_source=data["path"],
                position_index=[r[:2] for r in data["decode"]["positions"]],
                results={key:dict(result,arm="retain38",donor=donor)})
    options=dict(data["decode"])
    if case not in HOT_CASES:
        options.pop("activation_panel",None)
    decoded=joined.replay(ledger,**options,detail=detail,release=release)
    if "decode_value" in decoded["projection"]:
        # Match common layout and numerics exactly. Keep the stage-specific
        # call in a separate field, just like prompt_value in the prefill.
        decoded["projection"]=dict(decoded["projection"])
        decoded["decode_value"]=decoded["projection"].pop("decode_value")
    decoded["reader"]=data["reader"]
    decoded["hint_policy"]=label
    if fills:
        decoded["first_fills"]=fills
    if order_arm:
        decoded["service_order"]=dict(pricing=order_arm, rates=data["order_cal"]["rates"],
                                       combine="original logical FP32 planes 0,1,2,3")
    if probe:
        decoded["row_checkpoint"]=dict(scope=probe,clock=data["split_clock"][CHECKPOINTS[probe][0]])
    if (case=="fixed" and "post_route" not in data["decode"]["projection_clock"]
            and "origins" not in data["decode"]["projection_clock"]["placement"]):
        target=data["reference"][KEY.format(donor)]
        actual=decoded["results"][KEY.format(donor)]["rows"]
        if actual!=target:
            j=next(i for i,(a,b) in enumerate(zip(actual,target,strict=True)) if a!=b)
            raise ValueError(("control wall changed",j,actual[j],target[j]))
    return label,donor,dict(total=total,decoded=decoded)


def initialize(data,stream):
    """Run through the same in-memory resource runner on a compute host."""
    global STATE
    archive=json.load(gzip.GzipFile(fileobj=stream,mode="rb"))
    if (archive["release_variant"]!="d-prefix888-taper-v1" or archive["route_source"]!=data["path"]):
        raise ValueError("wrong control history")
    scored=v6_trace.read_trace(data.pop("routes"))[0][4,"free"]
    training=v6_trace.read_trace(data.pop("training"))[0][4,"matched"]
    if (len(training)!=7 or set(training)&set(scored) or list(scored)!=archive["cohort"]
            or len(scored)!=64 or set(training)!=set(archive["training_prompts"])):
        raise ValueError("training/evaluation overlap or broken cohort")
    ranks={}
    for item in csv.DictReader(data.pop("forecast"),delimiter="\t"):
        tag=(item["id"],int(item["step"]),int(item["layer"]))
        order=tuple(map(int,item["predicted"].split(",")))
        if sorted(order)!=list(range(24)) or tag in ranks:
            raise ValueError("invalid or duplicate ranking")
        ranks[tag]=order
    indices={(k,s,i):j*12+i for j,(k,s) in enumerate(archive["position_index"]) for i in range(LAYERS)}
    if ranks.keys()!=indices.keys() or len(indices)!=12*sum(len(seq)-1 for seq in scored.values()):
        raise ValueError("incomplete pre-attention rankings")
    names=["b01"] if data["smoke"] else list(scored)
    admission=data.pop("retained")
    STATE=dict(data,scored=scored,names=names,training_prompts=archive["training_prompts"],
               archive=archive["results"],indices=indices,ranks=ranks,owner=allocation(admission["arena"]),
               selector=p.depth.Tables(list(training.values()),data["weights"]),admission=admission["results"])


def execute(data,stream):
    initialize(data,stream)
    jobs=[(c,d) for c in data["cases"] for d in DONORS]
    by_policy={case:dict() for case in data["cases"]}
    with multiprocessing.get_context("fork").Pool(min(len(jobs),data["workers"])) as pool:
        for case,donor,one in pool.imap_unordered(schedule,jobs):
            by_policy[case][donor]=one
    return dict(reader=data["reader"],cost=data["cost"],policies=by_policy,smoke=data["smoke"],
                forecast_source=data["forecast_source"])


def inputs(root,reader,cost,cases,workers,smoke,*,panel4=False,folded=False,decode_value=None,
           qkv_aligned=False):
    """Use exactly the readers and physical files in the three-arm comparison."""
    base=root.parents[3]
    weights=base.parent/"v6-weight-c128-20261227"
    packet=weights/"reader/packet"
    ret=root/"prefill/retain/packet"
    value=root/"body/value"
    if reader=="a12":
        folder=packet/"parity/value/a12"
        routes,lengths=folder/"routes.tsv",folder/"lengths.json"
        archive=root/"consumer/expert/native/signed/value/a12"
        baseline=archive/"taper888/prices.json.gz"
        admission=archive/"retain/admission.json"
        panel,impl,tag=value/"rsp/a12/score.json","a12","a12"
    else:
        routes,lengths=packet/"parity/body-routes.tsv",packet/"parity/body-lengths.json"
        admission,baseline=ret/"admission.json",ret/"challenge/prices.json.gz"
        panel,impl,tag=value/"score.json","t","long"
    def read(pth):
        return json.loads(pth.read_bytes())
    setup=runner.inputs(root,"decode",paired=root/"consumer/count/score.json",routes=routes,lengths=lengths)
    setup.update(head_panel=read(root/"head/bounded/dual/score.json"),
                 signed_panel=read(packet/"active/score.json"),stream_panel=read(root/"banks/active/score.json"),
                 projection_clock=projection.calibration(read(root/"body/score.json"),"s",read(panel),impl,
                                                         long_first=True,qkv_aligned=qkv_aligned))
    policies={configuration(c)[0] for c in cases}
    order_cal=None
    if any(schedule_parts(c)[1] for c in cases):
        fees=root/"attention/append/expert-join/logical/physical"
        order_cal=service_order.calibration(read(root/"consumer/expert/native/rank-order/table.json"),
            read(fees/"q4/score.json"), read(fees/"q6/score.json"))
    if policies.intersection(HOT_CASES):
        setup["activation_panel"]=read(root/"early/folded/slots/prep/carry/activation/score.json")
    land_panel=None
    if policies.intersection(LANDINGS):
        if not folded:
            raise ValueError("landing controls require the W8 forecast")
        land_panel=projection.panel(read(root/"attention/append/landing/active/physical/score.json"),
                                    "v6-hint-landing")
    split_clock=None
    if any(configuration(c)[1] for c in cases):
        from . import v6_split_price as cp
        observed=read(root/"attention/append/expert-join/physical/score.json")
        if (observed["target"]!=cp.TARGET or observed["rom_zhash"]!=cp.PIN
                or observed["evidence"]!="MEASURED-PHYS" or observed["hz"]!=46875000):
            raise ValueError("missing matched physical checkpoint")
        split_clock=observed["clocks"]
    reference=json.loads(gzip.decompress((root/"decode/packet"/f"decode-{tag}.json.gz").read_bytes()))
    if panel4:
        setup["projection_clock"]=projection.with_router(
            setup["projection_clock"],read(root/"early/packed/physical/score.json"))
    if decode_value:
        if reader!="body" or not panel4:
            raise ValueError("use ordered V with measured post-attention router")
        layout=("blocked/exact32/pair" if decode_value=="scheduled" else
                "blocked" if decode_value in projection.VALUE_LAYOUTS else "physical")
        setup["projection_clock"]=projection.with_decode_value(
            setup["projection_clock"],read(value/"exact/decode/ordered"/layout/"score.json"),decode_value)
    forecast=root/("early/folded/proxy" if folded else "early/proxy")/f"early-{reader}.tsv"
    prior=read(admission)
    train=p.trial.inputs(base)
    if prior["route_source"]!=str(routes):
        raise ValueError("admission not tied to selected reader")
    physical=dict(active=setup["stream_panel"]["clocks"],signed=setup["signed_panel"]["clocks"],
                  donors=train["donors"],range_ledger=train["ledger"]["range"])
    return dict(reader=reader,path=str(routes),routes=routes.read_text().splitlines(),
                training=(weights/"routes/routes.tsv").read_text().splitlines(),
                weights=read(root.parents[1]/"depth/search.json")["weights"],
                forecast=forecast.read_text().splitlines(),forecast_source=str(forecast),
                hint_parts=hint_parts(read(root/"early/folded/physical/score.json"),cost) if folded else (),
                cases=cases,workers=workers,smoke=smoke,cost=cost,physical=physical,decode=setup,
                land_panel=land_panel,split_clock=split_clock,order_cal=order_cal,
                retained=prior,reference={k:r["rows"] for k,r in reference["results"].items()}),baseline


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("reader",choices=("body","a12"))
    ap.add_argument("--policies",nargs="+",default=POLICIES,
                    help="policy[+b106|+row32|+row32c][.lookup|.free|.indexed|.upper][__phase|__first8|__l0|__all]")
    ap.add_argument("--cost",type=int,required=True,help="extra Count per hint, serialized")
    ap.add_argument("--folded",action="store_true",help="folded W8 prefetch hints, actual router unchanged")
    ap.add_argument("--panel4",action="store_true",help="charge cold packed FP32 post-attention router")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--qkv-aligned",action="store_true",help="Page-align each QKV train and move O4–11")
    ap.add_argument("--qkv-window",choices=("f","r"),help="V6QO grouped ordered projection, full or reduced")
    ap.add_argument("--qkv-layer",choices=("point","ratio",*projection.v6_layer_window.CURVES),
                    help="Use live 34, a low-context ratio, V6QX, or matched V6QD dynamic reader anchors")
    ap.add_argument("--qkv-concurrent",choices=("r","c"),help="Use matched V6QC serial or asynchronous Q4 wall")
    ap.add_argument("--decode-value",choices=("t","c","s","n",*projection.VALUE_LAYOUTS),
                    help="V6Y, V6VB or V6XP exact FP32 value implementation")
    ap.add_argument("--stripe-window",choices=("control","low"),
                    help="V6KC joined K2/K3/V0/V1 interval on matching prelanded four-slot placements")
    ap.add_argument("--kv-mode",choices=tuple(projection.position.MODES),help="V6PA rotary and matched reader")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    if a.cost<0 or a.workers<1 or ("fixed" not in a.policies and not a.smoke):
        ap.error("use a nonnegative price, positive worker count and the fixed control")
    payload,control=inputs(a.root.resolve(),a.reader,a.cost,a.policies,a.workers,a.smoke,
                           panel4=a.panel4,folded=a.folded,decode_value=a.decode_value,
                           qkv_aligned=a.qkv_aligned)
    if a.kv_mode:
        opts=payload["decode"]
        opts["projection_clock"]=projection.position.install(opts["projection_clock"],a.root.resolve(),a.kv_mode)
    if a.stripe_window:
        opts=payload["decode"]
        obs=json.loads((a.root.resolve()/"body/value/exact/decode/ordered/qk/stripe/physical/color/physical/score.json").read_text())
        opts["projection_clock"]=projection.v6_k3_window.install(opts["projection_clock"],obs,a.stripe_window)
    context=None
    if a.qkv_layer in projection.v6_layer_window.CURVES:
        rel="body/value/exact/decode/ordered/qk/stripe/physical/color/idle/train/scheduled/owned/ordered/context"
        sub="" if a.qkv_layer=="context" else "branch/matched"
        context=json.loads((a.root.resolve()/rel/sub/"physical/score.json").read_text())
    if a.qkv_concurrent:
        if not a.qkv_aligned or a.qkv_window or not a.qkv_layer:
            ap.error("--qkv-concurrent requires --qkv-aligned and --qkv-layer, replaces --qkv-window")
        opts=payload["decode"]
        rel="body/value/exact/decode/ordered/qk/stripe/physical/color/idle/train/scheduled/owned/ordered/concurrent/physical/score.json"
        obs=json.loads((a.root.resolve()/rel).read_text())
        opts["projection_clock"]=projection.v6_layer_window.install(opts["projection_clock"],obs,a.qkv_concurrent,a.qkv_layer,context)
    elif a.qkv_layer:
        if not a.qkv_window or not a.qkv_aligned:
            ap.error("--qkv-layer requires --qkv-aligned and --qkv-window")
        opts=payload["decode"]
        rel="body/value/exact/decode/ordered/qk/stripe/physical/color/idle/train/scheduled/owned/ordered/physical/score.json"
        obs=json.loads((a.root.resolve()/rel).read_text())
        opts["projection_clock"]=projection.v6_layer_window.install(opts["projection_clock"],obs,a.qkv_window,a.qkv_layer,context)
    elif a.qkv_window:
        opts=payload["decode"]
        rel="body/value/exact/decode/ordered/qk/stripe/physical/color/idle/train/scheduled/owned/score.json"
        obs=json.loads((a.root.resolve()/rel).read_text())
        opts["projection_clock"]=projection.v6_owned_window.install(opts["projection_clock"],obs,a.qkv_window)
    content=runner.remote("early",payload,control.read_bytes())
    result=json.loads(gzip.decompress(content))
    if a.smoke:
        print({k:v[DONORS[0]]["total"]["expert"] for k,v in result["policies"].items()})
        return
    if a.out is None:
        ap.error("set --out for the matched ledgers")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_bytes(content)
    for k,by_donor in result["policies"].items():
        print(k,*(round(by_donor[d]["decoded"]["summary"][KEY.format(d)]["hybrid"],5) for d in DONORS))


if __name__=="__main__":
    main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.74
