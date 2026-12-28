"""A single Count calendar for the frozen V8 Broad64 decode.

Every expert ledger begins after the observed early HEAD at the router.
It ends after contiguous ACK, last consumer and PI drain. Thus restarting an
empty service queue here loses no pending requests in this policy. Cross-layer
preissue has to price both the source owner and the observed predecessor fence.
"""
from collections import Counter
from dataclasses import replace
from functools import cache
import json
from math import ceil
from statistics import fmean

from . import v6_consumer_pack as packet, v6_discovery, v6_live_attention as live
from . import v6_trace, v6_window as windows, v6_tied as tied, v6_resource_trace as trace_export
from . import v6_projection as projection
from .v6_stream_price import PINS
from .pi_cuts import pi_cuts
from .resource_dag import schedule_tasks
from .tinybrain_v6 import CAP, TICK_HZ
from .v6_packed_experts import CART, LAYOUT
from .v6_schedule import IDLE_COUNT, LAYERS, PI_PAGE_BYTES, SECTOR, Service

MS = TICK_HZ/1000
TERMS = ("exposed","work","idle_wait","host_gap","publish","read_cost","gate_cost")
FIXED = ("token_lookup","chooser","match_remap","pi_table_lookup","save_history",
         "final_norm","unassigned_fixed_envelope")
BASE = CART["head"][0]
DOWNS = frozenset((0,3,6,9,10,11))
WIDTH = 630
VOCAB = 32000


def bindings(base, directory, *, routes=None, length_file=None):
    """Resolve the actual free-running prompts, retaining all model decisions."""
    cycle = base/"console-cycle-20261227"
    def read(path):
        return json.loads(path.read_bytes())
    src = v6_discovery.inputs(base)
    reference = read(base.parent/"broad64-20261227/lengths.json")["v6"]
    lengths = read(length_file)["v6"] if length_file else reference
    trace = v6_trace.read_trace((routes or directory/"routes.tsv").read_text().splitlines())[0][4,"free"]
    # Lengths are interleaved by evaluation shard. The route tape orders
    # complete prompt lifetimes and is the source of controller reset order.
    by_id = {r["id"]:r for r in lengths}
    if len(lengths)!=len(by_id) or set(trace)!=set(by_id):
        raise ValueError("missing or duplicate prompt identities")
    lengths = [by_id[name] for name in trace]
    positions = []
    for rec in lengths:
        name = rec["id"]
        seq = trace[name]
        if len(seq) != rec["generated"] or seq[0].n_input != rec["prompt"]:
            raise ValueError("different prompt or decision count")
        for step,item in enumerate(seq[1:],1):
            positions.append((name, step, live.live_length(rec["prompt"],step),
                              item.input_id, item.layers))
    if (len(trace) != 64 or len(positions) != sum(r["generated"]-1 for r in lengths)
            or {r["id"]:r["prompt"] for r in lengths} != {r["id"]:r["prompt"] for r in reference}
            or any(not 0 < r["generated"] <= 128-r["prompt"] for r in lengths)):
        raise ValueError("incomplete Broad64 panel")
    fixed = read(cycle/"token/sim/timeline.json")["runs"]["retuned"]["wall_terms"]
    mix = read(cycle/"joint/placement/wide/combine/physical/score.json")["layouts"]["shift"]
    return dict(endpoints={name:d["8"] for name,d in src["media"]["r"].items() if name in live.DONORS},
                fixed={k:fixed[k] for k in FIXED}, mix=mix, positions=positions, lengths=lengths)


def attention_cuts(layer, tile):
    """Physical cuts from tight_plus1024. The Q/K/O tensors keep native Q4."""
    if tile not in (32,64,128) or not 0 <= layer < LAYERS:
        raise ValueError("invalid body tile or layer")
    a = LAYOUT[0]+983040*layer
    requests = {}
    for name,count in (("qkv",1280),("out",768)):
        for i in range(0,count,tile):
            size = tile*(816 if name=="qkv" and i>=1024 else 432)
            requests[f"{name}.{i}.pi"] = tuple(pi_cuts(a,size,PI_PAGE_BYTES,cap=65536))
            a += size
    if a != LAYOUT[0]+983040*(layer+1) or a > LAYOUT[1]:
        raise ValueError("body source escape")
    return requests


def tiles(rows):
    """Q6 tied output. At 104 rows use page pairs with 32 bytes after each pair."""
    if rows not in (104,128):
        raise ValueError("unknown readout shape")
    for i,start in enumerate(range(0,VOCAB,rows)):
        n = min(rows,VOCAB-start)
        addr = (BASE+i*rows*WIDTH if rows == 128 else
                BASE+i//2*PI_PAGE_BYTES+(i%2)*rows*WIDTH)
        if addr+n*WIDTH > CART["head"][1]:
            raise ValueError("head outside arena")
        yield addr,n,tuple(pi_cuts(addr,n*WIDTH,PI_PAGE_BYTES,cap=65536))


def embedding(row,rows):
    """Gather one eight-lane packet per slab. Do not assume three adjacent packets."""
    if not 0 <= row < VOCAB:
        raise ValueError("bad input id")
    if rows == 128:
        return tuple(part for group in packet.embedding_pi(BASE,row) for part in group)
    if rows != 104:
        raise ValueError("unsupported tied embedding layout")
    return tied.gather(BASE,row)


@cache
def head_table(rows):
    return tuple(tiles(rows))


def wire(pi,n):
    return max(0,ceil(pi["slope"]*n)-pi["after_length"])


def readout(pi,costs,paired,merge,rows=128,*,emit=False):
    """One preissued fragment, alternating leases. Second and later cuts join inline.

    The 104/72 extrapolation scales only tile work. Use the hardware stream
    model when available. No PI delta from a differently sized transfer.
    """
    bands = head_table(rows)
    s = paired["clocks"]["head6"] if paired else {}
    per_band = s.get("idle",costs["head6"])
    fixed = s.get("activation_dma",0)+s.get("drain",0)
    pi_fixed = pi["launch"]+pi["join"]
    terms = Counter(activation=costs["head6_act"],merge=merge)
    span,stats = [],Counter()
    now = terms["activation"]
    if emit:
        span.append([0,now,["cpu"],"Readout preparation"])
    for i,(addr,n,parts) in enumerate(bands):
        for _,size in parts[int(i!=0):]:
            t = wire(pi,size)
            if emit:
                span.append([now,now+pi_fixed+t,["pi"],"Readout synchronous piece"])
            now += pi_fixed+t
            terms.update(pi_issue=pi_fixed,pi_uncovered=t)
            stats.update(requests=1,wire=t,pi_bytes=size)
        work = round(fixed+(per_band-fixed)*n/128)
        start = now
        if i+1 < len(bands):
            size = bands[i+1][2][0][1]
            t = wire(pi,size)
            if size == s.get("bytes") and n == 128:
                work += s["work_delta"]
                stats["paired"] += 1
            u = max(0,t-work)
            now += pi_fixed+u
            stats.update(requests=1,pi_bytes=size,wire=t,hidden=t-u)
            terms.update(pi_issue=pi_fixed,pi_uncovered=u)
            if emit:
                span.append([start+pi["launch"],start+pi["launch"]+t,["pi"],"Readout first piece"])
            start += pi["launch"]
        winner = ceil((n-1)*5)
        terms.update(consumer=work,winner=winner)
        if emit:
            span.extend(([start,start+work,["consumer"],"Readout Q6"],
                         [now+work,now+work+winner,["cpu"],"Local winner"]))
        now += work+winner
    if now+merge != sum(terms.values()) or stats["pi_bytes"] != VOCAB*WIDTH:
        raise ValueError("readout did not close")
    if emit:
        span.append([now,now+merge,["cpu"],"Global winner"])
    return dict(count=sum(terms.values()),terms=dict(terms),stats=dict(stats),spans=span)


def raw_service(endpoints,jobs):
    """Price a prefix of the measured eight-job list at the actual sector sizes."""
    if not 1<=len(jobs)<=8 or len(endpoints)!=8:
        raise ValueError("expected one through eight early descriptors")
    t,prev,out = 0,0,[]
    for end,(_,sectors,_) in zip(endpoints[:len(jobs)],jobs,strict=True):
        if not 1 <= sectors <= 256 or end <= prev:
            raise ValueError("early list needs a source and an increasing service clock")
        t += max(1,end-prev-round((256-sectors)*SECTOR*MS/23027))
        out.append(t)
        prev=end
    return out


def reader_programs(pi,physical,body=None):
    """Create reusable calendars keyed by address phase and live length."""
    @cache
    def tasks(phase,slots,tile,lift,cpu_bound):
        src = attention_cuts(phase,tile)
        pinned = ("qkv.0.pi",) if lift else ()
        graph,manifest,_ = windows.attention_program(phase,pi,host_qk=True,slots=slots,
            tile_rows=tile,pinned=pinned,physical_cuts=src)
        if cpu_bound:
            # A consumer that needs CPU reduction cannot assume arbitrary
            # host launch availability. Retain the same matrix work rate.
            graph = [replace(t,resources=("cpu","rsp")) if t.name.endswith(".dot") else t for t in graph]
        return graph,len(manifest)
    @cache
    def program(phase,n,mode="grouped",lift=False,slots=2,tile=64,cpu_bound=False,emit=False,landing=None):
        if landing:
            raise ValueError("W8 landing requires physical projection clocks")
        graph,requests = tasks(phase,slots,tile,lift,cpu_bound)
        changes = live.clocks(dict(attention=physical,hz=TICK_HZ),mode,n)
        changed = [replace(t,ticks=changes[t.name][0],resources=changes[t.name][1])
                   if t.name in changes else t for t in graph]
        s = schedule_tasks(changed,CAP)
        resources = s.resource_busy_ticks
        cuts = [t for t in s.spans if t.name.endswith(".wire")]
        terms = {name:s.span(name).end-s.span(name).start for name in
                 ("qk","av","softmax","norm","router","rope_and_kv","residual_norm")}
        terms["projections"] = resources["rsp"]
        terms["stage_gaps"] = s.makespan_ticks-sum(terms.values())
        if terms["stage_gaps"] < 0:
            raise ValueError("overlapping serialized matrix chain")
        return dict(count=s.makespan_ticks,terms=terms,cpu=resources["cpu"],rsp=resources["rsp"],
                    pi=sum(t.end-t.start for t in cuts),requests=requests,
                    spans=[[t.start,t.end,list(t.resources),t.name] for t in s.spans if t.end>t.start] if emit else [])
    if not body:
        return program
    host={name:ceil(us*MS/1000) for name,us in
          (("norm",215),("rope_and_kv",180),("residual_norm",375),("router",2400))}
    def transport(n):
        return pi["launch"],wire(pi,n),pi["join"]
    @cache
    def packed(phase,n,mode="grouped",lift=False,slots=2,tile=64,cpu_bound=False,emit=False,landing=None):
        clocks=live.clocks(dict(attention=physical,hz=TICK_HZ),mode,n)
        reader=[clocks[k][0] for k in projection.CLOCKS]
        if tile not in (64,"long"):
            raise ValueError("physical V6D needs 64-row work")
        calendar=projection.projection(body,phase,transport,1,1,reader,host,
                slots=slots,lift=lift,emit=emit,long_first=tile=="long",block_wire=cpu_bound,
                start_pos=n-1,landing=landing)
        terms=calendar["wall"]
        stats=calendar["stats"]
        return dict(count=calendar["count"],terms=terms,cpu=calendar["count"]-terms["pi_exposed"]-terms["body_other"],
                    rsp=terms["attn4"]+stats["qk_adjust"]+(terms["attn8"] if body["value"] in ("rsp","a12") else 0),
                    pi=stats["pi_wire"],requests=stats["pi_reads"],
                    bytes=stats["pi_bytes"],spans=calendar["spans"],waits=calendar["waits"],
                    partial=stats["partial_body_overlap"],delta=stats["paired_body_delta"],
                    joint_kv=stats["joint_kv"],owned_windows=stats["owned_windows"],
                    **{k:stats[k] for k in ("layer_windows","output_recut","output_anchor")
                       if stats["layer_windows"]})
    return packed


# All policies use the same routes, calendar ownership and exact carried bytes.
# The second flag only changes the overlap of next Q with the *previous* stage.
POLICIES = {
    "ordinary": ("grouped","none",2,64,False),
    "scalar": ("scalar","none",2,64,False),
    "terminal": ("grouped","terminal",2,64,False),
    "combine": ("grouped","combine",2,64,False),
    "hybrid": ("grouped","auto",2,64,False),
    "third": ("grouped","auto",3,64,False),
    "fourth": ("grouped","auto",4,64,False),
    "wide": ("grouped","none",2,128,False),
    "small": ("grouped","none",2,32,False),
    "host_bound": ("grouped","auto",2,64,True),
}


PACKET_POLICIES = {k:v for k,v in POLICIES.items()
                   if k not in ("wide","small","combine","host_bound")}
PACKET_POLICIES.update(one=("grouped","auto",1,64,False),
                       long_first=("grouped","auto",2,"long",False),
                       blocking=("grouped","auto",2,64,True))


def policies_for(clock):
    if not clock:
        return POLICIES
    if not clock.get("long_first"):
        return PACKET_POLICIES
    return {name if name!="long_first" else "in_order":
            (mode,method,slots,"long" if tile==64 else 64,bound)
            for name,(mode,method,slots,tile,bound) in PACKET_POLICIES.items()}


def preissue(previous, layer, method, pi, mix, projection_clock=None, cache_cost=0):
    """Issue a full Q0 only when the previous layer observed HEAD and retired all PI.

    Price once in the preceding consumer or combine. Shifting this cost into
    the new layer's raw SD clock would start the eight jobs too early.
    """
    if method == "none" or previous is None or not previous["terminal_window"]:
        return "none",0
    if previous["layer"]+1 != layer:
        raise ValueError("predecessor lost")
    if projection_clock:
        (part,)=projection.parts(layer,projection.addresses(projection_clock["placement"]))[0][2]
    else:
        (part,) = attention_cuts(layer,64)["qkv.0.pi"]
    fee = pi["launch"]+pi["join"]+cache_cost
    if method in ("auto","terminal") and previous["terminal_window"] >= fee+wire(pi,part[1]):
        return "terminal",fee
    if not projection_clock and method in ("auto","combine"):
        # Measured simultaneous wall already includes PI setup and drain.
        return "combine",mix["27648"]["joint"]["median"]-mix["cpu"]["median"]
    return "none",0


def observe_list(end,ready,poll,idle,post,act,skip):
    """Keep the first HEAD sample. On a miss, fit prep into its retry window."""
    if not skip:
        return live.observed(end+act,ready,poll,idle,post)
    if skip<1 or act<=0 or skip*(idle+poll)<act+poll:
        raise ValueError("invalid post-poll preparation")
    if end+poll//2>=ready:
        # A body timing sensitivity can make the list ready on its first read.
        # Keep the moved work serial before TAIL on that counterfactual.
        return end+poll+act+post,0
    retry=skip*(poll+idle)
    elapsed,lost=live.observed(end+retry,ready,poll,idle,post)
    return elapsed,lost+retry-act


def engine(pi, physical, service, endpoints, mix, projection_clock=None):
    program = reader_programs(pi,physical,projection_clock)
    policies=policies_for(projection_clock)
    q0=projection.Q4 if projection_clock else 27648

    @cache
    def layer_case(n,phase,mode,lift,slots,tile,host,raw,early_act,skip,landing):
        body = program(phase,n,mode,lift,slots,tile,host,landing=landing)
        ready = raw+service.visibility
        elapsed,lost = observe_list(body["count"],ready,service.poll,IDLE_COUNT,service.post[0],early_act,skip)
        return elapsed,lost,body

    @cache
    def arrival(sectors):
        jobs = [(0,x,0) for x in sectors]
        return raw_service(endpoints,jobs)[-1]

    def score(rows,n,*,detail=False):
        choices = Counter()
        counts, wall = Counter(),Counter()
        previous = None
        observed = []
        for row in rows:
            i = row["layer"]
            sizes = tuple(j[1] for j in row["early_jobs"])
            raw = arrival(sizes)
            wrap = row["body_wrap_count"]
            prediction = row.get("prediction_count",0)
            landing=row.get("landing")
            if landing:
                landing=tuple(landing)
                if not prediction or not i:
                    raise ValueError("unpriced reserved landing")
            moved=landing[3] if landing else 0
            early_act = row.get("early_activation",0)
            skip = row.get("skip_polls",0)
            if prediction<0:
                raise ValueError("negative route hint cost")
            phase=i if projection_clock else i%2
            for key,(mode,method,slots,tile,bound) in policies.items():
                if key=="hybrid":
                    slots=row.get("body_slots",slots)
                owned=projection.v6_owned_window.enabled(projection_clock or {},i,slots,tile=="long",bound,landing)
                fee=owned["q"] if owned else 0
                action,extra = preissue(previous,i,method,pi,mix,projection_clock,fee)
                args = (phase,n,mode,action!="none",slots,tile,bound)
                elapsed,loss,body = layer_case(n,phase,mode,action!="none",slots,tile,bound,raw,early_act,skip,landing)
                choices[key] += prediction+elapsed+wrap+extra
                choices[key+"_wait"] += loss
                if key!="hybrid":
                    continue
                if skip and body["count"]+service.poll//2>=raw+service.visibility:
                    raise ValueError("cannot move gate prep on a ready first poll")
                wall.update(body["terms"])
                if early_act:
                    wall.update(activation=early_act)
                if prediction:
                    wall.update(prediction=prediction)
                wall.update(early_publish=service.post[0]+wrap,early_poll=service.poll,
                            early_wait=loss,preissue=extra)
                counts.update(body_cpu=body["cpu"],body_rsp=body["rsp"],
                              body_wire=body["pi"]+int(action!="none")*wire(pi,q0)+(wire(pi,moved) if moved else 0),
                              body_requests=body["requests"]+int(action!="none")+int(bool(moved)),
                              body_bytes=projection.LAYER if projection_clock else 983040,
                              partial_body_overlap=body.get("partial",0),paired_body_delta=body.get("delta",0),
                              early_sectors=sum(sizes),early_span=raw,early_waits=int(loss>0))
                if projection_clock and body["bytes"]+int(action!="none")*q0+moved!=projection.LAYER:
                    raise ValueError("preissue did not preserve body bytes")
                counts["lift_"+action] += 1
                if body.get("joint_kv"):
                    counts["joint_kv"] += body["joint_kv"]
                if body.get("owned_windows"):
                    counts["owned_windows"]+=1
                    if body.get("layer_windows"):
                        for k in ("layer_windows","output_recut","output_anchor"):
                            counts[k]+=body[k]
                    if counts["owned_windows"]==1 and row["step"]==1:
                        counts["owned_lease"]=owned["lease"]
                if detail:
                    rich = program(*args,emit=True,landing=landing)
                    observed.append(dict(phase=i, ready=raw+service.visibility, raw=raw, reader=n,
                        action=action, extra=extra, cache_fee=fee if action=="terminal" else 0,
                        post=service.post[0]+wrap, wait=loss,
                        poll=service.poll, prediction=prediction, count=prediction+elapsed+wrap, schedule=rich, q0_bytes=q0,
                        edges=raw_service(endpoints,row["early_jobs"])))
            previous = row
        if sum(wall.values()) != choices["hybrid"]:
            raise ValueError("body time mismatch")
        return choices,counts,wall,observed
    return score


def layer_price(row,i,position,costs):
    name,step,n,token,layers = position
    if (row["id"],row["step"],row["layer"],tuple(row["keys"])) != (name,step,i,tuple(layers[i])):
        raise ValueError(f"route identity mismatch at {name}/{step}/{i}, received "
                         f"{row['id']}/{row['step']}/{row['layer']}")
    c = row["components"]
    if sum(c[k] for k in TERMS)+row["controller_count"] != row["expert_count"]:
        raise ValueError("do not double-charge the expert controller")
    dn = "dn6" if i in DOWNS else "dn4"
    # The Q4 image handles gate, up and Q4 down. Switching from Q6 to Q4
    # is paid at each Q6 down → next rank transition, and after body work.
    setup = costs["gate4_setup"] if "gate4_setup" in costs else costs["gup4_setup"]
    switches = 4*(setup+costs["dn6_setup"]) if dn=="dn6" else setup
    prep = costs.get("gate4_act",costs["gup4_act"])+4*costs[dn+"_act"]
    parts={"expert_"+k:c[k] for k in TERMS}
    if "embedded_prep" in row:
        early=row["early_activation"]
        prep+=c.get("activation_prep_delta",0)
        if (early not in (0,costs["gate4_act"]) or row["embedded_prep"]!=prep+switches-early
                or parts["expert_host_gap"]<row["embedded_prep"]):
            raise ValueError("expert input or IMEM price disagrees with physical clocks")
        parts["expert_host_gap"]-=row["embedded_prep"]
        prep-=early
    elif row.get("early_activation"):
        raise ValueError("early activation requires rank-local preparation")
    return dict(**parts, controller=row["controller_count"],activation=prep,code=switches,combine=costs["combine"])


def shifted(spans,start):
    return [[start+a,start+b,res,label] for a,b,res,label in spans]


def trace_point(position,rows,prices,setup,read_plan,details,expert_trace):
    """Emit conservative intervals. Mixed spans do not imply CPU or RSP occupancy."""
    name,step,n,_,_ = position
    t=0
    spans=[]
    waits, visits = [], []
    def block(cost,resource,what):
        nonlocal t
        if cost:
            spans.append([t,t+cost,[resource],what])
            t+=cost
    block(setup,"host_fixed","Other fixed work, placement unresolved")
    for i,(row,detail,terms) in enumerate(zip(rows,details,prices,strict=True)):
        layer_start=t
        prediction=detail.get("prediction",0)
        if row.get("landing"):
            role,band,src,size=row["landing"]
            lead=next((cost for cost,_,label in row.get("prediction_parts",())
                       if label=="V0 clean-tag maintenance before LEN"),0)
            spans.append([t+lead,t+prediction,["pi_owner"],
                          f"L{i} {role.upper()}{band} {size} B · 0x{src:x} · W8 issue through clear"])
        if row.get("prediction_parts"):
            if sum(n for n,_,_ in row["prediction_parts"])!=prediction:
                raise ValueError("prediction detail does not match charged time")
            for ticks,lane,label in row["prediction_parts"]:
                block(ticks,lane,f"L{i} W8 prefetch only · {label}")
        else:
            block(prediction,"cpu",f"L{i} speculative router before attention")
        block(detail["post"],"cpu",f"L{i} list publication")
        reader_start=t
        njobs=len(detail["edges"])
        spans.append([t,t+detail["raw"],["sd_window"],f"L{i} {njobs} early SD jobs incl gaps"])
        spans.extend(shifted(detail["schedule"]["spans"],t))
        for w in detail["schedule"].get("waits",()):
            waits.append(dict(w,start=w["start"]+t,end=w["end"]+t,release=w["release"]+t))
        t+=detail["schedule"]["count"]
        skip=row.get("skip_polls",0)
        act=row.get("early_activation",0)
        if not skip:
            block(act,"prep",f"L{i} normalized expert input before first HEAD poll")
        t=trace_export.early_gate(i,t,reader_start+detail["raw"],reader_start+detail["ready"],
                                  row["cursor"]+njobs,detail["poll"],IDLE_COUNT,detail["wait"],spans,waits,
                                  prep=act if skip else 0,skip=skip)
        assert t-layer_start==detail["count"]
        order_fee=row.get("order_fee",0)
        block(terms["controller"]-order_fee,"host_fixed",f"L{i} controller and patch")
        if "service_to_logical" in row:
            slots="".join(map(str,row["service_to_logical"]))
            block(row["order_selector"],"cpu",f"L{i} depth table · service order {slots}")
            block(order_fee-row["order_selector"],"host_fixed",f"L{i} logical plane cost grouped at entry")
        if "embedded_prep" not in row:
            block(terms["activation"]+terms["code"],"prep",f"L{i} activation and code costs grouped at entry")
        expert = row["expert_count"]-terms["controller"]
        visit=dict(layer=i,start=layer_start,reader=reader_start,expert=t,expert_end=t+expert,
                   first_early=row["cursor"],early_endpoints=[reader_start+x for x in detail["edges"]])
        visits.append(visit)
        if "keys" in row:
            visit["keys"]=row["keys"]
        if "service_to_logical" in row:
            visit.update({k:row[k] for k in ("keys","service_keys","service_to_logical",
                         "logical_to_service","order_fee","order_selector")})
        if expert_trace is not None:
            chunk = expert_trace[i]
            trace_export.detail(chunk,row,t,spans,waits)
        else:
            spans.append([t,t+expert,["expert"],f"L{i} combined work and waits"])
        t+=expert
        if i+1 < len(rows):
            next_ = details[i+1]
            extra=next_["extra"]
            method=next_["action"]
            if method=="terminal":
                start=t-row["terminal_window"]+next_.get("cache_fee",0)
                spans.append([start,start+next_["q0"],["pi_owner"],"Preload Q0 in last consumer"])
                block(extra,"cpu",f"L{i} terminal cache, issue and join fee" if next_.get("cache_fee")
                      else f"L{i} terminal issue and join fee")
            elif method=="combine":
                spans.append([t,t+next_["q0"],["pi_owner"],"Preload Q0 in combine"])
                block(extra,"host_fixed",f"L{i} incremental joint work")
        combine="combine in logical order 0123" if "service_to_logical" in row else "combine"
        block(terms["combine"],"cpu",f"L{i} {combine}")
        visit["end"]=t
    readout_start=t
    spans.extend(shifted(read_plan["spans"],t))
    t += read_plan["count"]
    return dict(id=name,step=step,live=n,hz=TICK_HZ,ticks=t,ms=t/MS,
                spans=sorted(spans,key=lambda v:v[0]),resources=sorted({s for _,_,rr,_ in spans for s in rr}),
                layers=visits,readout_start=readout_start,waits=sorted(waits,key=lambda v:v["start"]),
                expert_detail=expert_trace is not None)


def one_arm(result,positions,discovery,endpoints,physical,costs,paired,mix,fixed,
            line_rates=False,expert_trace=None,head_panel=None,compute=None,policies=POLICIES):
    d = result["donor"]
    service = Service(**next(s for s in discovery["services"] if s["name"]==d))
    pi = dict(discovery["transport"][d])
    if line_rates:
        pi["slope"] = MS/51100
    if compute is None:
        compute = engine(pi,physical,service,endpoints[d],mix)
    heads = {r:readout(pi,costs,paired,discovery["head"]["merge"],r,emit=True) for r in (104,128)}
    width=128
    if head_panel:
        heads[104]=tied.project(head_panel,base=BASE,emit=True)
        if heads[104]["stats"]["end"]>CART["head"][1]:
            raise ValueError("head crosses its cart owner")
        width=104
    total,counts,variants = Counter(),Counter(),Counter()
    rows=result["rows"]
    if len(rows)!=LAYERS*len(positions):
        raise ValueError("incomplete expert visits")
    direct,trace = [],None
    for j,position in enumerate(positions):
        name,step,n,token,_ = position
        span=rows[LAYERS*j:LAYERS*(j+1)]
        show = j==0
        options,resources,terms,detail = compute(span,n,detail=show)
        prices=[]
        for i,row in enumerate(span):
            price=layer_price(row,i,position,costs)
            terms.update(price)
            prices.append(price)
            resources.update(row["components"])
        common = sum(fixed.values())
        lease=resources.get("owned_lease",0)
        if lease:
            terms["owned_lease"]=lease
        emb = {}
        for w in heads:
            pieces=embedding(token,w)
            emb[w]=sum(pi["launch"]+wire(pi,size)+pi["join"] for _,size in pieces)
        terms.update(embedding=emb[width],fixed=common,readout=heads[width]["count"])
        reference=sum(terms.values())
        local = {k:reference+options[k]-options["hybrid"] for k in policies}
        for w in heads:
            local["page"+str(w)] = reference+heads[w]["count"]-heads[width]["count"]+emb[w]-emb[width]
        local["ordinary_scalar_gap"] = options["scalar"]-options["ordinary"]
        local["ordinary_scalar_gross"] = local["ordinary_scalar_gap"]+options["ordinary_wait"]-options["scalar_wait"]
        local.update({k:options[k] for k in options if k.endswith("_wait")})
        if show:
            for r in detail:
                r["q0"]=pi["launch"]+wire(pi,r["q0_bytes"])+pi["join"]
            trace=trace_point(position,span,prices,common+emb[width]+lease,heads[width],detail,expert_trace)
            if trace["ticks"] != reference:
                raise ValueError("whole-position trace mismatch")
        total.update(terms)
        counts.update(resources)
        variants.update(local)
        direct.append([name,step,n,reference,local["page104"],local["ordinary"],terms["early_wait"],
                       terms["expert_idle_wait"],terms["expert_exposed"]])
    mean = {k:v/len(positions) for k,v in counts.items()}
    wall = {k:v/len(positions)/MS for k,v in total.items()}
    alternatives={k:v/len(positions)/MS for k,v in variants.items()}
    if abs(sum(wall.values())-alternatives["hybrid"])>1e-5:
        raise ValueError("timeline does not conserve wall time")
    return dict(wall_ms=wall,means=mean,policies_ms=alternatives,rows=direct,trace=trace,
                heads={w:{k:v for k,v in h.items() if k!="spans"} for w,h in heads.items()})


def replay(ledger,*,physical,costs,discovery,line_rates,positions,lengths,endpoints,fixed,mix,
           paired=None,stream_panel=None,head_panel=None,detail=None,release="logical",
           projection_clock=None,signed_panel=None,activation_panel=None):
    policies=policies_for(projection_clock)
    if signed_panel:
        projection.panel(signed_panel,"v6-signed-pi")
    legacy = ledger.get("schema") == "v6c-old-byte-sensitivity-v1"
    cohort = [x["id"] for x in lengths]
    if ledger.get("schema") == "broad64-native-release-v1":
        if ledger["position_index"] != [list(p[:2]) for p in positions]:
            raise ValueError("recut requires its own ordered positions and trace")
        if detail:
            if detail.get("route_source")!=ledger.get("route_source"):
                raise ValueError("different routes for band detail")
            detail=dict(detail,results={k.rsplit("/",1)[0]:v for k,v in detail["results"].items()
                                        if k.endswith("/"+release)})
        subset = {}
        for key,arm in ledger["results"].items():
            k,mode=key.rsplit("/",1)
            if mode!=release:
                continue
            if release!="logical" and any("demand_sector_edges" not in row for row in arm["rows"]):
                raise ValueError("missing physical release edges")
            if (arm["arm"],arm["donor"])!=tuple(k.split("/")[:2]):
                raise ValueError("wrong layout or rate for release ledger")
            subset[k]=arm
        if not subset or (detail and not detail["results"].keys()<=subset.keys()):
            raise ValueError("requested release absent")
        ledger=dict(ledger,results=subset,pin_sectors=111)
    elif release!="logical":
        raise ValueError("recut must use its own expert ledger")
    if not legacy and (ledger["cohort"] != cohort or len(set(ledger["training_prompts"]))!=7
                       or set(ledger["training_prompts"]) & set(cohort)):
        raise ValueError("evaluation leakage or wrong join")
    if paired:
        costs=dict(costs)
        for key,data in paired["details"].items():
            for term in ("act","setup"):
                costs[key+"_"+term] = data["prep"][term]
    if stream_panel:
        if (legacy or ledger["pin_sectors"]!=111 or stream_panel["rom_zhash"]!=PINS["v6-bank-pi"]
                or stream_panel["evidence"]!="MEASURED-PHYS"):
            raise ValueError("active bank clocks require native packet geometry")
        costs=dict(costs)
        for key,data in stream_panel["details"].items():
            for field in ("act","setup"):
                costs[key+"_"+field]=data["prep"][field]
    if detail and (detail["id"],detail["step"])!=tuple(positions[0][:2]):
        raise ValueError("expert trace is for another position")
    results,engines={},{}
    for key,result in ledger["results"].items():
        d=result["donor"]
        if d not in engines:
            s = Service(**next(s for s in discovery["services"] if s["name"]==d))
            pi=dict(discovery["transport"][d])
            if line_rates:
                pi["slope"]=MS/51100
            engines[d]=engine(pi,physical,s,endpoints[d],mix,projection_clock)
        trace=detail["results"].get(key) if detail else None
        rates=costs
        if signed_panel and key.split("/")[-1] in ("signed-s","signed-d"):
            prep=signed_panel["details"]["dn6/signed"]["prep"]
            rates=dict(costs,dn6_setup=prep["setup"],dn6_act=prep["act"])
        if activation_panel:
            if (activation_panel["rom_zhash"]!=PINS["v6-activation-carry"]
                    or activation_panel["evidence"]!="MEASURED-PHYS"
                    or not stream_panel or not signed_panel or key.split("/")[-1]!="signed-d"):
                raise ValueError("V6AD requires matched signed down packets")
            rates=dict(rates,**{dn+"_act":activation_panel["clocks"][dn]["serial"] for dn in ("dn4","dn6")})
        results[key] = one_arm(result,positions,discovery,endpoints,physical,rates,paired,mix,fixed,
                               line_rates,trace,head_panel,engines[d],policies)
        results[key]["dn6_prep"]={k:rates[k] for k in ("dn6_setup","dn6_act")}
    metrics = dict(positions=len(positions),requests=len(lengths),decisions=sum(x["generated"] for x in lengths),
                   prompt_ids=sum(x["prompt"] for x in lengths))
    for key,arm in results.items():
        metrics.update({key.replace("/","_")+"_"+label+"_ms":v for label,v in arm["policies_ms"].items()})
    return dict(evidence="INFEASIBLE-OLD-BYTES" if legacy else "SIM-CONDITIONAL",
                summary={k:v["policies_ms"] for k,v in results.items()},
                fields=["id","step","live","count","page104","ordinary","early_wait","expert_wait","expert_pi"],
                source=ledger.get("schema"),release=release,lengths=lengths,results=results,metrics=metrics,
                fixed=fixed,paired=bool(paired),operators=policies,costs=costs,line_rates=line_rates,
                projection=projection_clock,release_variant=ledger.get("release_variant",release),
                signed_rom=signed_panel and signed_panel["rom_zhash"],
                stream_rom=stream_panel and stream_panel["rom_zhash"],head_rom=head_panel and head_panel["rom_zhash"],
                limitations=[
                    "Conditional packet math. The CPU reader and PC scorer are distinct quality checks.",
                    ("Q4 packet Q/K/O use physical V6D. Ordered V is "+projection_clock["value"]+
                     ". Simultaneous CPU and RSP reservations include unclassified work. Partial carries use idle clocks."
                     if projection_clock else
                     "Native Q4 Q/K/O and Q8 V use the matrix rate proxy. host_bound reserves CPU throughout."),
                    "One exposed host read after the early list. No HEAD knowledge before its visibility.",
                    "Post-append physical attention replaces all twelve softmax calls and both reader stages.",
                    "Activation conversion, combine, image switch and fixed controls are each counted once.",
                    "The 104-row readout projects the full vocabulary from a measured stream when head_rom is present.",
                    "Initial head ownership and init are in prefill. Embedding CPU gather is unpriced.",
                    "Prep and code loads are serialized and shown together at layer entry. Their exact internal offsets are unknown.",
                    "No unresolved CPU/RSP/SP shares are credited as available execution."
                ])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
