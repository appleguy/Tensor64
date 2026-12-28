"""Translate a native V6C expert trace into causal display intervals without repricing."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from argparse import ArgumentParser


def early_gate(index, start, raw_end, visible, need, poll, idle, loss, spans, waits,
               *, prep=0, skip=0):
    """Expand the exact poll schedule from v6_live_attention.observed."""
    period=poll+idle
    release=start+loss+prep+poll
    if poll<=0 or idle<0 or loss<0 or (loss+prep)%period or raw_end>visible:
        raise ValueError("invalid early HEAD calendar")
    if prep and (skip<=0 or skip*period<poll+prep or skip*period>loss+prep):
        raise ValueError("activation does not fit inside the missed poll window")
    now=start
    while now<release:
        end=now+poll
        success=now+poll//2>=visible
        if success!=(end==release):
            raise ValueError("early HEAD changed before the recorded poll")
        state="ready" if success else "pending"
        spans.append([now,end,["cpu"],f"L{index} early HEAD {need} · {state}"])
        if success:
            return end
        if prep and now==start:
            spans.append([end,end+prep,["prep"],f"L{index} normalized input after short HEAD"])
            end+=prep
            now=start+skip*period
        else:
            now=end+idle
        for a,b,dep,cause in ((end,min(now,raw_end),"sd","SD transfer pending"),
                              (max(end,raw_end),min(now,visible),"controller","HEAD visibility delay"),
                              (max(end,visible),now,"cpu","Next legal HEAD poll")):
            if b>a:
                waits.append(dict(start=a,end=b,resource="cpu",state="blocked",blocked_by=dep,
                                  cause=cause,task=f"L{index} early list needs HEAD {need}",
                                  required_head=need,raw_end=raw_end,visible_by=visible,release=release,
                                  confidence="model with observed poll gate"))
    raise ValueError("missing successful HEAD read")


def detail(layer,row,offset,spans,waits):
    """Retain wait dependencies, physical owners and observed, rather than predicted, releases."""
    index=row["layer"]
    if "service_to_logical" in row:
        perm=row["service_to_logical"]
        if (sorted(perm)!=[0,1,2,3] or layer["service_to_logical"]!=perm
                or row["logical_to_service"]!=[perm.index(i) for i in range(4)]
                or [row["keys"][i] for i in perm]!=layer["service_keys"]
                or row["service_keys"]!=layer["service_keys"]
                or any(layer["service_keys"][p["rank"]]!=p["key"]
                       for records in ("pi","demand_jobs") for p in layer[records])):
            raise ValueError("service order changed the logical route")
    if (layer["layer"]!=index or layer["count"]+row["controller_count"]!=row["expert_count"]
            or layer["controller_count"]!=row["controller_count"] or layer["keys"]!=row["keys"]
            or layer["early_jobs"]!=row["early_jobs"] or layer["first_early"]!=row["cursor"]
            or layer["terminal_window"]!=row["terminal_window"]):
        raise ValueError("expert trace and price disagree")
    def emit(start,end,resource,label):
        if not 0<=start<=end<=layer["count"]:
            raise ValueError(("event outside expert envelope",label,start,end))
        if end>start:
            spans.append([offset+start,offset+end,[resource],f"L{index} {label}"])
    def blocked(start,end,resource,task,dependency,cause,release,confidence,**fields):
        if end>start:
            waits.append(dict(start=offset+start,end=offset+end,resource=resource,task=f"L{index} {task}",
                              state="blocked",blocked_by=dependency,cause=cause,release=offset+release,
                              confidence=confidence,**fields))
    prep=layer.get("prep",[])
    if sum(x["end"]-x["start"] for x in prep)!=row.get("embedded_prep",0):
        raise ValueError("rank preparation missing or counted twice")
    labels={"normalized":"normalized input quantization","down_activation":"down input quantization",
            "q4_setup":"load Q4 IMEM","q6_setup":"load Q6 IMEM"}
    for event in prep:
        emit(event["start"],event["end"],"prep",f'rank {event["rank"]} · {labels[event["kind"]]}')
    demand=layer["demand_jobs"]
    polls=layer["head_reads"]
    groups={}
    for wait in layer["wait_groups"]:
        need=layer["first_demand"]+wait["need"]
        job=demand[wait["need"]-1]
        seen=polls[wait["first_read"]:wait["stop_read"]]
        if (job["head"]!=need or job["service"][1]!=wait["raw_end"] or not seen
                or seen[-1]["head"]<need or any(p["head"]>=need for p in seen[:-1])):
            raise ValueError("observed release does not match the waiting band")
        for sample in seen:
            groups[sample["start"]]=(wait,need,seen[-1]["end"])
    for job in demand:
        start,end=job["service"]
        if start < job["published"]:
            raise ValueError("demand before publication")
        emit(start,end,"sd",f'HEAD {job["head"]} · expert {job["key"]} · {job["sectors"]} sectors')
    ready={r["start"]:r["head"] for r in polls}
    timeline=layer["events"]
    window={p["issue"]:p for p in layer["pi"]}
    prior_band, last_band = {}, {}
    for p in sorted(layer["pi"],key=lambda p:p["band"]):
        prior_band.setdefault(p["band"],last_band.get(p["slot"]))
        last_band[p["slot"]]=p["band"]
    overlap={(p["band"],p["part"]):p for p in layer["pi"] if "issue_span" in p}
    previous=0
    delay=0
    for i,event in enumerate(timeline):
        a,b=event["start"],event["end"]
        args=event.get("args",[])
        kind=event["kind"]
        if kind=="consume":
            band,shape=args if args else (event["band"],event["shape"])
            emit(a,b,"consumer",f"rank {band//28} · {shape} · band {band} · CPU, RSP and SP DMA")
            continue
        if kind=="unattributed_host":
            nxt=timeline[i+1]
            if nxt["kind"]=="idle":
                wait,need,observed=groups[b]
                task=f'band {wait["band"]} needs HEAD {need}'
                raw=wait["raw_end"]
                visible=wait["visible_by"]
                for lo,hi,dep,cause in ((a,min(b,raw),"sd","SD transfer pending"),
                                       (max(a,raw),min(b,visible),"controller","HEAD visibility delay"),
                                       (max(a,visible),b,"cpu","Next legal HEAD poll")):
                    blocked(lo,hi,"cpu",task,dep,cause,observed,"model with observed poll gate",
                            required_head=need,raw_end=offset+raw,visible_by=offset+visible)
                delay+=b-a
            else:
                emit(a,b,"host_fixed","Unclassified host interval")
        elif kind=="gate":
            emit(a,b,"cpu",f"rank {args[0]} activation gate")
        elif kind=="pi_probe":
            part=overlap[tuple(args)]
            if part["probe"]!=[a,b] or part["probe_idle"]!=(part["wire"][1]<=a):
                raise ValueError("invalid row 32 PI observation")
            action="clear · issue low after join" if part["probe_idle"] else "busy · defer low"
            emit(a,b,"cpu",f'B{part["band"]-1} row 32 · PI {action}')
        elif kind in ("pi_issue","pi_wait","pi_join"):
            part=overlap[tuple(args)]
            activation=part.get("overlap") in ("activation", "input")
            purpose="first gate projection" if part.get("overlap")=="input" else "first down projection" if activation else (
                "high fragment" if "probe" in part else "low fragment after row 32")
            tag=f'B{part["band"]} · {part["size"]} B · {purpose}'
            if kind=="pi_issue":
                if (part["issue_span"]!=[a,b] or a<previous or part["head"]<part["required_head"]
                        or part["issue"]!=a or (activation and part["activation"][0]!=b)):
                    raise ValueError("invalid concurrent PI issue")
                previous=part["joined"]
                emit(a,b,"cpu","Issue "+tag)
                suffix=" during activation preparation" if activation else " during Q6"
                emit(*part["wire"],"pi",tag+suffix)
            elif kind=="pi_wait":
                if (activation and a!=part["activation"][1]) or b!=part["wire"][1]:
                    raise ValueError("concurrent PI wire mismatch")
                cause="Activation ready before PI" if activation else "Q6 strip ready before PI"
                blocked(a,b,"cpu",tag,"pi",cause,part["joined"],
                        "modeled wire endpoint",ack=part["ack"])
            else:
                if part["join_span"]!=[a,b] or part["joined"]!=b:
                    raise ValueError("invalid concurrent PI join")
                emit(a,b,"cpu",f'PI join · ACK {part["ack"]} B')
        elif kind in ("sync","carry"):
            part=window[a]
            tag=f'B{part["band"]} · {part["size"]} B · {part["cart_owner"]} · slot {part["slot"]}'
            if part["head"]<part["required_head"] or part["joined"]!=b or a<previous:
                raise ValueError("PI owner, issue or ACK mismatch")
            previous=b
            if kind=="sync":
                emit(a,b,"pi",tag+" · synchronous service including host")
                blocked(a,b,"consumer",tag,"pi","Synchronous read must join before use",b,
                        "service envelope includes issue and join",ack=part["ack"],
                        pi_piece=dict(layer=index,band=part["band"],size=part["size"],
                                      slot=part["slot"],part=part["part"],dest=part["dest"],
                                      prior_band=prior_band[part["band"]],
                                      cart=part["cart"],source=part["cart_owner"],
                                      required_head=part["required_head"],head=part["head"]))
            else:
                _,_,_,lead,work=args
                start,end=part["wire"]
                emit(start,end,"pi",tag+" · prefetch")
                emit(a,a+lead,"cpu","Issue "+tag)
                finish=a+lead+work
                if finish<end:
                    blocked(finish,end,"cpu",tag,"pi","Consumer finished before PI",b,
                            "modeled wire endpoint",ack=part["ack"])
                emit(max(finish,end),b,"cpu",f'PI join · ACK {part["ack"]} B')
        elif kind=="post":
            emit(a,b,"cpu",f'Publish {args[1]} SD jobs')
        elif kind.startswith("read_") or kind=="idle":
            need=" / need "+str(groups[a][1]) if a in groups else ""
            if kind=="read_gate":
                need=f' / need {event["required_head"]} before down activation'
            emit(a,b,"cpu",f"Observed HEAD {ready[a]}{need}")
        elif kind!="end":
            raise ValueError(f"unknown scheduler event {kind}")
    if delay!=row["components"]["idle_wait"]:
        raise ValueError(("HEAD wait mismatch",delay,row["components"]["idle_wait"]))


def validate(trace):
    lanes=defaultdict(list)
    for a,b,resources,label in trace["spans"]:
        for k in resources:
            lanes[k].append((a,b,label))
    for w in trace["waits"]:
        if w["end"]>w["release"] or w["release"]>trace["ticks"]:
            raise ValueError("invalid release")
        lanes[w["resource"]].append((w["start"],w["end"],w["task"]))
    for k,events in lanes.items():
        cursor=0
        for a,b,what in sorted(events):
            if not cursor<=a<b<=trace["ticks"]:
                raise ValueError(("conflicting lane",k,cursor,a,b,what))
            cursor=b
    return sorted(lanes)


def export(result,arm):
    trace=result["results"][arm]["trace"]
    if (not trace["expert_detail"] or result["evidence"]!="SIM-CONDITIONAL"
            or len(trace["layers"])!=12 or trace["id"]!="b01" or trace["step"]!=1):
        raise ValueError("trace is not the joined Broad64 witness")
    reader=result.get("reader","pc")
    trace.update(model="TinyBrainBot V6 Think · V8 affine Q4_K_M + 12 Q8_0 V · FP16 KV",
                 reader=reader,release=result.get("release_variant",result.get("release")),
                 arm=arm,evidence=result["evidence"],origin="Count 0 at entry to decode after the first prediction",
                 coverage_note="Broad64 b01, first subsequent prediction. Modeled timing with physical anchors. "
                     "Each consumer groups CPU, RSP and SP DMA. Early SD includes gaps. Host, preparation "
                     "and selection positions are estimates. Blank spans alone do not establish idle time.",
                 resources=validate(trace))
    if result.get("projection"):
        p=result["projection"]
        impl={"rsp":"RSP with A8 inputs","a12":"RSP with A12 inputs",
              "c":"scalar FP32 inputs","t":"lookup FP32 inputs"}
        if result.get("decode_value"):
            variant=result["decode_value"]["mode"]
            impl["t"]={"t":"table","c":"compiler pair","s":"spaced pair","n":"signed conversion",
                       "native":"native compiler pair","stripe32":"32-row K-block stripes",
                       "scheduled":"scheduled 32-row K-block stripes"}[variant]+" · ordered FP32 inputs"
            trace["decode_value"]=result["decode_value"]
            if result["decode_value"].get("joint") and any(
                    "K3 and V1 joint exit" in label for _, _, _, label in trace["spans"]):
                joint=result["decode_value"]["joint"]
                trace["model"]+=" · V6KC "+("V1 suffix at row 32" if joint["arm"]=="l" else "serial V1 suffix")
                trace["coverage_note"]+=(" V6KC uses the whole measured K2-ready to V1-joined envelope "
                    "only where V0 is ready and all source cuts match. PI completion inside it is estimated "
                    "within the status observations. Intervals between Count brackets remain unassigned.")
        if result.get("owned") and any(" V6QO " in s[3] for s in trace["spans"]):
            owned=result["owned"]
            trace["owned"]={key:owned[key] for key in ("arm","match","lease","total","scale_delta")}
            trace["model"]+=" · grouped QKV · "+("reduced" if owned["arm"]=="r" else "full")+" cache maintenance"
            trace["coverage_note"]+=(" V6QO times the grouped window between Q0/V0 and O0 joins. "
                "Diagnostic intervals are rescaled to the lean median. V work is apportioned within the "
                "six transfers per band. Wire ends are estimates bounded by idle samples. "
                "Unassigned gaps do not establish free time.")
        trace["model"]+=" · signed Q6 · expanded Q4 Q/K/O · V "+impl.get(p["value"],p["value"])
        if "kv_clock" in p:
            kv=p["kv_clock"]
            trace["kv_mode"]=kv["mode"]
            trace["model"]+=" · "+{"r":"FP16 KV","h":"FP16 KV · shared RoPE",
                "f":"expanded KV","s":"expanded KV · split stores","t":"expanded KV · paired attention"}[kv["mode"]]
            trace["coverage_note"]+=(" RoPE includes insertion. One CPU reservation covers all grouped "
                                     "attention operations. Internal stage durations are estimates.")
        trace["coverage_note"]+=(" Full-band CPU/RSP reservations include reduction and internal waits. "
                                "Physical projection measurements constrain whole calls only.")
    from .v6_attribution import annotate
    return annotate(trace)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--arm",default="stable213/resident1/single")
    args=parser.parse_args()
    with gzip.open(args.input) as stream:
        data=export(json.load(stream),args.arm)
    args.output.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    print(data["arm"],data["ticks"],len(data["spans"]),len(data["waits"]),data["resources"])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
