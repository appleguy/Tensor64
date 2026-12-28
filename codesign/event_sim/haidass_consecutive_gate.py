"""Replay the complete HCG gate interval inside the existing .158 prefix calendars.

stdin: accepted HCG capture. The scoring file preserves the paired clocks,
while the original pack rows identify the six individual CPU conversions.
"""
import argparse
from collections import Counter,defaultdict
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys
from types import ModuleType

HZ=46_875_000
MS=1000/HZ
PIN="932897a46683a8c7c0fa9fc8cf9d9db416228d64eb0dfb4598e864426b45770b"
ROOT="row-pair/active/sweep/"
FIVE=(11,16,20,22,25)


def need(condition,message):
    if not condition:raise ValueError(message)


def ticks(stop,start):
    n=(stop-start)%2**32
    need(n<2**31,"backward Count")
    return n


def template(row,parts):
    """One complete observed trace, without taking independent site medians."""
    events=[]
    active={p["piece"]:p for p in parts["pi"]}
    packs={p["i"]:p for p in row["packs"]}
    for raw,cmd in zip(row["cmds"],parts["commands"],strict=True):
        n,i=cmd["slab"],cmd["i"]
        piece=cmd["piece"]
        pack=ticks(raw["setup0"],packs[i]["pack0"]) if n==0 else 0
        wire=active[piece]["pi"] if piece is not None else 0
        e=dict(n=n,i=i,piece=piece,pack=pack,gap=cmd["gap"],issue=cmd["issue"],
               work=cmd["work"],post=cmd["after_join"],tail=cmd["tail"],pi=wire)
        e["total"]=e["gap"]+pack+cmd["wall"]
        need(e["total"]==sum(e[k] for k in ("gap","pack","issue","work","tail","post")),
             "mispriced handoff")
        if piece is not None:
            need(e["issue"]<wire<e["issue"]+e["work"] and not e["tail"] and
                 (active[piece]["slab"],active[piece]["i"])==(n,i),"changed joint observation")
        events.append(e)
    need(sum(e["total"] for e in events)==row["charged"]==parts["counts"]["charged"]
         and sum(e["pack"] for e in events)==parts["counts"]["prep"]
         and sum(e["total"] for e in events if e["n"]==14)==parts["counts"]["tail_m"]
         and [e["piece"] for e in events if e["pi"]]==list(range(10,29)), "capture coverage")
    return dict(id=row["id"],arm=row["arm"],charged=row["charged"],events=events)


def observations(score,raw,pricing):
    x=pricing.check_capture(raw)
    need(score["evidence"]=="MEASURED-PHYS" and score["rom_zhash"]==PIN==pricing.PIN
         and score["hz"]==HZ and all(score[k]==x[k] for k in ("plan","rows","cuts","terminal")),
         "expected accepted Image C receipt")
    rows={}
    for case,parts in zip(x["cases"],score["decomposition"],strict=True):
        need(pricing.decompose(case)==parts,"score and capture disagree")
        if not case["warmup"]:rows[case["id"]]=template(case,parts)
    pairs=[p["ids"] for p in score["paired"]["pairs"]]
    need(len(rows)==12 and len(pairs)==6 and sorted(i for p in pairs for i in p)==list(range(2,14)),
         "missing measured arm")
    saved=[rows[c]["charged"]-rows[d]["charged"] for c,d in pairs]
    need(median(saved)==score["paired"]["median"]["charged"],"different pair reduction")
    return list(rows.values())


def initialize(data):
    global S,A,H,R,LAYOUT,SCORE,HGS,OBS,PRIOR
    key="codesign.event_sim.haidass_gate_sweep"
    S=sys.modules[key]=ModuleType(key)
    S.__package__="codesign.event_sim"
    exec(compile(data["sweep_source"],"<hgs>","exec"),vars(S))
    S.initialize(data)
    A,H,R=S.A,S.H,S.R
    LAYOUT,SCORE,HGS,OBS=data["hcmap"],data["hcscore"],data["hgs_calendar"],data["observed"]
    PRIOR={(x["ctrl"],x["id"]):x["rows"] for x in HGS["schedules"]}
    need(len(PRIOR)==27 and SCORE["cuts"]==S.SCORE["cuts"],"different control")


def command_key(n,i):
    return (f"g{i}@" if i!=5 else "")+f"op:14.{n}.rsp"


def match(j,marks,arm):
    """Match both the input and every dispatch, including later down reads."""
    pool=j["pool"]
    plan=LAYOUT[arm]["order"]
    launch_map={m["start"]:m["name"] for m in plan if "cart" in m}
    commands=[m for m in plan if m["resource"]==["cpu","rsp"]]
    snapshot=H.S.MAP[pool]
    row=snapshot["row_addresses"][0]["address"]
    fixed=snapshot["fixed_prefix"]
    rows=[row]+[x["base"] for x in fixed[:5]]
    coord=rows==[r["base"] for r in SCORE["rows"]] and all(
            p["address"]==row+k*26880 for k,p in enumerate(snapshot["row_addresses"][:4]))
    for n in range(15):
        slab=H.R.B.MAP[pool][f"op:14.{n}.rsp"]
        coord&=(slab["base"]==S.PROFILE[n]["base"] and slab["strips"]==(7 if n<14 else 6)
                and slab["weight"]==R.MATRIX and all(x[t]-row==SCORE["plan"][t]+i*26880+
                    (896*n if t=="out" else 0) for i,x in enumerate(slab["rows"]) for t in ("act","sums","out")))
    wires=sorted((m for m in marks.values() if m.resources==("pi",) and m.end>m.start
                  and m.name.startswith(("op:14.","op:16."))),key=lambda s:s.start)
    result=Counter()
    result["pieces"]=len(wires)
    result["rows"]=int(coord)
    result["groups"]=j["groups"]
    if j["groups"]!=6 or len(wires)!=29:return dict(result,exact=False)
    live={m.start:m.name for m in wires}
    for w,cut in zip(wires,SCORE["cuts"],strict=True):
        q=H.R.pi_extent(H.srcs[pool],w.name,marks)
        for k,field in (("size","bytes"),("cart","original"),("dest","dest")):
            result[k]+=int(q.get(k)==cut[field])
    for m in commands:
        record=marks[m["name"]]
        if record.end==record.start:continue
        want=launch_map.get(m["start"])
        if live.get(record.start)==want:
            result["command"]+=1
            if want:result["joint"]+=1
    result["no_early_use"]=int(wires[9].end<=marks[commands[0]["name"]].start)
    expected=len(commands)==(90 if arm=="c" else 48)
    exact=bool(coord and expected and result["size"]==result["cart"]==result["dest"]==29 and
               result["command"]==len(commands) and result["joint"]==19 and result["no_early_use"])
    return dict(result,exact=exact)


def origin(arm):
    """Build exact physical cut-to-command and predecessor maps for layer zero."""
    result={}
    by_time={m["start"]:k for k,m in enumerate(x for x in LAYOUT[arm]["order"] if "cart" in x)}
    for item in LAYOUT[arm]["order"]:
        if item["resource"]==["cpu","rsp"]:
            result[item["name"]]=by_time.get(item["start"])
    return result


def handoffs(tasks,costs,events):
    """Put measured CPU-only gaps before their PI launches, never on the wire."""
    out=[]
    names=set()
    for t in tasks:
        if t.name in events:
            need(set(t.resources)=={"cpu","pi"},"unexpected launch")
            name="hcg_gap@"+str(events[t.name])
            out.append(replace(t,name=name,ticks=0,resources=("cpu",)))
            costs[name]=0
            names.add(name)
            t=replace(t,depends_on=(name,))
        out.append(t)
    need(len(events)==len(names)==19,"19 distinct issue gaps")
    return out


def context(ref,arm):
    wires=[m["name"] for m in LAYOUT[arm]["order"] if "cart" in m]
    starts=[ref["marks"][key].dependencies[0] for key in wires]
    updated=dict(ref,costs=dict(ref["costs"]),wires=wires,starts=starts)
    updated["tasks"]=handoffs(ref["tasks"],updated["costs"],{s:k for k,s in enumerate(starts) if k>=10})
    return updated


def paid_control(j,lower,base):
    return dict(tasks=base["work"],marks=base["marks"],costs=base["cost"],
                old_live=A.launch_states(base["marks"],lower[2]),arm="c",assigned={},active={},empty=set(),
                paid=base["stats"],old=dict(costs=base["stats"]),pool=j["pool"])


def only_first(j,ctrl,lower,base):
    # Keep all unrelated equations, including QKV, on the paid route.
    original=R.policy
    try:
        R.policy=lambda mode,matrix,g,n:matrix==R.MATRIX
        return S.prepare(j,ctrl,lower,base,"d")
    finally:
        R.policy=original


def catalog(template):
    return {(e["n"],e["i"]):e for e in template["events"] if e["pi"] and e["n"]<14}


def transfer_class(x,book):
    """Only alter a pessimistic join. Keep the local command and wire prices."""
    if x["age"] or x["pack"]:return None
    e=book.get((x["index"],x["group"]))
    if e and e["size"]==x["size"] and e["lead"]==x["lead"]:return "slab"
    if any(e["size"]==x["size"] and e["lead"]==x["lead"] for e in book.values()):return "size"
    return None


class Binding:
    def __init__(self,template,background=None,relax=None):
        self.template=template
        self.background=background
        self.relax=relax

    def __call__(self,mode,arm,ref,active):
        if self.background:
            prices,joins,restore,selected,_,prefix=S.Binding(*self.background)(mode,arm,ref,active)
        else:
            prices,joins,restore,selected,prefix={},{},{},{},{}
        need(not restore,"unexpected restoration")
        c=Counter()
        costs=ref["costs"]
        marker={}
        self.replaced=set()
        self.live={}
        if self.template:
            trace=self.template
            slots=origin(trace["arm"])
            need(len(slots)==len(trace["events"]),"different command count")
            # Retire .158's prices for the entire measured interval, including
            # launch and M. The ten earlier ingress prices stay on their owners.
            for e in trace["events"]:
                n,i,k=e["n"],e["i"],e["piece"]
                name=command_key(n,i)
                need(slots[name]==k and name not in marker,"command or launch mismatch")
                cmd=e["work"]+e["tail"]+e["post"]
                pause=e["gap"]
                prefix.pop(name,None)
                joins.pop(name,None)
                selected.pop(name,None)
                if k is not None:
                    launch,wire=ref["starts"][k],ref["wires"][k]
                    marker["hcg_gap@"+str(k)]=pause
                    pause=0
                    marker[launch]=e["issue"]
                    marker[wire]=e["pi"]-e["issue"]
                    self.live[name]=(k,launch,wire,e)
                    if n<14 and arm!="c":
                        x=active[name]
                        need(x["wire"]==wire and x["launch"]==launch and not x["age"],"different neighbor")
                        selected[name]=(x,dict(launch=e["issue"],wire=marker[wire],wall=e["issue"]+cmd))
                    c["hcg_pi"]+=e["pi"]
                    c["hcg_joint"]+=1
                    if k in FIVE:
                        c["hcg_five"]+=1
                        c["five_pi"]+=e["pi"]
                        c["five_before"]+=costs[wire]
                if n==0 and arm=="c":
                    marker["prepare@"+name]=pause+e["pack"]
                    pause=0
                else:
                    # A paired preparation owns the CPU and RSP. The preceding
                    # inter-command gap is a CPU reservation alone.
                    cmd+=e["pack"]
                if pause:prefix[name]=pause
                marker[name]=cmd+pause
                c["hcg_pack"]+=e["pack"]
                c["hcg_work"]+=e["work"]
                c["hcg_gap"]+=e["gap"]
                c["hcg_tail"]+=e["tail"]
                c["hcg_issue"]+=e["issue"]
                c["hcg_return"]+=e["post"]
                if n==14:c["hcg_m"]+=e["total"]
            self.replaced=set(marker)
            prices.update(marker)
            c["hcg_debit"]=trace["charged"]
        if self.relax:
            for name,ticks0 in list(joins.items()):
                tier=transfer_class(active[name],BOOK)
                if tier and (tier==self.relax or self.relax=="size"):
                    c[tier+"_freed"]+=1
                    c[tier+"_saved"]+=ticks0
                    del joins[name]
                    del prefix[name]
        # A.calendar reconciles the actual CPU charge and PI clocks. Rebuild
        # the partition after excluding every superseded .158 debit.
        for k,v in prices.items():
            resources=ref["resources"][k]
            if "cpu" in resources:
                c["old_joint"]+=costs[k]
                c["new_joint"]+=v
                if k in self.replaced:
                    c["measured_old"]+=costs[k]
                    c["measured_new"]+=v
            if "pi" in resources:
                c["old_pi"]+=costs[k]
                c["new_pi"]+=v
        if self.relax=="size":
            # Residual cohort ranked by the wait left on each wire. Two
            # neighboring sizes can have different page cuts and issue leads.
            self.residual=defaultdict(Counter)
            for name,left in joins.items():
                x=active[name]
                kind="in_flight" if x["age"] else "pack" if x["pack"] else "immediate"
                key=(kind,x["size"],x["lead"])
                z=self.residual[key]
                z.update(count=1,ticks=left)
                z["longest"]=max(z["longest"],left)
        c["joined"]=len(joins)
        c["join_ticks"]=sum(joins.values())
        need(c["measured_new"]==c["hcg_debit"],"charged interval not closed")
        return prices,joins,restore,selected,c,prefix

    def validate(self,j,ref,plan,marks,c):
        pay=ref["marks"]
        need(sum(".launch." in m for m in marks)==ref["paid"]["launches"],"PI launches")
        need(all(m.end-m.start==pay[m.name].end-pay[m.name].start for m in marks.values()
                 if m.name.startswith("refill.")), "changed SD price")
        if not self.template:return
        trace=self.template
        a=trace["arm"]
        need(c["hcg_joint"]==19 and c["hcg_five"]==5 and not c["hcg_tail"],"active footprint")
        need(all(marks[k].end-marks[k].start==ref["costs"][k] for names in (ref["wires"],ref["starts"])
                 for k in names[:10]),"changed ingress")
        # Arm c has a separate preparation task and arm d has one RSP
        # preparation in the first wide bracket of each pair.
        begin=marks["prepare@g0@op:14.0.rsp" if a=="c" else "g0@op:14.0.rsp"].start
        end=marks["op:14.14.rsp"].end
        self.ledger=[]
        for name,(piece,launch,wire,e) in self.live.items():
            run,read,kick=marks[name],marks[wire],marks[launch]
            gap=marks["hcg_gap@"+str(piece)]
            need(gap.end==kick.start and kick.end==read.start==run.start and
                 read.end-kick.start==e["pi"] and read.end<=run.end and
                 run.end-kick.start==e["issue"]+e["work"]+e["post"],"changed PI/SP chronology")
            self.ledger.append((piece,kick.start-begin,read.end-begin,run.end-begin))
        need(all(u[2]<v[1] for u,v in zip(self.ledger,self.ledger[1:])),"reordered PI")
        tick=0
        for w in plan.spans:
            if w.start>=begin and w.end<=end and "cpu" in w.resources and w.name.startswith("refill."):
                tick+=w.end-w.start
        need(end-begin==tick+trace["charged"],"unexpected service in measured interval")
        c["local_sd"]=tick
        need(sum(m.end-m.start for m in plan.spans if m.name.startswith("refill.") and
                 "cpu" in m.resources)==sum(m.end-m.start for m in pay.values() if
                 m.name.startswith("refill.") and "cpu" in m.resources),"SD CPU debits")
        need(match(j,marks,a)["exact"],"changed placement")
        need(len(self.ledger)==19 and self.ledger[-1][0]==28,"last M launch")
        for e in trace["events"]:
            name=command_key(e["n"],e["i"])
            source=marks[ref["inputs"][name]]
            command=marks[name]
            need(source.end<=command.start and command.end<=marks[ref["returns"][name]].end,
                 "premature use or release")
        need(c["hcg_m"] and c["hcg_pack"],"forgot M or pack")


def launch_ref(j,lower,ref,arm=None):
    if arm:
        ref=context(ref,arm)
        ref["inputs"]={s:k for s,(_,_,k) in lower[2].items()}
        ref["returns"]={s:H.srcs[j["pool"]]["body"][k]["reader"] for s,k in ref["inputs"].items()
                        if "op:14." in s}
    ref["resources"]={t.name:t.resources for t in ref["tasks"]}
    return ref


def apply(j,ctrl,lower,ref,source,tag=None,relax=None):
    mode="direct"
    opts=None
    if tag is not None:
        key,mode,*opts=next(m for m in S.CASES[ref["arm"]] if m[0]==tag)
    binding=Binding(source,opts,relax)
    row=A.calendar(j,ctrl,lower,ref["arm"],ref,mode,binding=binding)
    c=row["counts"]
    row["saved"]=ref["paid"]["wall_ticks"]-ref["old"]["costs"]["wall_ticks"]-c["change"]
    paid,prior=ref["paid"],ref["old"]["costs"]
    for k,tag0 in (("cpu","cpu"),("rsp","rsp"),("pi_rsp","overlap"),("pi_ready_rsp","blocked"),
                   ("wire_only","wire"),("sd_only","sd")):
        c[k+"_delta"]=prior[k+"_ticks"]-paid[k+"_ticks"]+c[tag0+"_change"]
    c["cpu_free_delta"]=-row["saved"]-c["cpu_delta"]
    if relax=="size":
        row["residual"]={k:dict(v) for k,v in binding.residual.items()}
    if source:
        row.update(sample=source["id"],launches=binding.ledger)
    return row


def signatures():
    order=LAYOUT["d"]["order"]
    starts={m["end"]:m["start"] for m in order if m["resource"]==["cpu","pi"]}
    wires=[m for m in order if "cart" in m]
    return {position:dict(lead=wires[e["piece"]]["start"]-starts[wires[e["piece"]]["start"]],
                         size=wires[e["piece"]]["size"]) for position,e in catalog(OBS[1]).items()}


def center(arm):
    sample=sorted((t for t in OBS if t["arm"]==arm),key=lambda t:t["charged"])
    need(len(sample)==6,"balanced arms")
    return sample[2:4]


def with_shared_tail(template,same):
    events=[e for e in template["events"] if e["n"]!=14]+[e for e in same["events"] if e["n"]==14]
    return dict(template,events=events,charged=sum(e["total"] for e in events),common=same["id"])


PROJECTIONS={"carry":"d_carry","fast":"p_direct","middle":"pair_mid","drain":"pair_drain",
             "idle":"pair_idle","by_slab":"pair_drain","by_size":"pair_drain"}


def summaries(trials):
    fields=("hcg_debit","hcg_m","hcg_work","hcg_pack","hcg_tail","hcg_joint","hcg_pi","hcg_gap",
            "hcg_five","hcg_issue","hcg_return","five_pi","five_before","local_sd","joined","join_ticks",
            "slab_freed","size_freed",
            "slab_saved","size_saved","idle_change","other_price","wire_change","sd_change")
    fields+=tuple(k+"_delta" for k in S.OCC)
    a={k:median(row["counts"][k] for row in trials) for k in fields}
    need(sum(a["hcg_"+p] for p in ("work","pack","gap","issue","tail","return"))==a["hcg_debit"],
         "missing measured issue or return")
    a.update(saved=median(row["saved"] for row in trials),peak=max(r["ring"] for r in trials),
             slots=max(r["slots"] for r in trials))
    return a


def job(args):
    j,ctrl,check=args
    lower=H.S.lower(*H.job_args(j)[:5],H.job_args(j)[6])
    paid=R.observe(j,lower,ctrl)
    d=S.prepare(j,ctrl,lower,paid,"d")
    coverage={arm:match(j,r["marks"],arm) for arm,r in (("c",paid),("d",d))}
    answer=dict(id=j["id"],ctrl=ctrl,coverage=coverage)
    if check=="coverage":return answer
    eligible=coverage["c"]["exact"] and coverage["d"]["exact"]
    prior=PRIOR[ctrl,j["id"]]
    result=answer["variants"]={}
    if eligible:
        c=launch_ref(j,lower,paid_control(j,lower,paid),"c")
        paired=launch_ref(j,lower,only_first(j,ctrl,lower,paid),"d")
        arms={"c":c,"d":paired}
        observations={}
        for source in OBS:
            observations[source["id"]]=apply(j,ctrl,lower,arms[source["arm"]],source)
        answer["samples"]={i:t["saved"] for i,t in observations.items()}
        need(all(answer["samples"][r["id"]]+r["charged"]==LAYOUT["c"]["charged"] for r in OBS),
             "first matrix altered surrounding wall")
        answer["witness"]={k:observations[v]["launches"] for k,v in (("c",2),("d",3))}
        common=sorted(OBS,key=lambda t:sum(e["total"] for e in t["events"] if e["n"]==14))[5]
        for arm in "cd":
            ordered=[observations[t["id"]] for t in OBS if t["arm"]==arm]
            result[arm]=summaries(sorted(ordered,key=lambda x:x["saved"])[2:4])
            result["common_"+arm]=summaries([apply(j,ctrl,lower,arms[arm],with_shared_tail(s,common))
                                              for s in center(arm)])
    else:
        for label in ("c","d","common_c","common_d"):result[label]=dict(saved=0)
    # If this prefix is too short for HCG, the earlier single-pair HGS
    # policy remains legal and independently priced where its geometry fits.
    if eligible:result["best_site"]=result["d"]
    else:
        previous=prior["linked_d"]
        fallback=previous["counts"]["sweeps"]
        need(previous["counts"].get("exact",0)==14*fallback,"partial HGS fallback")
        result["best_site"]=(dict(saved=previous["saved"],fallback=fallback,
                                   **{k+"_delta":previous["counts"][k+"_delta"] for k in S.OCC})
                             if fallback else dict(saved=0))
    for arm in ("d","p"):
        ref=d if arm=="d" else S.prepare(j,ctrl,lower,paid,"p")
        ref=launch_ref(j,lower,ref,"d" if eligible else None)
        for label,tag in PROJECTIONS.items():
            if (tag=="d_carry")!=(arm=="d"):continue
            gate=label[3:] if label.startswith("by_") else None
            scenarios=center("d") if eligible else [None]
            trials=[apply(j,ctrl,lower,ref,t,tag,gate) for t in scenarios]
            row=result[label]=summaries(trials)
            if gate=="size":
                need(trials[0]["residual"]==trials[-1]["residual"],"variant changed join exposure")
                answer["residual"]=[dict(state=k[0],size=k[1],lead=k[2],**v)
                                    for k,v in trials[0]["residual"].items()]
            if not eligible and gate is None:
                need(row["saved"]==prior[tag]["saved"],"unsupported placement changed")
    if check=="probe":
        return dict(id=j["id"],ctrl=ctrl,summary={k:v["saved"] for k,v in result.items()})
    return answer


def combine(results):
    by_job={(row["ctrl"],row["id"]):row for row in results}
    need(set(by_job)==set(PRIOR) and len(HGS["turns"])==64,"different prefix set")
    turns=[]
    rest=defaultdict(lambda:defaultdict(Counter))
    total=defaultdict(Counter)
    peak=defaultdict(Counter)
    for original in HGS["turns"]:
        item={k:original[k] for k in ("id","reason","prompt","generated")}
        for ctrl in R.CONTROL:
            t=original[ctrl]
            job0=by_job[ctrl,t["prefix"]]
            dst=item[ctrl]={k:t[k] for k in ("prefix","jobs","first","content","whole")}
            dst["prior"]={k:t["saved"][k] for k in ("linked_d",*dict.fromkeys(PROJECTIONS.values()))}
            dst["prior"].update(paid=0,delta_d=t["prior"]["delta_d"])
            matched="samples" in job0
            dst["matched"]=matched
            saved=dst["saved"]={}
            for label,r in job0["variants"].items():
                saved[label]=r["saved"]
                need(saved[label]<t["first"]<t["whole"],"first prediction")
                total[ctrl,label].update(r)
                for k in ("slots","peak"):peak[ctrl,label][k]=max(peak[ctrl,label][k],r.get(k,0))
            for x in job0["residual"]:
                bucket=rest[ctrl][x["state"],x["size"],x["lead"]]
                bucket.update(count=x["count"],ticks=x["ticks"])
                bucket["longest"]=max(bucket["longest"],x["longest"])
            pairs=dst["paired"]=[]
            for pair in SCORE["paired"]["pairs"]:
                c,d=pair["ids"]
                diff=job0["samples"][d]-job0["samples"][c] if matched else 0
                need(not matched or diff==pair["difference"]["charged"],"observed pair gap")
                pairs.append(diff)
            saved["paired_gain"]=median(pairs)
        turns.append(item)
    metrics=dict(requests=len(turns),jobs=len(results),physical_pairs=6,clock_hz=HZ,
                 prompts=sum(row["prompt"] for row in turns),generated=sum(row["generated"] for row in turns),
                 caps=sum(row["reason"]=="cap" for row in turns))
    need((metrics["prompts"],metrics["generated"],metrics["caps"])==(1830,1273,1),"Broad64")
    def ms(value):return value*MS/len(turns)
    controls={}
    headline={}
    for ctrl in R.CONTROL:
        subset=[(t["id"],t[ctrl]) for t in turns]
        matched=sum(x["matched"] for _,x in subset)
        def gain(tag,r):
            return r["saved"][tag] if tag in r["saved"] else r["prior"][tag]
        def compare(label,prior):
            return R.score_group([(key,gain(label,x)-gain(prior,x)) for key,x in subset])
        prior_group=HGS["controls"][ctrl]
        # Reconstruct paid occupancy from .158 and its own recorded prefix deltas.
        old=Counter()
        for key,x in subset:old.update(PRIOR[ctrl,x["prefix"]]["d_carry"]["counts"])
        paid={k:prior_group["d_carry"][k+"_ms"]-ms(old[k+"_delta"]) for k in S.OCC}
        stats=controls[ctrl]=dict(matched=matched,unmatched=len(turns)-matched,
                                  six_group=sum(by_job[ctrl,t["prefix"]]["coverage"]["d"]["groups"]==6
                                                for _,t in subset),paired=compare("paired_gain","paid"))
        stats["paired"]["replicate_ms"]=[ms(sum(t["paired"][i] for _,t in subset)) for i in range(6)]
        variants=stats["variants"]={}
        residual=stats["residual"]=[dict(state=k[0],size=k[1],lead=k[2],ms=ms(v["ticks"]),**v)
                                     for k,v in sorted(rest[ctrl].items(),key=lambda p:-p[1]["ticks"])]
        stats["hgs_fallback"]=total[ctrl,"best_site"]["fallback"]
        need(sum(x["ticks"] for x in residual)==total[ctrl,"by_size"]["join_ticks"],"residual exposure")
        for label in ("paid","c","d","common_c","common_d","best_site",*PROJECTIONS):
            ref=PROJECTIONS.get(label,"linked_d" if label.endswith("d") or label=="best_site" else "paid")
            v=variants[label]={k+"_ms":ms(sum(x[k]-gain(label,x) for _,x in subset))
                               for k in ("first","content","whole")}
            v.update(reference=ref,vs_paid=compare(label,"paid"),vs_prior=compare(label,ref),
                     vs_control=compare(label,"common_c" if label=="common_d" else "c"),
                     vs_fastest_hgs=compare(label,"p_direct"),vs_earlier=compare(label,"delta_d"))
            table=total[ctrl,label]
            for key in S.OCC:v[key+"_ms"]=paid[key]+ms(table[key+"_delta"])
            need(abs(v["first_ms"]-v["cpu_ms"]-v["cpu_free_ms"])<1e-6 and
                 abs(v["whole_ms"]-v["first_ms"]-prior_group["d_carry"]["whole_ms"]+
                     prior_group["d_carry"]["first_ms"])<1e-6,"reservation or decode drift")
            for k in ("hcg_debit","hcg_pack","hcg_m","hcg_work","hcg_tail","hcg_pi","hcg_gap","hcg_issue",
                      "hcg_return","five_pi","five_before","join_ticks","slab_saved","size_saved",
                      "other_price","local_sd"):
                v[k+"_ms"]=ms(table[k])
            for k in ("joined","slab_freed","size_freed","hcg_joint","hcg_five"):
                v[k]=table[k]
            if label!="paid":
                need(v["hcg_joint"]==19*matched and v["hcg_five"]==5*matched,"placement total")
            if label in PROJECTIONS:
                v.update(peak_ring=peak[ctrl,label]["peak"],peak_slots=peak[ctrl,label]["slots"])
                need(abs(prior_group[ref]["whole_ms"]-v["whole_ms"]-v["vs_prior"]["mean_ms"])<1e-6,
                     "prior comparison")
            key=ctrl+"_"+label+"_"
            for f in ("first_ms","whole_ms","join_ticks_ms","joined","hcg_joint","cpu_ms","rsp_ms"):
                metrics[key+f]=v[f]
            for f in ("vs_paid","vs_prior","vs_control","vs_fastest_hgs"):
                metrics[key+f+"_ms"]=v[f]["mean_ms"]
        stats["join_sensitivity"]={k:compare("middle",k) for k in ("drain","idle","by_slab","by_size")}
        for k,row in stats["join_sensitivity"].items():
            metrics[ctrl+"_"+k+"_cost_ms"]=row["mean_ms"]
        metrics[ctrl+"_matches"]=matched
        metrics[ctrl+"_paired_ms"]=stats["paired"]["mean_ms"]
        metrics[ctrl+"_hgs_fallback"]=stats["hgs_fallback"]
        need(abs(stats["join_sensitivity"]["drain"]["mean_ms"]-variants["drain"]["join_ticks_ms"])<1e-6,
             "unpriced overlap or changed surrounding work")
        headline[ctrl]={k:round(v["whole_ms"],6) for k,v in variants.items()}
    for arm in "cd":
        for name,keys in (("wide",range(10,28)),("five",FIVE),("tail",(28,))):
            samples=[r for row in SCORE["decomposition"] if not row["warmup"] and row["arm"]==arm
                     for r in row["pi"] if r["piece"] in keys]
            need(len(samples)==6*len(keys) and all(r["slack"]>0 and not r["tail"] for r in samples),
                 "observed late terminal")
            metrics[f"{arm}_{name}_min_slack"]=min(r["slack"] for r in samples)
            metrics[f"{arm}_{name}_max_pi"]=max(r["pi"] for r in samples)
    return dict(evidence="SIM-UNVALIDATED",rom_zhash=PIN,hz=HZ,metrics=metrics,headline=headline,
                physical_pairs=[p["ids"] for p in SCORE["paired"]["pairs"]],
                signature=[dict(slab=n,group=g,**v) for (n,g),v in BOOK.items()],
                projection=LAYOUT["projection"],schedules=results,turns=turns,controls=controls,
                sign="Positive means saved vs the named control. Turn clocks are Count, reporting units ms.",
                scope="One layer-zero gate on matching six-group prefixes only. Later decode unchanged.")


def evaluate(data,workers,check):
    global BOOK
    initialize(data)
    BOOK=signatures()
    need(workers in (1,2),"bounded worker count")
    jobs=[(j,ctrl,check) for j in data["jobs"] for ctrl in R.CONTROL
          if j["pool"]==ctrl.split("_")[0] and (ctrl,j["id"]) in PRIOR]
    need(len(jobs)==27,"job sample")
    if check=="probe":jobs=[item for item in jobs if item[0]["id"] in (98,105,395)]
    with get_context("fork").Pool(workers) as pool:
        results=pool.map(job,jobs,chunksize=1)
    return results if check else combine(results)


def main():
    from . import haidass_qkv_reuse as q, haidass_row_pair as r, haidass_pair_active as a
    from . import haidass_gate_sweep as g, haidass_consecutive_gate_price as pricing
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--check",choices=("probe","coverage"))
    opts=parser.parse_args()
    panels=Path(__file__).resolve().parents[3]/q.ROOT
    def read(name):return json.loads((panels/name).read_text())
    score=read(ROOT+"consecutive/physical/score.json")
    observed=observations(score,json.load(sys.stdin),pricing)
    route,data=q.prepare_data(panels)
    data.update(qkv_source=Path(q.__file__).read_text(),hrp_source=Path(r.__file__).read_text(),
                active_source=Path(a.__file__).read_text(),hqr_jobs=read("reuse/replay/schedules.json"),
                hrp_score=read("row-pair/score.json"),prior=read("row-pair/replay/score.json"),
                hra=read("row-pair/active/score.json"),sweep_source=Path(g.__file__).read_text(),
                bound=read("row-pair/active/replay/score.json"),layout=read(ROOT+"guest/layout.json"),
                hgs=read(ROOT+"physical/score.json"),hgs_calendar=read(ROOT+"replay/score.json"),
                hcmap=read(ROOT+"consecutive/guest/layout.json"),hcscore=score,observed=observed)
    output=route.remote(data,opts.workers,opts.check,entry=Path(__file__))
    if opts.check:print(json.dumps(output));return
    dest=panels/ROOT/"consecutive/replay"
    dest.mkdir(exist_ok=True)
    (dest/"score.json").write_text(json.dumps(output,indent=2)+"\n")
    print(output["headline"])


if __name__=="__main__":main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.180
