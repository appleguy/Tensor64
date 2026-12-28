"""Joint HRA PI and SP repricing inside the existing paid HRP prefix graph."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil
from multiprocessing import get_context
from pathlib import Path
from types import ModuleType, SimpleNamespace
import argparse
import json
import sys

HZ=46_875_000
MS=1000/HZ
PIN="073f631c82c3369c3fbf3747cc7cce78a9c6e62e82b33554d1a970a698fbc0da"
# Each policy is run against its own paid .124 c or d graph.
MODES={"c":("direct","group","switch","rebuild"),
       "d":("down","wide","direct","group","length","carry","serial"),
       "p":("direct","group","length","carry","serial")}
BASE={"c":"gates_c","d":"gates_d","p":"delta_d"}
# "direct" requires the one observed layer, slab, group, original cart and
# exact neighbor destination. The ROM proxy only preserved the page phase.


def need(ok,why):
    if not ok:raise ValueError(why)


def quote(score):
    need(score["evidence"]=="MEASURED-PHYS" and score["rom_zhash"]==PIN and score["hz"]==HZ
         and score["metrics"]["pi_clear_first"]==28 and not score["metrics"]["max_tail"],
         "expected both physical sites to have observed PI clear inside the first command")
    rates=[]
    for site in score["sites"]:
        item={}
        for arm in "CD":
            m=site["arms"][arm]["median"]
            # Independent medians on cumulative stamps preserve the launch,
            # actual PI and CPU return boundaries of the whole bracket.
            issue,done,wall=(ceil(m[x]) for x in ("issue","pi","wall"))
            need(0<issue<done<wall,"timing order")
            item[arm]=dict(launch=issue,wire=done-issue,run=wall-issue,wall=wall,
                           wait=m["wait"],setup=m["setup"],work=m["work"],tail=m["tail"])
        item["active_debit"]=ceil(site["paired"]["Dd"]["median"]["wall"])
        rates.append(item)
    return rates


def classify(x,sites):
    """Keep supported joint starts separate from length or location transfers."""
    if x["pack"] or x["age"] or x["lead"]!=79:return None
    for i,s in enumerate(sites):
        if x["size"]!=s["pi_bytes"]:continue
        if x["group"]!=2:return i,"length"
        exact=(x["weight"]=="l00.gate_up.weight" and x["index"]==s["slab"]
               and x["base"]==s["dram"] and x["out"]==s["out"] and
               x["cart"]==s["original"] and x["dest"]==s["dest"])
        return i,"direct" if exact else "group"
    return None


def eligible(mode,match):
    if not match:return False
    i,level=match
    if mode in ("down","wide"):return level=="direct" and i==int(mode=="wide")
    if mode in ("direct","switch","rebuild"):return level=="direct"
    if mode=="group":return level in ("group","direct")
    return mode in ("length","carry","serial")


def load_module(name,source):
    key="codesign.event_sim."+name
    lib=sys.modules[key]=ModuleType(key)
    lib.__package__="codesign.event_sim"
    exec(compile(source,"<"+name+">","exec"),vars(lib))
    return lib


def initialize(data):
    global R,H,M,RATES,SITES,EXTRA,PREP,PRIOR
    R=load_module("haidass_row_pair",data["hrp_source"])
    R.bootstrap(data)
    H,M=R.H,R.M
    RATES=quote(data["hra"])
    SITES=data["hra"]["maps"]
    EXTRA=max(p["active_debit"] for p in RATES)
    PREP={arm:ceil(d["median"]["reformat"]) for arm,d in data["hrp_score"]["arms"].items()}
    PRIOR=data["prior"]


def activities(pool,assigned,marks):
    src=H.srcs[pool]
    layout=H.S.MAP[pool]
    anchor=layout["row_addresses"][0]["address"]
    occupied={}
    pi=None
    for s in sorted(marks.values(),key=lambda w:(w.start,"pi" not in w.resources)):
        if "pi" in s.resources and s.end>s.start:pi=s
        if s.name not in assigned or pi is None or pi.end<=s.start:continue
        follower,matrix,g,index,key,prep=assigned[s.name]
        old=key.removesuffix(".pi")+".rsp"
        item=H.R.B.MAP[pool][old]
        out=item["rows"][0]["out"]-anchor
        wire=pi.name
        need(pi.resources==("pi",) and pi.dependencies and ".launch." in pi.dependencies[0],"PI type")
        x=H.R.pi_extent(src,wire,marks)
        occ=dict(weight=matrix,group=g,index=index,base=item["base"],out=out,pack=bool(prep),
                 wire=wire,launch=pi.dependencies[0],age=s.start-pi.start,lead=s.start-x["launch"],
                 size=x.get("size",0),cart=x.get("cart"),dest=x.get("dest"),left=pi.end-s.start,
                 peer=follower)
        if occ["dest"] is not None:
            need(item["base"]+57792<=occ["dest"] or occ["dest"]+occ["size"]<=item["base"],"live input")
        occ["match"]=classify(occ,SITES)
        occupied[s.name]=occ
    return occupied


def baseline(j,ctrl,lower,base,arm):
    """Re-use .124 execution and its exact setup, placement and price controls."""
    name=BASE[arm]
    ref={}
    def watch(work,capacities,*,issue_ticks):
        graph=M.schedule_tasks(work,capacities,issue_ticks=issue_ticks)
        ref.update(tasks=work,marks={s.name:s for s in graph.spans})
        return graph
    saved=R.M
    R.M=SimpleNamespace(**dict(vars(M),schedule_tasks=watch))
    try:ref["old"]=R.replay(j,lower,base,name,ctrl)
    finally:R.M=saved
    _,assigned,empty=R.transform(j,lower,base,name)
    marks=ref["marks"]
    need(all(t.name in marks for t in ref["tasks"]),"unnamed retry")
    active=activities(j["pool"],assigned,marks)
    need(len(active)==ref["old"]["costs"]["carry"],"missing endpoints")
    ref.update(active=active,assigned=assigned,empty=empty,
               costs={k:v.end-v.start for k,v in marks.items()})
    return ref


def swap_charge(restore_both,pack,group_price):
    """g2's old 4096 B interval intersects the new 8448 B panel. g3 survives."""
    d0,d1=4990320,4990320+8448
    conflicts=[]
    for group in range(6):
        a=4981872+((group-1)%6)*13312
        if a<d1 and a+4096>d0:conflicts.append(group)
    need(conflicts==[2],"different live panel overlap")
    return pack["d"],pack["c"] if restore_both else group_price


def split_end(plan,ends):
    """Only c restoration is CPU-only. HRP d conversion launches the RSP."""
    if not ends:return plan
    spans=[]
    for s in plan.spans:
        if s.name not in ends:
            spans.append(s)
            continue
        end=s.end-ends[s.name]
        need(s.start<end<s.end,"restore interval")
        run=replace(s,name="finished@"+s.name,end=end)
        spans.extend((run,replace(s,start=end,dependencies=(run.name,),resources=("cpu",),wait_ticks=0)))
    busy=dict(plan.resource_busy_ticks)
    busy["rsp"]-=sum(ends.values())
    util=dict(plan.resource_utilization)
    util["rsp"]=busy["rsp"]/plan.makespan_ticks
    return replace(plan,spans=tuple(spans),resource_busy_ticks=busy,resource_utilization=util)


def actions(mode,arm,ref,active):
    """Substitute a joint once. Keep all other bytes and all release edges."""
    old=ref["marks"]
    cost=ref["costs"]
    charges=Counter()
    selected={}
    replacements={}
    joins={}
    restore={}
    transition=mode in ("switch","rebuild")
    for name,site in active.items():
        match=site["match"]
        if not eligible(mode,match):
            if mode=="serial":
                joins[name]=site["left"]
                charges["joined"]+=1
                charges["join_ticks"]+=site["left"]
            elif mode=="carry" and not site["pack"]:
                replacements[name]=cost[name]+EXTRA
                charges["unknown_busy"]+=1
                charges["extra_ticks"]+=EXTRA
            continue
        idx,scope=match
        measured=RATES[idx]["C" if arm=="c" and not transition else "D"]
        start,wire=site["launch"],site["wire"]
        need(not site["pack"] and not site["age"] and cost[start]==79 and
             start not in replacements and wire not in replacements,"repeated trigger")
        selected[name]=(site,measured)
        replacements[start]=measured["launch"]
        replacements[wire]=measured["wire"]
        replacements[name]=measured["run"]
        charges[scope]+=1
        charges["site"+str(idx)]+=1
        charges["observations"]+=1
        charges["old_joint"]+=cost[start]+cost[name]
        charges["new_joint"]+=measured["wall"]
        charges["old_pi"]+=cost[start]+cost[wire]
        charges["new_pi"]+=measured["launch"]+measured["wire"]
        charges["setup"]+=measured["setup"]
        charges["wait"]+=measured["wait"]
        charges["tail"]+=measured["tail"]
        if transition:
            previous=name.replace("g2@","g0@")
            need(arm=="c" and scope=="direct" and old[previous].end==old[start].start,
                 "panel not ready")
            make,refresh=swap_charge(mode=="rebuild",PREP,max(H.PRICES["conversion"].values()))
            need(previous not in replacements,"overlapping conversion")
            # Convert after g0+1 on this slab, immediately before the launch.
            # Restore the old c layout after the final d return, before release.
            # Retain the combined CPU and RSP reservation through HRP d's
            # setup and completion loop. Only c's restoration uses CPU alone.
            replacements[previous]=cost[previous]+make
            replacements[name]+=refresh
            restore[name]=refresh
            charges["make_d"]+=make
            charges["restore_c"]+=refresh
    return replacements,joins,restore,selected,charges


def launch_states(marks,commands):
    busy={}
    cursor=0
    for s in sorted(marks.values(),key=lambda x:(x.start,"pi" not in x.resources)):
        if "pi" in s.resources:cursor=max(cursor,s.end)
        if s.name in commands:busy[s.name]=cursor>s.start
    return busy


def schedule(j,ctrl,lower,arm,ref,mode,active,*,binding=None):
    if binding is None:
        prices,joins,restore,selected,c=actions(mode,arm,ref,active)
        prefixes=dict(joins)
        if arm=="c":
            for name,details in ref["assigned"].items():
                if details[3]==0:
                    prefixes[name]=R.READOUT["c"]["charged"]-R.READOUT["c"]["wall"]
    else:
        prices,joins,restore,selected,c,prefixes=binding(mode,arm,ref,active)
    tasks=[replace(t,ticks=0) if t.name in prices else t for t in ref["tasks"]]
    commands=lower[2]
    old_live=ref["old_live"]
    credit=H.PRICES["discount"]
    end=0
    def issue(t,now):
        nonlocal end
        name=t.name
        ticks=prices.get(name,ref["costs"][name])+joins.get(name,0)
        if "pi" in t.resources:end=now+ticks
        if name in commands and name not in ref["assigned"] and name not in ref["empty"]:
            old,g,key=commands[name]
            if (end>now)!=old_live[name] and H.R.BOOK[j["pool"]][old][0]=="w":
                op=H.srcs[j["pool"]]["body"][key]["weight"]
                need(not (g==1 and (old==H.A.CMD or (ctrl=="held_hqr" and op=="l00.qkv.weight"))),
                     "changed QKV witness")
                member="d" if op.endswith(".gate_up.weight") or (op.endswith(".qkv.weight")
                         and ctrl!="held_hqr") else "c"
                difference=credit[member.upper() if old_live[name] else member]-credit[
                    member.upper() if end>now else member]
                ticks+=difference
                c["other_price"]+=difference
        return ticks
    graph=M.schedule_tasks(tasks,M.RESOURCES,issue_ticks=issue)
    current={s.name:s for s in graph.spans}
    # Only rerun when a previously priced trigger no longer belongs to the
    # intended pair. Freeze the physical launch lead solely for re-identifying
    # the same logical wire after its 79 Count predecessor has been replaced.
    seen=activities(j["pool"],ref["assigned"],current)
    for name,(x,rate) in selected.items():
        new=seen.get(name)
        if new and new["wire"]==x["wire"] and new["lead"]==rate["launch"]:
            new.update(lead=x["lead"],left=x["left"])
            new["match"]=classify(new,SITES)
    need(all(k in seen for k in selected),"lost matched active launch")
    def signature(data):
        return {name:(e["wire"],e["match"],e["age"],e["lead"],e["left"])
                for name,e in data.items() if binding is not None or eligible(mode,e["match"]) or mode in ("serial","carry")}
    if signature(seen)!=signature(active):return None,seen
    for name,(x,rate) in selected.items():
        start,wire,launch=current[name],current[x["wire"]],current[x["launch"]]
        need(launch.end==wire.start==start.start and
             wire.end-launch.start==rate["wire"]+rate["launch"] and
             start.end-launch.start-restore.get(name,0)==rate["wall"] and
             wire.end<start.end-restore.get(name,0),"joint unresolved")
        if name in restore:
            prev=current[name.replace("g2@","g0@")]
            need(prev.end==launch.start,"switch lost its preparatory edge")
    for name,left in joins.items():
        need(current[name].start+left==current[seen[name]["wire"]].end,"PI join")
    plan=split_end(R.split_reservations(graph,prefixes),restore)
    c["busy"]=len(seen)
    c["busy_pack"]=sum(int(e["pack"]) for e in seen.values())
    c["joint_delta"]=c["new_joint"]-c["old_joint"]
    c["pi_delta"]=c["new_pi"]-c["old_pi"]
    return (plan,c),seen


def calendar(j,ctrl,lower,arm,ref,mode,*,binding=None):
    source=H.srcs[j["pool"]]
    active=ref["active"]
    for _ in range(4):
        solved,active=schedule(j,ctrl,lower,arm,ref,mode,active,binding=binding)
        if solved:break
    need(solved is not None,"nonstationary pricing")
    plan,c=solved
    prior=ref["old"]["costs"]
    _,starts,cmds,meta=lower
    marks={s.name:s for s in plan.spans}
    for name,(peer,matrix,g,index,key,prep) in ref["assigned"].items():
        need(marks[key].end<=marks[name].start and marks[name].end==marks[peer].end and
             marks[name].end<=marks[source["body"][key]["reader"]].end,"ring or return order")
    if binding is not None:
        binding.validate(j,ref,plan,marks,c)
    need(("sample" in marks)==j["final"] and
         sum(s.endswith(".CanonAppend") for s in marks)==31,"head or attention coverage")
    if j["final"]:
        need(sum(marks[p["wire"]].end-marks[starts[p["wire"]]].start for p in meta["pieces"])
             ==j["stats"]["head_adjusted_ticks"],"head service")
    restored=H.r.restore_intervals(plan,starts)
    tx=source["transfers"] if j["final"] else source["body"]
    usage,ring,slots=M.live.account(restored,source["leases"],source["demand"],source["row"]["layout"],
                                   tx,source["fit"])
    need(ring<=524288 and slots<=H.p.POOLS[j["pool"]],"capacity")
    occ=H.S.disjoint(plan)
    ledger=H.R.B.LEDGER(plan,True)
    need(occ["overlap"]==ledger["pi_rsp_ticks"],"wire attribution")
    original=ref["paid"]
    need(usage["pi"]==original["pi_ticks"]+c["pi_delta"] and usage["sd"]==original["sd_ticks"],
         "different IO")
    new=usage["wall"]+original["setup_pad"]
    c["change"]=new-prior["wall_ticks"]
    c["cpu_change"]=usage["cpu"]+original["setup_pad"]-prior["cpu_ticks"]
    c["rsp_change"]=usage["rsp"]-prior["rsp_ticks"]
    c["idle_change"]=c["change"]-c["cpu_change"]
    c["overlap_change"]=occ["overlap"]-prior["pi_rsp_ticks"]
    c["blocked_change"]=ledger["pi_ready_rsp_ticks"]-prior["pi_ready_rsp_ticks"]
    c["wire_change"]=occ["wire_only"]-prior["wire_only_ticks"]
    c["sd_change"]=occ["sd_only"]-prior["sd_only_ticks"]
    need(c["cpu_change"]==sum(c[k] for k in ("joint_delta","join_ticks","make_d","restore_c",
         "other_price","extra_ticks")),"duplicate or missed clock")
    need(c["change"]==c["cpu_change"]+c["wire_change"]+c["sd_change"]+
         occ["none"]-prior["none_ticks"],"time partition")
    return dict(counts=c,ring=ring,slots=slots)


def run(j,ctrl,lower,base,arm,ref):
    ref.update(old_live=launch_states(ref["marks"],lower[2]),paid=base["stats"])
    result={mode:calendar(j,ctrl,lower,arm,ref,mode) for mode in MODES[arm]}
    return dict(previous=ref["old"]["costs"]["delta"],rows=result)


def job(pair):
    j,ctrl,check=pair
    lower=H.S.lower(*H.job_args(j)[:5],H.job_args(j)[6])
    base=R.observe(j,lower,ctrl)
    arms={}
    for arm in MODES:
        ref=baseline(j,ctrl,lower,base,arm)
        scratch=run(j,ctrl,lower,base,arm,ref)
        if check:arms[arm]={k:(v["counts"]["observations"],v["counts"]["change"]) for k,v in scratch["rows"].items()}
        else:arms[arm]=scratch
    return dict(id=j["id"],control=ctrl,arms=arms)


def evaluate(data,workers,check):
    need(1<=workers<=4,"worker count")
    initialize(data)
    jobs=[(j,c,check) for j in data["jobs"] if j["groups"]>=2 for c in R.CONTROL
          if j["pool"]==c.split("_")[0] and j["id"] in R.OLD]
    need(len(jobs)==27,"prefix set")
    if check:jobs=[v for v in jobs if v[0]["id"] in (98,239,395,536)]
    with get_context("fork").Pool(workers) as pool:
        answers=pool.map(job,jobs,chunksize=1)
    if check:return answers
    return combine(data,answers)


def combine(data,answers):
    refs={(r["control"],r["id"]):r["arms"] for r in answers}
    scores=defaultdict(Counter)
    records=[]
    sizes=defaultdict(Counter)
    metrics=dict(requests=len(PRIOR["turns"]),prefix_jobs=len(refs),hz=HZ,
                 issued_price0=RATES[0]["D"]["wall"],issued_price1=RATES[1]["D"]["wall"])
    need(len(refs)==27 and metrics["requests"]==64,"cohort")
    for prev in PRIOR["turns"]:
        record={k:prev[k] for k in ("id","prompt","generated","reason")}
        for ctrl in R.CONTROL:
            row=prev[ctrl]
            source=refs[ctrl,row["prefix"]]
            section=record[ctrl]={k:row[k] for k in ("prefix","jobs","first","content","whole")}
            changes=section["saved"]={}
            for arm,choices in MODES.items():
                src=source[arm]
                base=row["saved"][BASE[arm]]
                need(base==src["previous"],"changed paid control")
                changes[BASE[arm]]=base
                for scenario in choices:
                    key=arm+"_"+scenario
                    result=src["rows"][scenario]
                    c=result["counts"]
                    changes[key]=base-c["change"]
                    need(changes[key]<row["first"] and row["first"]<row["whole"],"head coverage")
                    scores[ctrl,key].update(c)
                    maximum=sizes[ctrl,key]
                    for f in ("ring","slots"):maximum[f]=max(maximum[f],result[f])
        records.append(record)
    metrics.update(caps=sum(r["reason"]=="cap" for r in records),prompt_rows=sum(r["prompt"] for r in records),
                   generated=sum(r["generated"] for r in records))
    need((metrics["prompt_rows"],metrics["generated"],metrics["caps"])==(1830,1273,1),"population")
    ms=lambda n:MS*n/len(records)
    summary={}
    headline={}
    for ctrl in R.CONTROL:
        old=PRIOR["controls"][ctrl]
        result=summary[ctrl]={}
        def gain(rec,key):
            return rec[ctrl]["saved"].get(key,0)
        def compare(key,reference):
            return R.score_group([(t["id"],gain(t,key)-gain(t,reference)) for t in records])
        for arm,scenarios in MODES.items():
            parent=BASE[arm]
            prior=old[parent]
            for scenario in scenarios:
                key=arm+"_"+scenario
                c=scores[ctrl,key]
                items={k+"_ms":ms(sum(t[ctrl][k]-gain(t,key) for t in records))
                       for k in ("first","content","whole")}
                need(abs(items["whole_ms"]-prior["whole_ms"]-ms(c["change"]))<1e-7 and
                     abs(items["whole_ms"]-items["first_ms"]-prior["later_ms"])<1e-7,
                     "first or decode cost")
                need(c["observations"]==c["direct"]+c["group"]+c["length"],"joint classification")
                if scenario=="direct":
                    need(c["direct"]==(0 if ctrl=="split_hpn" else 128),"unmatched active site")
                need(c["busy_pack"]==0 and c["busy"]==prior["carry"],"changed coverage")
                items.update(parent=parent,vs_paid=compare(key,"base"),vs_prior=compare(key,parent),
                             vs_best_prior=compare(key,"delta_d"),vs_measured_c=compare(key,"c_direct"),
                             vs_held_best=R.score_group([(t["id"],t["held_hpn"]["whole"]-
                              t["held_hpn"]["saved"]["delta_d"]-t[ctrl]["whole"]+gain(t,key))
                              for t in records]),max_ring=sizes[ctrl,key]["ring"],max_slots=sizes[ctrl,key]["slots"])
                if scenario=="group":
                    items["vs_group_c"]=compare(key,"c_group")
                for field in ("busy","direct","group","length","site0","site1","observations",
                              "unknown_busy","joined"):
                    items[field]=c[field]
                for field in ("join_ticks","extra_ticks","old_joint","new_joint","joint_delta","other_price",
                              "make_d","restore_c","tail","pi_delta","idle_change","setup","wait"):
                    items[field+"_ms"]=ms(c[field])
                items["remainder"]=c["busy"]-c["observations"]-c["unknown_busy"]-c["joined"]
                need(items["remainder"]>=0,"reused joint")
                for name,change in (("rsp","rsp_change"),("cpu","cpu_change"),("cpu_free","idle_change"),
                           ("pi_rsp","overlap_change"),("pi_ready_rsp","blocked_change"),
                           ("wire_only","wire_change"),("sd_only","sd_change")):
                    items[name+"_ms"]=prior[name+"_ms"]+ms(c[change])
                result[key]=items
                stem=ctrl+"_"+key+"_"
                for field in ("whole_ms","first_ms","observations","direct","join_ticks_ms","rsp_ms"):
                    metrics[stem+field]=items[field]
                for field in ("vs_paid","vs_prior","vs_best_prior","vs_measured_c"):
                    metrics[stem+field+"_ms"]=items[field]["mean_ms"]
                metrics[stem+"wins"]=items["vs_paid"]["wins"]
        headline[ctrl]={k:round(result[k]["whole_ms"],4) for k in (
            "c_direct","c_switch","c_rebuild","d_direct","d_group","d_carry","d_serial","p_carry")}
    return dict(evidence="SIM-UNVALIDATED",rom_zhash=PIN,hz=HZ,metrics=metrics,headline=headline,
                controls=summary,turns=records,rates=RATES,panels=PREP,extra_debit=EXTRA,
                policy="c and d use .124 gates_c and gates_d. p retains the .124 paired delta transfer.",
                sign="positive is faster. Subtract saved Count from first, content and whole.",
                scope="Joint active prices only. Prebuilt panels, 64 warm turns and their original decode.")


def main():
    from . import haidass_qkv_reuse as q, haidass_row_pair as r
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    panels=Path(__file__).resolve().parents[3]/q.ROOT
    route,data=q.prepare_data(panels)
    def read(name):return json.loads((panels/name).read_text())
    data.update(qkv_source=Path(q.__file__).read_text(),hrp_source=Path(r.__file__).read_text(),
                hqr_jobs=read("reuse/replay/schedules.json"),hrp_score=read("row-pair/score.json"),
                prior=read("row-pair/replay/score.json"),hra=read("row-pair/active/score.json"))
    answer=route.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print(answer)
        return
    output=panels/"row-pair/active/replay"
    output.mkdir(exist_ok=True)
    (output/"score.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer["headline"])


if __name__=="__main__":main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.136
