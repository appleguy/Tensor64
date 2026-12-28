"""Reprice HQR on the real, interleaved held .98 calendar.

Run from the Tensor64 checkout with -m codesign.event_sim.haidass_qkv_reuse.
Only CPU work runs on X570, through the existing in-memory Haidass route.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import importlib.util
import json
from math import ceil, floor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
import sys
from types import ModuleType, SimpleNamespace

PIN = "2743135e375d564e6a52e05265dc152035e73b97bbab8d27a893017b5baa068c"
END = "HQR,END,mode=image_c,cases=14,errors=0,restored=1"
ORDER = "CDCDDCCDDCCDDC"
HZ = 46_875_000
MS = 1000 / HZ
ROOT = ("codesign/l1-20261211/cycle-12b-20261212/specialists/image-c-sd-overlap-20261226/"
        "console-cycle-20261227/search/haidass/prefill/staged-20261228/panels")
MODES = ("anchor_C", "anchor_D", "service_C", "service_D", "qkv_C", "qkv_D")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def elapsed(later, earlier):
    duration = (later-earlier) % (1 << 32)
    require(duration < 1 << 31, "invalid forward interval")
    return duration


def decompose(case):
    """Reconcile full wall, keeping only CPU+SP service for unmatched PI neighbors."""
    origin = case["full0"]
    def at(tick):
        return elapsed(tick,origin)
    full = at(case["full1"])
    pack = at(case["pack0"])
    pack1 = at(case["pack1"])
    slabs = case["slabs"]
    require(len(slabs) == 7 and case["full"] == full and case["charged"] == full-pack,
            "matrix interval")
    require(pack1-pack == case["reformat"] and bool(pack1-pack) == (case["arm"] == "D"),
            "single pack")
    ingress = case["reads"]
    require(len(ingress)==2 and ingress[0]["wall0"] == origin and
            at(ingress[0]["pi1"]) < at(ingress[1]["wall0"]) < at(ingress[1]["pi1"]) < pack,
            "ingress overlap")
    head = at(slabs[0]["stamp"]["wall0"])
    require(head >= pack1 and case["wall"] == full-head, "matrix head")
    work = []
    prior = head
    for index,entry in enumerate(slabs):
        s = entry["stamp"]
        require(entry["slab"] == index and entry["active"] == int(index<6), "slab order")
        a,setup,sp,done,pi,stop = (at(s[k]) for k in
                    ("wall0","setup0","sp0","sp1","pi1","wall1"))
        require(prior<=a<setup<sp<done<=stop and a<=pi<=stop, "invalid command")
        wait = max(0,pi-done)
        service = stop-setup-wait
        work.append(dict(index=index, gap=a-prior, issue=setup-a, setup_to_sp=sp-setup,
                         sp=done-sp, finish=stop-max(done,pi), tail=wait, service=service,
                         pi=pi-a if index<6 else 0))
        prior = stop
    require(prior == full and sum(x["service"]+x["issue"]+x["gap"]+x["tail"] for x in work)
            +head == full, "duplicate charge")
    return dict(full=full,ingress=pack,reformat=pack1-pack,transition=head-pack1,
                preparation=head-pack,charged=full-pack,wall=full-head,
                tail=sum(x["tail"] for x in work), gaps=sum(x["gap"] for x in work),
                issue=sum(x["issue"] for x in work), command=sum(x["service"] for x in work),
                slabs=work)


def quote(score):
    require(score["evidence"]=="MEASURED-PHYS" and score["target"]=="haidass-qkv-reuse"
            and score["terminal"]==END and score["rom_zhash"]==PIN, "unsupported HQR receipt")
    rows=sorted([row for a in "CD" for row in score["details"][a]["cases"]],key=lambda z:z["id"])
    require(len(rows)==14 and all(r["id"]==i and r["arm"]==ORDER[i] and
            bool(r["warmup"])==(i<2) for i,r in enumerate(rows)), "counterbalance")
    parts=[decompose(r) for r in rows]
    pairs=[(i,i+1) if ORDER[i]=="C" else (i+1,i) for i in range(2,14,2)]
    anchors,services={},{}
    for arm in "CD":
        ids=[i for i in range(2,14) if ORDER[i]==arm]
        require(len(ids)==6, "retained pairs")
        def edge(k):
            return ceil(median(elapsed(rows[i]["slabs"][0]["stamp"][k],rows[i]["pack0"])
                               for i in ids))
        z=anchors[arm]={k:edge(k) for k in ("wall0","setup0","setup1","sp0","issued","pi1","sp1","wall1")}
        require(0<z["wall0"]<z["setup0"]<z["sp0"]<z["pi1"]<z["sp1"]<=z["wall1"],
                "first measured joint PI does not fit SP reservation")
        services[arm]=[ceil(median(parts[i]["slabs"][j]["service"] for i in ids)) for j in range(7)]
    require(all(parts[i]["slabs"][0]["tail"]==0 for i in range(2,14)), "unpriced first PI tail")
    # Pool the identical tail, rather than attributing noise to activation layout.
    shared_tail=ceil(median(z["slabs"][6]["service"] for z in parts[2:]))
    per_slab=[floor(median(parts[i]["slabs"][j]["service"]-parts[k]["slabs"][j]["service"]
                           for i,k in pairs)) for j in range(6)]
    surcharge=ceil(median(parts[k]["preparation"]-parts[i]["preparation"] for i,k in pairs))
    paired={f:[parts[i][f]-parts[k][f] for i,k in pairs] for f in
            ("ingress","preparation","wall","charged","full","command","issue","tail","gaps")}
    return dict(anchors=anchors, service=services, pooled_tail=shared_tail,
                qkv_pack=surcharge, qkv_saving=per_slab, paired=paired,
                paired_median={k:median(v) for k,v in paired.items()},
                physical_counts={a:{k:median(parts[i][k] for i in range(2,14) if ORDER[i]==a)
                                    for k in paired} for a in "CD"})


def prepare_data(root):
    old = root/"replay/calendar_hpn.py"
    spec = importlib.util.spec_from_file_location("hpn",old)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def read(name):
        return json.loads((root/name).read_text())
    receipt=read("reuse/score.json")
    prices=quote(receipt)
    data=mod.source()
    data.update(rates=prices, source_calendar=old.read_text(), previous_turns=read("replay/turns.json"),
                previous_jobs=read("replay/schedules.json"), previous_means=read("replay/score.json"),
                mapping=read("reuse/guest/layout.json")["held"])
    return mod.r, data


def setup(data):
    global H, RAW, CAL, MAP
    CAL=data["rates"]
    name="codesign.event_sim.calendar_hpn"
    H=sys.modules[name]=ModuleType(name)
    H.__package__="codesign.event_sim"
    exec(compile(data.pop("source_calendar"),"<calendar_hpn>","exec"),vars(H))
    H.setup(data)
    H.GEOM={"held":H.geometry("held",data["producer"])}
    H.PRICES=H.timings(data["hpn"])
    RAW=SimpleNamespace(prepare=H.prepare,calendar=H.calendar,sim=H.m,anchors=H.PRICES["endpoints"])
    MAP={}
    for old, (tag,_,exit_matrix,_) in H.R.BOOK["held"].items():
        item=H.R.B.MAP["held"][old]
        if not item["weight"].endswith(".qkv.weight"):
            continue
        number=H.srcs["held"]["body"][item["name"]]["source_offset"]//57792
        require((tag,exit_matrix)==(("m",True) if number==6 else ("w",False)), "QKV order")
        MAP[old]=(item["weight"],number)
        if item["weight"]=="l00.qkv.weight":
            p=data["mapping"][number]
            require((item["base"],item["cart"],item["rows"][0]["out"]-7488240+4287024)==
                    (p["base"],p["cart"],p["output"]), "different held operand")
            require([list(x) for x in item["pi"]]==p["pieces"], "PI cuts")
    require(len(MAP)==31*7, "matrix count")


def affected(scope, matrix, group):
    return scope=="qkv" or (scope=="service" and group==1 and matrix=="l00.qkv.weight")


def reprice(job, lower, mode):
    scope, arm = mode.split("_")
    base = "C" if mode=="anchor_C" else "selective"
    # Reuse the .98 scheduling decisions. Its calibrated joint launch,
    # CPU preparation and PI release are all relative to pack0.
    H.PRICES["endpoints"] = dict(C=CAL["anchors"]["C"],D=CAL["anchors"][arm])
    adjusted = Counter()
    witness = []

    def prepare(pool,j,kind,tasks,commands):
        work, variants, charges, first = RAW.prepare(pool,j,kind,tasks,commands)
        if scope=="anchor":
            return work,variants,charges,first
        # All non-QKV work retains the .98 selective path in these comparisons.
        for name,(old,g,_) in commands.items():
            if old in MAP and name in variants and affected(scope,MAP[old][0],g):
                variants[name]=arm
        remove=set()
        change={}
        for name,charge in list(charges.items()):
            command,matrix,g,panel,_,exact=charge
            if not matrix.endswith(".qkv.weight") or not affected(scope,matrix,g):
                continue
            if exact:
                charges[name]=(command,matrix,g,panel,arm=="D",True)
            elif arm=="C":
                # Remove the CPU reservation and its issue edge. Preserve
                # every other dependency, including the original finish.
                remove.add(name)
                del charges[name]
            else:
                change[name]=CAL["qkv_pack"]
        work=[replace(t,ticks=change.get(t.name,t.ticks),
                      depends_on=tuple(v for v in t.depends_on if v not in remove))
              if t.name in change or any(v in remove for v in t.depends_on)
              else t for t in work if t.name not in remove]
        return work,variants,charges,first

    def calendar(pool,tasks,commands,variants):
        def schedule(work,capacities,*,issue_ticks):
            pi_end=0
            hot=None
            def issue(task,now):
                nonlocal pi_end,hot
                old_cost=issue_ticks(task,now)
                if "pi" in task.resources:
                    hot=task.name
                    pi_end=now+old_cost
                if task.name not in commands:
                    return old_cost
                old,g,_=commands[task.name]
                if old not in MAP:
                    return old_cost
                matrix,index=MAP[old]
                matched=(matrix=="l00.qkv.weight" and g==1)
                new_cost=old_cost
                live=pi_end>now
                if matched and index==0:
                    # HPN scheduler already replaced the entire joint interval.
                    adjusted["exact"]+=1
                elif matched and scope!="anchor":
                    if index==6:
                        new_cost=CAL["pooled_tail"]+H.R.RESTORE
                        adjusted["borrowed_M"]+=1
                    else:
                        new_cost=CAL["service"][arm][index]
                        adjusted["borrowed_W"]+=1
                    adjusted["neighbor_busy"]+=int(live)
                elif scope=="qkv" and index<6 and arm=="D":
                    # Rebase each D on the identical C bill at *this* PI state.
                    # Replace its older discount. Do not stack savings.
                    c,d=("C","D") if live else ("c","d")
                    discount=H.PRICES["discount"]
                    new_cost=old_cost+discount[d]-discount[c]-CAL["qkv_saving"][index]
                    adjusted["transferred_W"]+=1
                    adjusted["transferred_busy"]+=int(live)
                    adjusted["transferred_saved_ticks"]+=CAL["qkv_saving"][index]
                if matched:
                    witness.append(dict(slab=index,command=task.name,wire=hot if live else None,
                                        start=now,end=now+new_cost,pi_left=max(0,pi_end-now),
                                        ticks=new_cost,restore=H.R.RESTORE if index==6 else 0))
                require(new_cost>0,"negative price")
                adjusted["command_adjustment_ticks"]+=new_cost-old_cost
                return new_cost
            return RAW.sim.schedule_tasks(work,capacities,issue_ticks=issue)

        # Only the in-memory .98 module instance sees the hook, only inside
        # its calendar. The shared scheduling library remains unchanged.
        H.m=SimpleNamespace(RESOURCES=RAW.sim.RESOURCES,schedule_tasks=schedule)
        try:
            plan,stats,seen=RAW.calendar(pool,tasks,commands,variants)
        finally:
            H.m=RAW.sim
        stats["command_ticks"]+=adjusted["command_adjustment_ticks"]
        # The old per-step discount counter describes the pre-hook bill.
        stats.pop("transfer_discount_ticks",None)
        if witness:
            spans={s.name:s for s in plan.spans}
            for w in witness:
                pi=H.R.pi_extent(H.srcs[pool],w.pop("wire"),spans)
                w["neighbor"]=pi
                if not w["slab"]:
                    require((pi["cart"],pi["dest"],pi["size"])==(5729280,7078512,37888)
                            and pi["start"]==w["start"],"first joint mismatch")
        return plan,stats,seen

    H.prepare,H.calendar=prepare,calendar
    try:
        answer=H.reprice(job,base,lower)
    finally:
        H.prepare,H.calendar=RAW.prepare,RAW.calendar
        H.PRICES["endpoints"]=RAW.anchors
    supported=int(job["groups"]>1)
    require(len(witness)==7*supported and adjusted["exact"]==supported,"anchor count")
    if scope!="anchor":
        require(adjusted["borrowed_W"]==5*supported and adjusted["borrowed_M"]==supported,
                "tail coverage")
    if mode=="qkv_D":
        require(adjusted["transferred_W"]==6*(31*job["groups"]-supported),"QKV coverage")
    n=answer["stats"]
    count=61*job["groups"]
    if mode=="anchor_C":
        count=0
    elif mode=="service_C":
        count-=supported
    elif mode=="qkv_C":
        count=30*job["groups"]
    require(n["panels"]==count and n["panel_read"]==n["panel_write"]==count*4096,
            "pack multiplicity")
    n.update(adjusted)
    return dict(stats=n,commands=witness,ring=answer["ring"],slots=answer["slots"])


def job(pair):
    j,ref=pair
    pool,first,width,groups,final,_,last=H.job_args(j)
    require(pool=="held" and (groups<2 or first+width-1<=26),"placement")
    lower=H.S.lower(pool,first,width,groups,final,last) if groups else None
    result=dict(id=j["id"],first=first,width=width,groups=groups,final=final)
    for path in ("C","selective"):
        baseline=ref[path]
        if groups:
            verify=H.reprice(j,path,lower)
            require(verify["stats"]==baseline["stats"] and verify["ring"]==baseline["ring"]
                    and verify["slots"]==baseline["slots"],"changed .98 control")
        else:
            require(j["stats"]==baseline["stats"],"changed short control")
        result[path]=dict(stats=baseline["stats"],ring=baseline["ring"],slots=baseline["slots"])
    for mode in MODES:
        if not groups or (groups<2 and not mode.startswith("qkv")):
            result[mode]=result["C" if mode=="anchor_C" else "selective"]
        else:
            result[mode]=reprice(j,lower,mode)
    return result


def evaluate(data,workers,check):
    setup(data)
    old={q["id"]:q for q in data["previous_jobs"] if q["pool"]=="held"}
    jobs=[(row,old[row["id"]]) for row in data["jobs"] if row["id"] in old]
    require(len(jobs)==38 and 0<workers<=4,"held jobs or worker count")
    if check:
        jobs=[(j,b) for j,b in jobs if j["id"] in (98,228,230,233)]
    with get_context("fork").Pool(workers) as pool:
        schedule=pool.map(job,jobs,chunksize=1)
    if check:
        return [(r["id"],r["qkv_D"]["stats"].get("panels",0),r["qkv_C"]["stats"].get("panels",0))
                for r in schedule]
    return combine(data,schedule)


def grouped(pairs):
    """Paired gains in milliseconds. Zero is an explicit tie."""
    return dict(n=len(pairs),wins=sum(d>0 for _,d in pairs),losses=sum(d<0 for _,d in pairs),
                ties=sum(d==0 for _,d in pairs),mean_ms=mean(d for _,d in pairs)*MS,
                minimum_ms=min(d for _,d in pairs)*MS,maximum_ms=max(d for _,d in pairs)*MS,
                worst=min(pairs,key=lambda z:z[1])[0],best=max(pairs,key=lambda z:z[1])[0])


def combine(data,schedule):
    index={r["id"]:r for r in schedule}
    prior=data["previous_turns"]
    arms=("C","selective")+MODES
    totals={arm:Counter() for arm in arms}
    turns=[]
    for row in prior:
        output={k:row[k] for k in ("id","prompt","generated","reason","widths")}
        turns.append(output)
        old=row["held"]
        active=[index[i] for i in old["jobs"]]
        output.update(jobs=old["jobs"],prefix_groups=max(j["groups"] for j in active),
                      groups=sum(j["groups"] for j in active))
        require(sum(j["groups"]>=2 for j in active)==1,"non-unique measured group")
        for mode in arms:
            value=Counter()
            for record in active:
                value.update(record[mode]["stats"])
            if mode in old:
                require(old[mode]["first"]==value["wall_ticks"],"old first mismatch")
            else:
                require(value["exact"]==1,"anchor multiplicity")
            require(value["rows"]==row["prompt"] and value["heads"]==1 and
                    value["attention_pairs"]==30*row["prompt"]*(row["prompt"]+1)//2+row["prompt"],
                    "changed attention coverage")
            require(value["cpu_ticks"]+value["wire_only_ticks"]+value["sd_only_ticks"]+
                    value["none_ticks"]==value["wall_ticks"],"occupancy")
            require(value["panels"]*4096==value["panel_write"]==value["panel_read"],"panel bytes")
            delta=old["selective"]["first"]-value["wall_ticks"]
            output[mode]={k:old["selective"][k]-delta for k in ("first","content","whole")}
            output[mode].update(vs_98_selective=delta,vs_98_C=old["C"]["first"]-value["wall_ticks"],
                                idle=value["wall_ticks"]-value["cpu_ticks"],panels=value["panels"])
            totals[mode].update(value)
        for scope in ("anchor","service","qkv"):
            output[scope+"_saved"]=output[scope+"_C"]["whole"]-output[scope+"_D"]["whole"]
    require(len(turns)==len({v["id"] for v in turns})==64 and
            sum(v["prompt"] for v in turns)==1830 and sum(v["generated"] for v in turns)==1273,
            "cohort mismatch")
    stats={}
    base=totals["selective"]
    labels={"anchor":"Only replace HPN group 1 slab 0, on each arm's .98 policy",
            "service":"One held group 1 matrix, with five carried neighboring reads and shared tail",
            "qkv":"Transfer paired service changes to all other QKV uses, retaining their original PI schedule"}
    metrics=dict(requests=64,retained_pairs=6,exact_joints=64,qkv_matrices=31*base["groups"],
                 prompt_rows=1830,generated=1273,caps=sum(t["reason"]=="cap" for t in turns),
                 service_groups=64,held_schedules=len(schedule),physical_saved=CAL["paired_median"]["full"])
    for arm in arms:
        t=totals[arm]
        require(all(t[k]==base[k] for k in ("SP_bytes","pi_bytes","sd_bytes","head_bytes","commands",
                    "groups","launches","rows","attention_pairs","setup_pad")),"changed bytes or work")
        require(t["groups"]==451 and t["commands"]==449647,"changed group count")
        v=stats[arm]={k+"_ms":mean(row[arm][k] for row in turns)*MS for k in ("first","content","whole")}
        v.update(later_ms=v["whole_ms"]-v["first_ms"],
                 short_ms=mean(row[arm]["whole"] for row in turns if row["generated"]<=16)*MS,
                 cold_ms=v["whole_ms"]+data["prior_summary"]["pools"]["held"]["mean"]["cold_start_ms"],
                 ring=max(j[arm]["ring"] for j in schedule),slots=max(j[arm]["slots"] for j in schedule))
        for k in ("rsp","cpu","cpu_only","prepare","command","pi","sd","pi_rsp","pi_ready_rsp",
                  "pi_ready_other","slot_stall","dispatch","wire_only","sd_only","none"):
            v[k+"_ms"]=t[k+"_ticks"]*MS/64
        v["idle_ms"]=v["first_ms"]-v["cpu_ms"]
        v["extra_idle_ms"]=v["idle_ms"]-(base["wall_ticks"]-base["cpu_ticks"])*MS/64
        for k in ("commands","groups","panels","SP_requests","exact","borrowed_W","borrowed_M",
                  "neighbor_busy","transferred_W","transferred_busy"):
            v[k]=t[k]
        for k in ("SP_bytes","pi_bytes","sd_bytes","panel_read","panel_write"):
            v[k+"_per_turn"]=t[k]/64
        for ref in ("selective","C"):
            v["vs_98_"+ref]=grouped([(row["id"],row[arm]["vs_98_"+ref]) for row in turns])
        if arm in ("C","selective"):
            for f in ("first_ms","whole_ms","rsp_ms","cpu_ms","idle_ms"):
                require(abs(v[f]-data["previous_means"]["pools"]["held"][arm][f])<1e-7,
                        "baseline reproduction")
        require(v["ring"]<=524288 and v["slots"]<=3,"layout limit")
        metrics.update({arm+"_"+k:v[k] for k in ("first_ms","whole_ms","short_ms","cpu_ms","rsp_ms",
                        "prepare_ms","idle_ms","extra_idle_ms","panels","panel_read_per_turn")})
        metrics.update({arm+"_vs98_"+k:v["vs_98_selective"][k] for k in ("mean_ms","wins","losses")})
    windows=defaultdict(list)
    for t in turns:
        for label in ("all","groups_"+str(t["groups"]),"prefix_"+str(t["prefix_groups"]),
                      "short" if t["generated"]<=16 else "long"):
            windows[label].append(t)
    paired={}
    for scope in labels:
        d=paired[scope]={}
        for key,rows in windows.items():
            c=scope+"_C"
            name=scope+"_D"
            d[key]=dict(C_minus_D=grouped([(r["id"],r[scope+"_saved"]) for r in rows]),
                        prior_minus_D=grouped([(r["id"],r[name]["vs_98_selective"]) for r in rows]),
                        exposed_idle_ms=mean(r[name]["idle"]-r[c]["idle"] for r in rows)*MS)
        metrics.update({scope+"_saving_"+k:d["all"]["C_minus_D"][k]
                        for k in ("wins","losses","mean_ms","minimum_ms","maximum_ms")})
    headline={a:dict(turn_ms=round(s["whole_ms"],6),saved_vs_98_ms=round(s["vs_98_selective"]["mean_ms"],6))
              for a,s in stats.items()}
    score=dict(evidence="SIM-UNVALIDATED",cohort="Haidass held Broad64",clock_hz=HZ,
               rom_zhash=PIN,controls="C and selective are unchanged .98 controls",
               direction="saved Count = previous minus new. Positive means faster.",
               assumption=labels,pricing=CAL,statistics=stats,paired=paired,metrics=metrics,headline=headline)
    return dict(score=score,turns=turns,schedules=schedule)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="check four pass geometries without publishing")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[3]/ROOT
    route,data=prepare_data(root)
    answer=route.remote(data,4,args.check,entry=Path(__file__))
    if args.check:
        print(answer)
        return
    output=root/"reuse/replay"
    output.mkdir(exist_ok=True)
    for key,obj in answer.items():
        (output/(key+".json")).write_text(json.dumps(obj,indent=2 if key=="score" else None)+"\n")
    print(answer["score"]["headline"])


if __name__=="__main__":
    main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102
