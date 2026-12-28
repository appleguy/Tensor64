"""Bind paid HGS intervals to complete, ordered g2/g3 gate sweeps."""
import argparse
from collections import Counter, defaultdict
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from types import ModuleType

PIN="6392d21170591324ba8ebbc2188f59c5c613ff57ab7a578f3849c7e5dc9d9c6e"
HZ=46_875_000
MS=1000/HZ


def need(ok, why):
    if not ok:
        raise ValueError(why)


def initialize(data):
    global A, R, H, SCORE, BOUND, PROFILE, LEADS
    name="codesign.event_sim.haidass_pair_active"
    A=sys.modules[name]=ModuleType(name)
    A.__package__="codesign.event_sim"
    exec(compile(data["active_source"],"<active>","exec"),vars(A))
    A.initialize(data)
    R,H=A.R,A.H
    SCORE,BOUND,PROFILE=data["hgs"],data["bound"],data["layout"]
    need(SCORE["rom_zhash"]==PIN and SCORE["evidence"]=="MEASURED-PHYS" and SCORE["hz"]==HZ
         and SCORE["metrics"]["tail_sites"]==0 and SCORE["metrics"]["pi_clear_first"]==156,
         "HGS receipt")
    need(all(SCORE["plan"][k]==R.PLAN[k] for k in ("row0","row1","out","pitch","act","sums",
         "panel0","panel1","paired")), "different borrowed panel")
    # Cart offset identity here is against the original source schedule.
    # The physical guest preserves the page phase in relocated ROM space.
    for src,cut in zip(PROFILE[0]["board"]["d"],SCORE["cuts"],strict=True):
        need((src["cart"],src["dest"],src["size"])==(cut["original"],cut["dest"],cut["bytes"])
             and cut["cart"]%131072==src["cart"]%131072,"different source stream")
    LEADS={}
    for n,m in enumerate(PROFILE[:14]):
        x,y=m["c"]["launch"],m["d"]["launch"]
        if n:
            need(x["lead"]==y["lead"] and x["wire"]==y["wire"], "inconsistent source lead")
            LEADS[n]=x["lead"]
        else:
            need(not x and not y, "first use must be idle")


def geometry(pool, ref):
    table=H.R.B.MAP[pool]
    anchor=H.S.MAP[pool]["row_addresses"][0]["address"]
    result={}
    for name,(_,matrix,g,n,key,pack) in ref["assigned"].items():
        item=table[key.removesuffix(".pi")+".rsp"]
        site=SCORE["sites"][n]
        out=item["rows"][0]["out"]-anchor
        need(item["weight"]==matrix and item["strips"]==7 and item["groups"]==8
             and out==site["out"] and bool(pack)==(n==0), "unexpected gate shape")
        if matrix==R.MATRIX and g==2:
            bank=item["base"]==site["base"]
            source=[list(x) for x in item["pi"]]==PROFILE[n]["pieces"]
            result[n]=dict(name=name,base=item["base"],out=out,bank=bank,source=source)
    need(len(result)==14, "incomplete gate sweep")
    return result


def classify(active, operands, sites, leads):
    """Keep operand placement, original source and launch match separate."""
    ledger=[]
    for n in range(14):
        o=operands[n]
        x=active.get(o["name"])
        cut=sites[n]["cut"]
        if cut is None:
            shape=address=joint=exact=x is None
        else:
            shape=bool(x and not x["pack"] and x["size"]==cut["bytes"])
            address=bool(shape and (x["cart"],x["dest"])==(cut["original"],cut["dest"]))
            joint=bool(shape and not x["age"] and x["lead"]==leads[n])
            exact=address and joint
        ledger.append(dict(slab=n,base=o["base"],input_address=o["bank"],input_source=o["source"],
                           size_match=shape,pi_address=address,joint=joint,
                           exact=bool(o["bank"] and o["source"] and exact),
                           actual=[x[k] for k in ("cart","dest","size","age","lead")] if x else None))
    return ledger


def prepare(j,ctrl,lower,base,kind):
    # Change only the selection or tariff of the original HRP transformation.
    # The jobs run serially inside a worker process. Restore before a replay.
    subset={"solo":(2,), "after":(2,4), "hp":(0,2), "hrp":(0,2)}
    prices=kind in ("solo","after","hp")
    original,bill=R.policy,R.bill
    arm="c" if kind in subset else kind
    try:
        if kind in subset:
            R.policy=lambda mode,matrix,g,n:matrix==R.MATRIX and g in subset[kind]
        if prices:
            # HRP supplies prior=c1+c2 with each HPN price evaluated at its
            # current PI state. The two CPU preparations are still charged.
            R.bill=lambda mode,first,left,prior,control,measured:(0,control,prior)
        ref=A.baseline(j,ctrl,lower,base,arm)
    finally:
        R.policy,R.bill=original,bill
    ref.update(old_live=A.launch_states(ref["marks"],lower[2]),paid=base["stats"],kind=kind,
               arm=arm,local=prices,pool=j["pool"])
    ref["operands"]=geometry(j["pool"],ref)
    # Only the existing paid HPN control has a live-vs-idle discount.
    # Recompute that price for a join that moves work to an idle PI.
    if arm=="p":
        discounts=H.PRICES["discount"]
        def idle(name):
            was="D" if base["active"][name] else "d"
            return base["cost"][name]+discounts[was]-discounts["d"]
        ref["idle"]={name:idle(name)+idle(peer)+pack
                     for name,(peer,_,_,_,_,pack) in ref["assigned"].items()}
    return ref


def observed_pair_deltas(score,level):
    """Transfer one entire observed vector. Never combine best slab samples."""
    ordered=sorted(score["paired"]["pairs"],key=lambda r:r["difference"]["wide_paid"])
    pair=ordered[{"low":0,"mid":2,"high":5}[level]]
    vector=[]
    for site in score["sites"][:14]:
        witness=next(row for row in site["paired"]["pairs"] if row["ids"]==pair["ids"])
        vector.append(witness["difference"]["charged"])
    need(sum(vector)==pair["difference"]["wide_paid"],"paid transfer")
    return pair["ids"],vector


def matching_size(n,x,sites,leads):
    if n==0 or not x or x["age"] or x["pack"] or x["lead"]!=leads[n]:
        return False
    return x["size"]==sites[n]["cut"]["bytes"]


def panel_lifetimes(groups,arm,choice):
    # Other pairs retain either the ordinary g-panel or paired d layout.
    # At g2 only, the overlay may replace the two panels by one eight-row panel.
    spans=[]
    for g in range(groups):
        pair=g//2*2
        paired=(choice=="d" if pair==2 else arm!="c") and pair+1<groups
        if paired and g%2:continue
        pos=4981872+(pair//2*8448 if paired else ((g-1)%6)*13312)
        spans.append((pos,pos+(8448 if paired else 4096),g))
    spans.sort()
    need(spans[0][0]>=4981872 and spans[-1][1]<=4259568+6*135168
         and all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),"panel overlap")
    return spans


class Binding:
    def __init__(self,choice,scope="exact",level=None):
        self.choice=choice
        self.scope=scope
        self.level=level
        self.vector=observed_pair_deltas(SCORE,level)[1] if level else None

    def __call__(self,mode,arm,ref,active):
        operands=ref["operands"]
        witness=classify(active,operands,SCORE["sites"],LEADS)
        complete=all(x["exact"] for x in witness)
        replace={}
        if complete:
            replace={v["name"]:(n,"exact") for n,v in operands.items()}
        if self.scope=="size":
            # A stand-in read can have a real partner in an omitted group.
            # Preserve that preceding calendar price, including HRA if present.
            protected={PROFILE[0]["board"]["d"][k]["name"] for k in
                       (*range(10),11,16,20,22,25,28)}
            for name,(_,_,_,n,_,_) in ref["assigned"].items():
                x=active.get(name)
                if (name not in replace and matching_size(n,x,SCORE["sites"],LEADS)
                        and x["wire"] not in protected):
                    replace[name]=(n,"by_size")
        if self.vector:
            need(arm=="p","difference requires the paid paired control")
        # HRA still owns all unsupported intervals on its own background.
        # Do not reserve the same trigger twice, even at the HRA witnesses.
        old_scope={} if self.vector else {k:x for k,x in active.items() if k not in replace}
        prices,joins,restore,selected,c=A.actions(mode,arm,ref,old_scope)
        self.background=dict(prices)
        prefixes=dict(joins)
        old=ref["costs"]
        for name,(_,_,_,n,_,pack) in ref["assigned"].items():
            if arm=="c" and n==0:
                prefixes[name]=pack if ref["local"] else R.READOUT["c"]["charged"]-R.READOUT["c"]["wall"]
            if name not in replace:
                if self.vector:
                    previous=R.READOUT["delta"]["charged" if n==0 else "wall"]
                    reference=old[name]+previous
                    if self.scope=="drain_idle" and name in active:
                        c["idle_basis"]+=reference-ref["idle"][name]
                        reference=ref["idle"][name]
                    new=reference-self.vector[n]
                    need(new>0 and name not in prices,"repeated difference")
                    prices[name]=new
                    c["old_joint"]+=old[name]
                    c["new_joint"]+=new
                    c["transferred"]+=1
                    c["difference_ticks"]+=new-old[name]
                    if name in active:
                        c["difference_busy"]+=1
                        if self.scope in ("drain","drain_idle"):
                            left=active[name]["left"]
                            prefixes[name]=joins[name]=left
                            c["joined"]+=1
                            c["join_ticks"]+=left
                continue
            index,tier=replace[name]
            need(n==index and name not in prices and name not in joins,"repeated HGS price")
            rate=SCORE["rates"][n][self.choice]
            c[tier]+=1
            c["hgs_quotes"]+=rate["charged"]
            c["old_joint"]+=old[name]
            c["new_joint"]+=rate["charged"]
            c["hgs_old"]+=old[name]
            c["hgs_prep"]+=rate["prep"]
            c["hgs_setup"]+=rate["setup"]
            c["hgs_wait"]+=rate["wait"]
            c["hgs_tail"]+=rate["tail"]
            if n==0:
                need(name not in active and pack and rate["launch"]==rate["wire"]==0,"first launch")
                prices[name]=rate["charged"]
                if self.choice=="c":prefixes[name]=rate["prep"]
                else:prefixes.pop(name,None)
            else:
                x=active[name]
                start,wire=x["launch"],x["wire"]
                need(not pack and not x["age"] and old[start]==LEADS[n] and
                     start not in prices and wire not in prices,"launch scope")
                prices[start],prices[wire],prices[name]=rate["launch"],rate["wire"],rate["run"]
                selected[name]=(x,rate)
                c["hgs_active"]+=1
                c["hgs_old"]+=old[start]
                c["old_joint"]+=old[start]
                c["old_pi"]+=old[start]+old[wire]
                c["new_pi"]+=rate["launch"]+rate["wire"]
                c["launch_delta"]+=rate["launch"]-old[start]
                c["hgs_bytes"]+=x["size"]
        self.replace=replace
        self.prefixes=prefixes
        c["sweeps"]=int(complete)
        c["hgs_delta"]=c["hgs_quotes"]-c["hgs_old"]
        c["possible"]=sum(w["exact"] for w in witness)
        need(c["exact"]==14*int(complete),"partial sweep")
        return prices,joins,restore,selected,c,prefixes

    def validate(self,j,ref,plan,marks,c):
        spans=defaultdict(list)
        arm=ref["arm"]
        which=self.choice if c["sweeps"] else "c" if arm=="c" else "d"
        panel_lifetimes(j["groups"],arm,which)
        for name,(peer,matrix,g,n,key,pack) in ref["assigned"].items():
            v=marks[name]
            origin=v.start-self.prefixes.get(name,0)
            need(marks[key].end<=origin and v.end==marks[peer].start==marks[peer].end,
                 "operand not ready")
            if g:
                previous="g"+str(g-1)+"@"+key.removesuffix(".pi")+".rsp"
                need(marks[previous].end<=origin,"row issue order")
            if name in self.replace and not n:
                need(v.end-origin==SCORE["rates"][n][self.choice]["charged"],"first charge")
            spans[matrix,g].append((n,origin,v.end))
        leases=defaultdict(list)
        for (matrix,g),series in spans.items():
            series.sort()
            need([row[0] for row in series]==list(range(14)) and
                 all(a[2]<=b[1] for a,b in zip(series,series[1:])),"interleaved ring lifetime")
            leases[g].append((series[0][1],series[-1][2]))
        for intervals in leases.values():
            intervals.sort()
            need(all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])),"cross-matrix scratch")
        need(sum(".launch." in name for name in marks)==ref["paid"]["launches"],"PI count")
        # Include every unaltered M return, even when the completion shifts.
        for name in ref["tail_names"]:
            need(marks[name].end-marks[name].start==ref["costs"][name],"changed M service")
        if c["sweeps"]:
            # The sweep drained six reads between slabs. In this graph the
            # original neighbors can consume that time. Never insert a drain.
            sequence=PROFILE[0]["board"]["d"]
            wires=[marks[p["name"]] for p in sequence]
            need(all(w.resources==("pi",) and w.end>w.start for w in wires)
                 and all(a.end<=b.start for a,b in zip(wires,wires[1:])),"PI piece order")
            first=ref["operands"][0]["name"]
            begin=marks[first].start-self.prefixes.get(first,0)
            need(wires[9].end<=begin,"unfinished ingress")
            for i,k in ((1,11),(5,16),(8,20),(9,22),(11,25),(13,28)):
                before=marks[ref["operands"][i]["name"]].end
                after=marks[ref["operands"][i+1]["name"]].start if i<13 else marks["g2@op:14.14.rsp"].start
                need(before<=wires[k].start<wires[k].end<=after,"interstitial placement")
            # The same 16 standalone prices must survive repricing.
            for k in (*range(10),11,16,20,22,25,28):
                w=wires[k]
                launch=w.dependencies[0]
                wire_price=self.background.get(w.name,ref["costs"][w.name])
                setup=self.background.get(launch,ref["costs"][launch])
                need(w.end-w.start==wire_price and marks[launch].end-marks[launch].start==setup,
                     f"extra standalone debit: {j['id']} {ref['kind']} {self.scope} {k}")
                if w.name in self.background:c["prior_standalone"]+=1
            c["preserved_reads"]=16
            c["preserved_bytes"]=SCORE["metrics"]["ingress_bytes"]+SCORE["metrics"]["interstitial_bytes"]
        c["pairs"]=len(ref["assigned"])
        c["helpers"]=len(spans)
        c["untouched_active"]=c["busy"]-c["hgs_active"]-c["observations"]-c["unknown_busy"]-c["joined"]
        need(c["untouched_active"]>=0,"overlap counted twice")


# Label, HRA assumption for the remaining commands, HGS arm, extension, sample.
CASES={
    "hp":[("linked_c","direct","c"),("linked_d","direct","d")],
    "hrp":[("linked_hrp_c","direct","c"),("linked_hrp_d","direct","d")],
    "c":[("c_direct","direct","c"),("c_size","group","c","size")],
    "d":[("d_direct","direct","d"),("d_carry","carry","d"),("d_size","carry","d","size"),
         ("d_serial","serial","d")],
    "p":[("p_direct","direct","d"),("p_carry","carry","d"),
         ("pair_low","direct","d","delta","low"),("pair_mid","direct","d","delta","mid"),
         ("pair_high","direct","d","delta","high"),("pair_drain","direct","d","drain","mid"),
         ("pair_idle","direct","d","drain_idle","mid")]
}


def job(args):
    j,ctrl,check=args
    lower=H.S.lower(*H.job_args(j)[:5],H.job_args(j)[6])
    base=R.observe(j,lower,ctrl)
    rows={}
    audits={}
    for kind in ("solo","after",*CASES):
        ref=prepare(j,ctrl,lower,base,kind)
        ref["tail_names"]=[key for key,(op,g,_) in lower[2].items() if op=="op:14.14.rsp"]
        need(len(ref["tail_names"])==j["groups"] and
             all(ref["costs"][s]==base["cost"][s] for s in ref["tail_names"]),"common M")
        ledger=classify(ref["active"],ref["operands"],SCORE["sites"],LEADS)
        audits[kind]=dict(total=sum(e["exact"] for e in ledger),ledger=ledger)
        if kind not in CASES:continue
        prior=ref["old"]["costs"]
        # Preserve the raw paired baseline so the original policy cost stays
        # separate from what the physically measured sweep changes.
        for key,mode,*options in CASES[kind]:
            binding=Binding(*options)
            result=A.calendar(j,ctrl,lower,ref["arm"],ref,mode,binding=binding)
            counts=result["counts"]
            result.update(base=kind,prior=prior["delta"],saved=prior["delta"]-counts["change"])
            for out,name in (("rsp","rsp_ticks"),("cpu","cpu_ticks"),("pi_rsp","pi_rsp_ticks"),
                             ("pi_ready_rsp","pi_ready_rsp_ticks"),("wire_only","wire_only_ticks"),
                             ("sd_only","sd_only_ticks"),("cpu_free","cpu_free_ticks")):
                change="idle_change" if out=="cpu_free" else {"pi_rsp":"overlap_change",
                        "pi_ready_rsp":"blocked_change","wire_only":"wire_change",
                        "sd_only":"sd_change"}.get(out,out+"_change")
                original=base["stats"]
                old=original["wall_ticks"]-original["cpu_ticks"] if out=="cpu_free" else original[name]
                counts[out+"_delta"]=prior[name]-old+counts[change]
                if kind=="d":counts[out+"_base"]=prior[name]-old
            counts["grouping_delta"]=prior["delta"]
            rows[key]=result
    if check:
        return dict(id=j["id"],ctrl=ctrl,coverage={k:v["total"] for k,v in audits.items()},
                    saved={k:v["saved"] for k,v in rows.items()})
    return dict(id=j["id"],groups=j["groups"],ctrl=ctrl,rows=rows,audit=audits)


LABELS=[name for cases in CASES.values() for name,*_ in cases]
BEFORE={"linked_c":"matrix_d","linked_d":"matrix_d","linked_hrp_c":"matrix_d","linked_hrp_d":"matrix_d",
        "c_direct":"c_direct","c_size":"c_group","d_direct":"d_direct","d_carry":"d_carry",
        "d_size":"d_carry","d_serial":"d_serial","p_direct":"p_direct","p_carry":"p_carry",
        "pair_low":"p_direct","pair_mid":"p_direct","pair_high":"p_direct",
        "pair_drain":"p_serial","pair_idle":"p_serial"}
OCC=("cpu","rsp","cpu_free","wire_only","sd_only","pi_rsp","pi_ready_rsp")


def combine(results):
    by_job={(s["ctrl"],s["id"]):s for s in results}
    need(len(by_job)==27 and len(BOUND["turns"])==len(A.PRIOR["turns"])==64,"turn sample")
    totals=defaultdict(Counter)
    coverage=defaultdict(Counter)
    peak=defaultdict(Counter)
    turns=[]
    for prior,raw in zip(A.PRIOR["turns"],BOUND["turns"],strict=True):
        item={k:raw[k] for k in ("id","prompt","generated","reason")}
        need(all(item[k]==prior[k] for k in item),"turn ordering")
        for ctrl in R.CONTROL:
            row=raw[ctrl]
            before=prior[ctrl]
            x=by_job[ctrl,row["prefix"]]
            section=item[ctrl]={k:row[k] for k in ("prefix","jobs","first","content","whole")}
            need(all(before[k]==row[k] for k in section),"different predecessor costs")
            base=section["prior"]={**before["saved"],**row["saved"],"paid":0}
            saved=section["saved"]={}
            for kind,audit in x["audit"].items():
                tally=coverage[ctrl,kind]
                tally["complete"]+=int(audit["total"]==14)
                for e in audit["ledger"]:
                    for field in ("input_address","input_source","size_match","pi_address","joint","exact"):
                        tally[field]+=e[field]
            for key,r in x["rows"].items():
                c=r["counts"]
                if r["base"] in A.BASE:
                    need(r["prior"]==base[A.BASE[r["base"]]],"different reference charge")
                saved[key]=r["saved"]
                need(saved[key]<row["first"]<row["whole"],"first prediction")
                totals[ctrl,key].update(c)
                for f in ("ring","slots"):
                    peak[ctrl,key][f]=max(peak[ctrl,key][f],r[f])
        turns.append(item)
    metrics=dict(requests=len(turns),prefix_jobs=len(results),hz=HZ,physical_pairs=6,
                 prompt_rows=sum(t["prompt"] for t in turns),generated=sum(t["generated"] for t in turns),
                 caps=sum(t["reason"]=="cap" for t in turns))
    need((metrics["prompt_rows"],metrics["generated"],metrics["caps"])==(1830,1273,1),"sample")
    def ms(ticks):return ticks*MS/len(turns)
    controls={}
    summary={}
    for ctrl in R.CONTROL:
        def gain(t,key,kind="prior",which=ctrl):return t[which][kind][key]
        def contrast(key,peer,local=False):
            return R.score_group([(t["id"],gain(t,key,"saved")-gain(t,peer,"saved" if local else "prior"))
                                  for t in turns])
        previous=A.PRIOR["controls"][ctrl]["gates_d"]
        booked=totals[ctrl,"d_direct"]
        section=controls[ctrl]={}
        for key in LABELS:
            c=totals[ctrl,key]
            row={f+"_ms":ms(sum(t[ctrl][f]-gain(t,key,"saved") for t in turns))
                 for f in ("first","content","whole")}
            need(abs(row["whole_ms"]-row["first_ms"]-previous["later_ms"])<1e-7,"changed decode")
            baseline=BEFORE[key]
            reference=("linked_hrp_c" if key.startswith("linked_hrp") else "linked_c"
                       if key.startswith("linked") else "c_size" if key=="d_size" else "c_direct")
            row.update(predecessor=baseline,control=reference,vs_paid=contrast(key,"paid"),
                       vs_control=contrast(key,reference,True),vs_prior=contrast(key,baseline),
                       vs_matrix=contrast(key,"matrix_d"),vs_best=contrast(key,"delta_d"),
                       vs_best_active=contrast(key,"p_direct"),
                       vs_best_held=R.score_group([(t["id"],t["held_hpn"]["whole"]-
                           gain(t,"delta_d",which="held_hpn")-t[ctrl]["whole"]+gain(t,key,"saved"))
                           for t in turns]))
            for field in OCC:
                row[field+"_ms"]=previous[field+"_ms"]+ms(c[field+"_delta"]-booked[field+"_base"])
            need(abs(row["first_ms"]-row["cpu_free_ms"]-row["cpu_ms"])<1e-7,"prefix partition")
            for field in ("pairs","helpers","busy","busy_pack","sweeps","possible","exact","by_size",
                          "hgs_active","hgs_bytes","preserved_reads","preserved_bytes","prior_standalone",
                          "observations","unknown_busy","joined","transferred","difference_busy","untouched_active"):
                row[field]=c[field]
            for field in ("grouping_delta","hgs_old","hgs_quotes","hgs_delta","hgs_prep","hgs_setup",
                          "hgs_wait","hgs_tail","launch_delta","join_ticks","extra_ticks","idle_change",
                          "difference_ticks","idle_basis","pi_delta","other_price"):
                row[field+"_ms"]=ms(c[field])
            row.update(max_ring=peak[ctrl,key]["ring"],max_slots=peak[ctrl,key]["slots"])
            need(row["exact"]==14*row["sweeps"] and row["preserved_reads"]==16*row["sweeps"],"scope")
            need(not row["busy_pack"] and row["hgs_active"]==13*row["sweeps"]+row["by_size"],
                 "active count")
            if key in ("linked_d","linked_hrp_d"):
                differences=sum(n["c"]["charged"]-n["d"]["charged"] for n in SCORE["rates"][:14])
                need(abs(row["vs_control"]["mean_ms"]-ms(differences*row["sweeps"]))<1e-7,
                     "matrix delta leaked across a boundary")
            if key in ("d_direct","d_carry","d_serial","p_direct","p_carry","c_direct"):
                old=BOUND["controls"][ctrl][key]
                row["prior_whole_ms"]=old["whole_ms"]
                need(abs(row["whole_ms"]+row["vs_prior"]["mean_ms"]-old["whole_ms"])<1e-7,
                     "different HRA control")
            section[key]=row
            prefix=ctrl+"_"+key+"_"
            for field in ("first_ms","whole_ms","sweeps","exact","by_size","join_ticks_ms","rsp_ms"):
                metrics[prefix+field]=row[field]
            for field in ("vs_paid","vs_control","vs_prior","vs_best"):
                metrics[prefix+field+"_ms"]=row[field]["mean_ms"]
            metrics[prefix+"wins"]=row["vs_paid"]["wins"]
        summary[ctrl]={k:round(row["whole_ms"],5) for k,row in section.items()}
    return dict(evidence="SIM-UNVALIDATED",metrics=metrics,hz=HZ,rom_zhash=PIN,controls=controls,turns=turns,
                coverage={ctrl:{kind:coverage[ctrl,kind] for kind in results[0]["audit"]} for ctrl in R.CONTROL},
                schedules=results,headline=summary,
                templates={level:observed_pair_deltas(SCORE,level) for level in ("low","mid","high")},
                traffic_per_sweep=R.traffic("gates_d",dict(pairs=14,helpers=1)),
                sign="Positive saved Count relative to the paid policy. Lower wall is faster.",
                scope="First prediction only. All later decode costs and the M tail remain on the paid calendar.")


def evaluate(data,workers,check):
    need(1<=workers<=4,"workers")
    initialize(data)
    jobs=[(j,ctrl,check) for j in data["jobs"] if j["groups"]>=2 for ctrl in R.CONTROL
          if j["pool"]==ctrl.split("_")[0] and j["id"] in R.OLD]
    need(len(jobs)==27, "prefix jobs")
    if check:jobs=[v for v in jobs if v[0]["id"] in (98,239,395,536)]
    with get_context("fork").Pool(workers) as pool:
        results=pool.map(job,jobs,chunksize=1)
    return results if check else combine(results)


def main():
    from . import haidass_qkv_reuse as q, haidass_row_pair as r, haidass_pair_active as a
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    panels=Path(__file__).resolve().parents[3]/q.ROOT
    route,data=q.prepare_data(panels)
    def read(name):return json.loads((panels/name).read_text())
    data.update(qkv_source=Path(q.__file__).read_text(),hrp_source=Path(r.__file__).read_text(),
                active_source=Path(a.__file__).read_text(),hqr_jobs=read("reuse/replay/schedules.json"),
                hrp_score=read("row-pair/score.json"),prior=read("row-pair/replay/score.json"),
                hra=read("row-pair/active/score.json"),bound=read("row-pair/active/replay/score.json"),
                layout=read("row-pair/active/sweep/guest/layout.json"),
                hgs=read("row-pair/active/sweep/physical/score.json"))
    result=route.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print(json.dumps(result))
        return
    dest=panels/"row-pair/active/sweep/replay"
    dest.mkdir(exist_ok=True)
    (dest/"score.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["headline"])


if __name__=="__main__":main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.158
