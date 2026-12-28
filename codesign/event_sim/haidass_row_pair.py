"""Held and Split gate/up reissue with the measured HRP pair on the .98/.102 DAG."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from types import ModuleType, SimpleNamespace
import argparse
import json
import sys

def active_witness(pool,src,assigned,actual,wires,marks):
    """Account actual PI in flight at issue. Record witnesses, not hypothetical cuts."""
    lanes=Counter()
    hints={}
    for name,wire in wires.items():
        peer,matrix,g,index,bank,_=assigned[name]
        start,wait,once,wall,left=actual[name]
        s=marks[wire]
        need(not wait and s.start<=start<s.end and s.end-start==left,"adjacent PI")
        x=H.R.pi_extent(src,wire,marks) if s.dependencies and ".launch." in s.dependencies[0] else {}
        size=x.get("size",0)
        mode="pack" if once else "run"
        key=f"{size}_{mode}_g{g}"
        lanes[key]+=1
        old=bank.removesuffix(".pi")+".rsp"
        current=H.R.B.MAP[pool][old]["base"]
        if "dest" in x:
            need(current+57792<=x["dest"] or x["dest"]+size<=current,"in-flight overwrite")
        witness=dict(matrix=matrix,group=g,slab=index,current=current,wire=wire,
                     left=left,wire_age=start-s.start,launch_age=start-x["launch"] if x else None,
                     cart=x.get("cart"),dest=x.get("dest"),size=size,pack=once)
        # Prefer a concrete destination and a PI launch contiguous with pair
        # entry. Keep an explicit age on every representative.
        if key not in hints or witness["wire_age"]<hints[key]["wire_age"]:
            hints[key]=witness
    return dict(bins=lanes,examples=hints)

def panel_map(groups,mode,layer=4981872):
    """Alternative layouts for one instant of a gate/up matrix.

    Active eight-position panels replace both old four-row panels. An odd
    last group retains its original panel. The site-only d arm reverts to
    the control map after the paired image fully returns.
    """
    need(groups in (5,6),"prefix group count")
    points=[]
    for g in range(groups):
        paired=not mode.endswith("_c") and g//2*2+1<groups and policy(mode,MATRIX,g//2*2,0)
        if paired and g%2:continue
        begin=layer+(g//2*8448 if paired else ((g-1)%6)*13312)
        points.append((begin,begin+(8448 if paired else 4096),g))
    points.sort()
    need(points[0][0]>=4259568+5*135168+44*1056 and points[-1][1]<=4259568+6*135168
         and all(a[1]<=b[0] for a,b in zip(points,points[1:])),"scratch overlap")
    return points

def apply_transfer(old,changed):
    """Add the new prefix to unchanged short passes and decode."""
    result=Counter(old)
    base=changed["old"]
    cur=changed["new"]
    for field in ("wall_ticks","cpu_ticks","rsp_ticks","wire_only_ticks","sd_only_ticks",
                  "none_ticks","pi_rsp_ticks","pi_ready_rsp_ticks","pi_unready_ticks"):
        result[field]+=cur[field]-base[field]
    result["command_ticks"]-=cur["run_saved"]
    need(result["wall_ticks"]==result["cpu_ticks"]+sum(result[k+"_ticks"] for k in
        ("wire_only","sd_only","none")),"turn accounting")
    return result


def score_group(pairs):
    values=[n for key,n in pairs]
    return dict(wins=sum(x>0 for x in values),ties=values.count(0),losses=sum(x<0 for x in values),
                mean_ms=mean(values)*MS,minimum_ms=min(values)*MS,maximum_ms=max(values)*MS,
                worst=min(pairs,key=lambda x:x[1])[0],best=max(pairs,key=lambda x:x[1])[0])


def traffic(mode,t):
    # Gate/up W payload only. The earlier SP operand field does not include
    # the separate command uploads, so record their change independently.
    different=not mode.endswith("_c")
    runs=t["pairs"] if different else 0
    packs=t["helpers"] if different else 0
    count=0 if mode=="site_d" else packs
    return dict(sp_operand_delta=-57792*runs+16896*packs,
                sp_requests_delta=-119*runs+81*packs,
                sp_upload_delta=-4864*runs+4392*packs,
                cpu_read_delta=-8192*count,cpu_write_delta=-8192*count,
                run_count_delta=-runs,prep_image_count=packs)


def combine(data,answers):
    by_key={(r["id"],r["control"]):r["arms"] for r in answers}
    previous=data["previous_turns"]
    hqr={t["id"]:t for t in data["hqr_turns"]}
    need(len(previous)==len(hqr)==64 and len(by_key)==27,"missing cohorts")
    metrics=dict(requests=64,prompt_rows=sum(r["prompt"] for r in previous),
                 generated=sum(r["generated"] for r in previous),caps=sum(r["reason"]=="cap" for r in previous),
                 hz=HZ,physical_pairs=6,calendar_paths=27)
    need(metrics["prompt_rows"]==1830 and metrics["generated"]==1273,"wrong population")
    all_turns=[]
    total=defaultdict(Counter)
    price=defaultdict(Counter)
    for row in previous:
        ref=hqr[row["id"]]
        line={k:row[k] for k in ("id","prompt","generated","reason")}
        need(all(v==ref[k] for k,v in line.items()),"turn ID")
        for ctrl in CONTROL:
            pool=ctrl.split("_")[0]
            old=row[pool]
            older=REUSE if ctrl=="held_hqr" else OLD
            rate=ref["qkv_D"] if ctrl=="held_hqr" else old["selective"]
            ids=old["jobs"]
            if ctrl=="held_hqr":need(ids==ref["jobs"],"HQR jobs")
            body=Counter()
            for i in ids:body.update(older[i]["stats"])
            need(body["heads"]==1 and body["rows"]==row["prompt"] and
                 body["wall_ticks"]==rate["first"] and
                 body["attention_pairs"]==30*row["prompt"]*(row["prompt"]+1)//2+row["prompt"],
                 "first prediction")
            total[ctrl,"base"].update(body)
            pre,=[x for x in ids if (x,ctrl) in by_key]
            prefix=older[pre]["stats"]
            line[ctrl]=dict(jobs=ids,prefix=pre,first=rate["first"],whole=rate["whole"],
                            content=rate["content"],saved={})
            for mode,v in by_key[pre,ctrl].items():
                t=v["costs"]
                old_first=rate["first"]
                result=apply_transfer(body,dict(old=prefix,new=t))
                total[ctrl,mode].update(result)
                price[ctrl,mode].update(t)
                delta=old_first-result["wall_ticks"]
                need(delta==t["delta"] and rate["whole"]-delta-result["wall_ticks"]==
                     old["selective"]["whole"]-old["selective"]["first"],"decode adjustment")
                line[ctrl]["saved"][mode]=delta
        all_turns.append(line)
    headline={}
    summaries={}
    for ctrl in CONTROL:
        pool=ctrl.split("_")[0]
        context=Counter()
        hints={}
        for t in all_turns:
            idx=t[ctrl]["prefix"]
            w=by_key[idx,ctrl]["gates_d"]["adjacency"]
            context.update(w["bins"])
            for k,v in w["examples"].items():hints.setdefault(k,dict(job=idx,turn=t["id"],**v))
        need(sum(context.values())==price[ctrl,"gates_d"]["carry"],"unattributed overlap")
        head=SOURCE[pool]
        base=total[ctrl,"base"]
        need(base["commands"]==449647 and base["groups"]==451,"four-row coverage")
        result=summaries[ctrl]=dict(head=head["head"],same_address=head["same"],
                                   active_bins=dict(context.most_common()),active_examples=hints,
                                   original_sp_operand_bytes=base["SP_bytes"],
                                   original_sp_requests=base["SP_requests"],
                                   pi_bytes=base["pi_bytes"],sd_bytes=base["sd_bytes"])
        ms=lambda n:n*MS/64
        for mode in ("base",)+MODES:
            row=total[ctrl,mode]
            need(all(row[k]==base[k] for k in ("pi_bytes","sd_bytes","groups","heads","rows","launches",
                 "attention_pairs","head_bytes","spill_read_bytes","spill_write_bytes","body_bytes")),
                 "changed model work")
            delta=price[ctrl,mode]
            def saved(r):return r[ctrl]["saved"].get(mode,0)
            values={k+"_ms":ms(sum(t[ctrl][k]-saved(t) for t in all_turns))
                    for k in ("first","content","whole")}
            need(abs(values["first_ms"]-ms(row["wall_ticks"]))<1e-8,"first calendar")
            values.update(later_ms=values["whole_ms"]-values["first_ms"],
                          cpu_free_ms=ms(row["wall_ticks"]-row["cpu_ticks"]),
                          short_whole_ms=mean(t[ctrl]["whole"]-saved(t) for t in all_turns
                                             if t["generated"]<=8)*MS)
            for key in ("command","rsp","cpu","wire_only","sd_only","none","pi_rsp",
                        "pi_ready_rsp","pi_unready"):
                values[key+"_ms"]=ms(row[key+"_ticks"])
            values["vs_paid"]=score_group([(t["id"],saved(t)) for t in all_turns])
            values["vs_best_held_hpn"]=score_group([
                (t["id"],t["held_hpn"]["whole"]-t[ctrl]["whole"]+saved(t)) for t in all_turns])
            if mode!="base":
                need(delta["matched_shape"]==64,"geometry count")
                expected=64 if mode.startswith("site") else 64*14 if mode=="matrix_d" else 185*420
                need(delta["pairs"]==expected,"slab coverage")
                need(delta["helpers"]==(64 if expected<1000 else 185*30),"wrong preparation")
                values["traffic"]=traffic(mode,delta)
                values["max_ring"]=max(r["arms"][mode]["ring"] for r in answers if r["control"]==ctrl)
                values["max_slots"]=max(r["arms"][mode]["slots"] for r in answers if r["control"]==ctrl)
                for key in ("pairs","helpers","arrivals_busy","carry","matched_idle"):
                    values[key]=delta[key]
                for key in ("run_saved","pack_saved","idle_saved"):
                    values[key+"_ms"]=ms(delta[key])
                for key in ("carry","join","repack","pair_run","once","site_join","site_left"):
                    values[key+"_ms"]=ms(delta[key+"_ticks"])
                need(abs(values["vs_paid"]["mean_ms"]-(values["run_saved_ms"]+values["pack_saved_ms"]+
                     values["idle_saved_ms"]-values["join_ms"]))<1e-8,"mean reconciliation")
                if mode.endswith("_d"):
                    comparator="site_c" if mode=="site_d" else "gates_c" if mode=="gates_d" else None
                    if comparator:
                        values["vs_rebased_c"]=score_group([(r["id"],saved(r)-r[ctrl]["saved"][comparator])
                                                            for r in all_turns])
            result[mode]=values
            tag=ctrl+"_"+mode+"_"
            for key in ("whole_ms","first_ms","rsp_ms","cpu_free_ms","join_ms","matched_idle",
                        "carry","arrivals_busy","run_saved_ms","pack_saved_ms","idle_saved_ms"):
                if key in values:metrics[tag+key]=values[key]
            for key in ("mean_ms","wins","losses"):
                metrics[tag+key]=values["vs_paid"][key]
        headline[ctrl]={mode:[round(result[mode]["whole_ms"],3),
                            round(result[mode]["vs_paid"]["mean_ms"],3)] for mode in ("base",)+MODES}
    return dict(evidence="SIM-UNVALIDATED",metrics=metrics,rom_zhash=data["hrp_score"]["rom_zhash"],
                hz=HZ,headline=headline,service_counts=READOUT,controls=summaries,
                turns=all_turns,sign="paid minus new in Count. Subtract saved from first, content and whole",
                coverage="Same 64 warm turns. Only wide K512 gate/up, 224 outputs. Held HQR, Held and Split HPN.")

HZ=46_875_000
MS=1000/HZ
MATRIX="l00.gate_up.weight"
MODES=("site_c","site_d","matrix_d","gates_c","gates_d","delta_d","join_d","slow_d")
CONTROL=("held_hpn","held_hqr","split_hpn")


def need(condition,why):
    if not condition:
        raise ValueError(why)


def policy(mode,matrix,group,index):
    if mode.startswith("site"):
        return matrix==MATRIX and group==2 and index==0
    if mode=="matrix_d":
        return matrix==MATRIX and group==2
    return mode in MODES


def rates(score):
    need(score["evidence"]=="MEASURED-PHYS" and score["hz"]==HZ and
         score["target"]=="haidass-row-pair" and score["rom_zhash"]=="290e40526ac6025584bae260190922561c635fd12b79cdd994eb7ba2186cfc96",
         "wrong physical source")
    # Use a whole paid first use, then a whole run. No sum of separate
    # marginal medians. Keep the source half Count and round service up.
    out={}
    for k,label in (("c","median"),("d","median"),("slow","max")):
        arm=score["arms"]["c" if k=="c" else "d"][label]
        out[k]={f:ceil(arm[f]) for f in ("charged","wall")}
    out["delta"]={f:int(score["paired"]["median"][f]) for f in ("charged","wall")}
    need(all(v["charged"]>v["wall"]>0 for v in out.values()),"service order")
    return out


def bill(mode,first,left,prior,control,measured):
    """Atomic bracket holds CPU through final drain, optionally joining PI first."""
    need(mode in MODES and left>=0,"unknown transfer")
    label="c" if mode.endswith("_c") else "slow" if mode=="slow_d" else "d"
    # Only the single-site and matrix experiments and serialized cases
    # deliberately wait. All other arms price actual concurrent arrivals.
    join=left if mode in ("site_c","site_d","matrix_d","join_d","slow_d") else 0
    if mode=="delta_d":
        wall=prior-measured["delta"]["wall"]
        charged=prior+control-measured["delta"]["charged"] if first else wall
    else:
        wall=measured[label]["wall"]
        charged=measured[label]["charged"] if first else wall
    need(charged>=wall>0,"unsafe transferred price")
    return join,charged-wall,wall


def bootstrap(data):
    global Q,H,M,READOUT,OLD,REUSE,PLAN,SOURCE
    key="codesign.event_sim.haidass_qkv_reuse"
    Q=sys.modules[key]=ModuleType(key)
    Q.__package__="codesign.event_sim"
    exec(compile(data["qkv_source"],"<qkv>","exec"),vars(Q))
    Q.setup(data)
    H,M=Q.H,Q.H.m
    H.GEOM["split"]=H.geometry("split",data["producer"])
    OLD={x["id"]:x["selective"] for x in data["previous_jobs"]}
    REUSE={x["id"]:x["qkv_D"] for x in data["hqr_jobs"]}
    READOUT=rates(data["hrp_score"])
    PLAN=data["hrp_score"]["plan"]
    SOURCE={}
    for pool in ("held","split"):
        points={}
        src=H.srcs[pool]["body"]
        for old,(shape,_,last,_) in H.R.BOOK[pool].items():
            item=H.R.B.MAP[pool][old]
            tx=src[item["name"]]
            matrix=tx["weight"]
            if shape!="w" or not matrix.endswith(".gate_up.weight"):
                continue
            index,rem=divmod(tx["source_offset"],57792)
            need(index<14 and not rem and not last and tx["size"]==57792 and
                 (item["strips"],item["groups"],item["operand_bytes"])==(7,8,90176),"gate layout")
            points[old]=matrix,index
        need(len(points)==len(set(points.values()))==420,"gate count")
        head=H.R.B.MAP[pool][H.GEOM[pool][1][MATRIX]]
        layout=H.S.MAP[pool]
        fixed=layout["fixed_prefix"]
        row=layout["row_addresses"][0]["address"]
        need(all(fixed[g-1]["base"]==PLAN["row"+str(g-2)] and
                 fixed[g-1]["pitch"]==PLAN["pitch"] for g in (2,3)), "row pair")
        need(all(x[k]-row==PLAN[k]+i*PLAN["pitch"] for i,x in enumerate(head["rows"])
                 for k in ("act","sums","out")), "operand placement")
        need(data["producer"]["panels"][1:3]==[PLAN["panel0"],PLAN["panel1"]] and
             PLAN["paired"]==4981872+8448,"panel placement")
        SOURCE[pool]=dict(points=points,head=head["base"],same=head["base"]==PLAN["dram"])


def observe(j,lower,control):
    """Take the actual paid task graph and issue prices, including HQR QKV if requested."""
    result={}
    def intercept(work,cap,*,issue_ticks):
        plan=M.schedule_tasks(work,cap,issue_ticks=issue_ticks)
        result.update(work=work,plan=plan)
        return plan
    original=Q.RAW.sim
    Q.RAW.sim=H.m=SimpleNamespace(**dict(vars(M),schedule_tasks=intercept))
    try:
        if control=="held_hqr":
            reference=REUSE[j["id"]]
            current=Q.reprice(j,lower,"qkv_D")
        else:
            reference=OLD[j["id"]]
            current=H.reprice(j,"selective",lower)
    finally:
        Q.RAW.sim=H.m=original
    need(current["stats"]==reference["stats"] and current["ring"]==reference["ring"]
         and current["slots"]==reference["slots"],"changed paid control")
    marks={s.name:s for s in result["plan"].spans}
    result.update(stats=current["stats"],marks=marks)
    active={}
    end=0
    for s in sorted(marks.values(),key=lambda x:x.start):
        if "pi" in s.resources:end=max(end,s.end)
        if s.name in lower[2]:active[s.name]=end>s.start
    result.update(active=active,cost={k:v.end-v.start for k,v in marks.items()})
    return result


def transform(j,lower,base,mode):
    """Pair only consecutive full groups of the very same bank.

    In site_d the following slabs are still HPN users. Their original two
    panels overlap the new panel at g2. Rebuild them after the paired return.
    """
    cmds=lower[2]
    count=j["groups"]
    points=SOURCE[j["pool"]]["points"]
    bykey={(old,g):name for name,(old,g,_) in cmds.items() if old in points}
    index={(matrix,i):old for old,(matrix,i) in points.items()}
    work={t.name:t for t in base["work"]}
    assigned,guards,followers,removed,repack={},{},set(),set(),{}
    for name,(old,g,key) in cmds.items():
        if old not in points or g%2 or g+1>=count:continue
        matrix,slab=points[old]
        if not policy(mode,matrix,g,slab):continue
        peer=bykey[old,g+1]
        followers.add(peer)
        setup=0
        if slab==0:
            for k in (g,g+1):
                target=bykey[old,k]
                pname="prepare@"+target
                p=work[pname]
                need(p.resources==("cpu",) and pname in work[target].depends_on,"lost preparation")
                removed.add(pname)
                setup+=p.ticks
                if mode=="site_d":
                    nextcmd=bykey[index[matrix,1],k]
                    repack[nextcmd]=replace(p,name="repack@"+nextcmd,depends_on=work[nextcmd].depends_on)
            guards[matrix,g]=name
        assigned[name]=(peer,matrix,g,slab,key,setup)
        need(all(z==name or z in removed for z in work[peer].depends_on),"nonadjacent group")
    tasks=[]
    for t in base["work"]:
        if t.name in removed:continue
        if t.name in repack:
            x=repack[t.name]
            tasks.append(x)
            t=replace(t,depends_on=t.depends_on+(x.name,))
        if any(x in removed for x in t.depends_on):
            t=replace(t,depends_on=tuple(x for x in t.depends_on if x not in removed))
        if t.name in followers:t=replace(t,resources=(),ticks=0)
        if "pi" in t.resources:t=replace(t,ticks=base["cost"][t.name])
        tasks.append(t)
    need(len(removed)==2*len(guards) and len(assigned)==len(followers),"unpaired")
    return tasks,assigned,followers



def split_reservations(plan,pauses):
    """Remove serialized PI drains and CPU-only packs from SP occupancy.

    A CPU dispatch cannot intervene in this interval. Every task using the SP
    already holds the CPU, so changing the label cannot make another job fit.
    """
    if not pauses:return plan
    out=[]
    for s in plan.spans:
        if s.name not in pauses:
            out.append(s)
            continue
        cut=s.start+pauses[s.name]
        need(s.start<cut<s.end and set(s.resources)=={"cpu","rsp"},"bad CPU-only prefix")
        pre=replace(s,name="join_or_pack@"+s.name,resources=("cpu",),end=cut)
        out.extend((pre,replace(s,start=cut,dependencies=(pre.name,),wait_ticks=0)))
    busy=dict(plan.resource_busy_ticks)
    busy["rsp"]-=sum(pauses.values())
    util=dict(plan.resource_utilization)
    util["rsp"]=busy["rsp"]/plan.makespan_ticks
    return replace(plan,spans=tuple(out),resource_busy_ticks=busy,resource_utilization=util)


def replay(j,lower,base,mode,control):
    pool=j["pool"]
    src=H.srcs[pool]
    _,starts,cmds,meta=lower
    tasks,changed,empty=transform(j,lower,base,mode)
    prior=base["stats"]
    ticks=Counter()
    pauses={}
    actual={}
    wires={}
    hot=None
    panel_map(j["groups"],mode)
    discount=H.PRICES["discount"]
    def cost(name,live):
        value=base["cost"][name]
        old,g,key=cmds[name]
        if H.R.BOOK[pool][old][0]!="w":return value
        matrix=src["body"][key]["weight"]
        if g==1 and (old==H.A.CMD or (control=="held_hqr" and matrix=="l00.qkv.weight")):
            return value
        arm="d" if matrix.endswith(".gate_up.weight") or (
                matrix.endswith(".qkv.weight") and control!="held_hqr") else "c"
        return value+discount[arm.upper() if base["active"][name] else arm]-discount[
            arm.upper() if live else arm]
    pi_end=0
    def issue(t,now):
        nonlocal pi_end,hot
        name=t.name
        if "pi" in t.resources:
            hot=name
            pi_end=now+t.ticks
        if name not in cmds:
            if name.startswith("repack@"):
                ticks["repack_ticks"]+=t.ticks
            return t.ticks
        if name in empty:return 0
        left=max(0,pi_end-now)
        if name not in changed:
            value=cost(name,left>0)
            ticks["run_ticks"]+=value
            return value
        peer,matrix,group,index,key,prep=changed[name]
        c1=cost(name,left>0)
        c2=cost(peer,left>c1)
        wait,once,wall=bill(mode,index==0,left,c1+c2,prep,READOUT)
        cpu_only=wait+(once if mode.endswith("_c") else 0)
        if cpu_only:pauses[name]=cpu_only
        actual[name]=(now,wait,once,wall,left)
        if mode=="gates_d" and left:wires[name]=hot
        ticks.update(pairs=1,helpers=int(index==0),join_ticks=wait,run_ticks=wall,
                     pair_run_ticks=wall,once_ticks=once,arrivals_busy=int(left>0),
                     carry=int(left>wait),carry_ticks=max(0,left-wait),
                     previous_pack_ticks=prep,previous_run_ticks=base["cost"][name]+base["cost"][peer])
        if matrix==MATRIX and group==2 and not index:
            ticks["matched_shape"]+=1
            ticks["matched_idle"]+=int(SOURCE[pool]["same"] and left<=wait)
            ticks["site_join_ticks"]+=wait
            ticks["site_left_ticks"]+=left
            ticks["site_start"]+=now
        return wait+once+wall
    raw=M.schedule_tasks(tasks,M.RESOURCES,issue_ticks=issue)
    plan=split_reservations(raw,pauses)
    marks={s.name:s for s in plan.spans}
    need(len(actual)==len(changed)==ticks["pairs"] and ticks["matched_shape"]==1,"pair coverage")
    need(("sample" in marks)==j["final"] and sum(s.endswith(".CanonAppend") for s in marks)==31,
         "changed append/head sequence")
    need(sum(".launch." in s for s in marks)==prior["launches"],"lost issue")
    live=defaultdict(list)
    for name,(peer,matrix,g,index,key,prep) in changed.items():
        x,y=marks[name],marks[peer]
        now,wait,once,wall,left=actual[name]
        need(marks[key].end<=now and x.end==y.start==y.end==now+wait+once+wall and
             y.end<=marks[src["body"][key]["reader"]].end,"weight or output fence")
        if g:need(marks["g"+str(g-1)+"@"+cmds[name][0]].end<=now,"row order")
        if mode!="site_d" and mode!="site_c" and index and not mode.endswith("_c"):
            need(not prep and not once,"extra pack")
        live[matrix,g].append((index,now+wait,x.end))
    for (matrix,g),sequence in live.items():
        sequence.sort()
        count=1 if mode.startswith("site") else 14
        need([x[0] for x in sequence]==list(range(count)) and
             all(a[2]<=b[1] for a,b in zip(sequence,sequence[1:])),"slab order")
        if mode=="site_d":
            a,b=[s for s in marks.values() if s.name.startswith("repack@")]
            need(min(a.start,b.start)>=sequence[0][2] and ticks["repack_ticks"]==ticks["previous_pack_ticks"],
                 "original-panel overlap")
    by_pair=defaultdict(list)
    for (matrix,g),s in live.items():by_pair[g].append((s[0][1],s[-1][2]))
    for spans in by_pair.values():
        spans.sort()
        need(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])),"panel reuse")
    if j["final"]:
        need(sum(marks[x["wire"]].end-marks[starts[x["wire"]]].start
                 for x in meta["pieces"])==j["stats"]["head_adjusted_ticks"],"head timing")
    restored=H.r.restore_intervals(plan,starts)
    tx=src["transfers"] if j["final"] else src["body"]
    measured,ring,slots=M.live.account(restored,src["leases"],src["demand"],src["row"]["layout"],tx,src["fit"])
    need(ring<=524288 and slots<=H.p.POOLS[pool],"capacity")
    occ=H.S.disjoint(plan)
    ledger=H.R.B.LEDGER(plan,True)
    need(ledger["pi_rsp_ticks"]==occ["overlap"],"overlap mismatch")
    need(measured["pi"]==prior["pi_ticks"] and measured["sd"]==prior["sd_ticks"],"changed wire")
    ticks.update(ledger)
    ticks.update(wall_ticks=measured["wall"]+prior["setup_pad"],cpu_ticks=measured["cpu"]+prior["setup_pad"],
                 rsp_ticks=measured["rsp"],slot_ticks=measured["slot_stall"],wire_only_ticks=occ["wire_only"],
                 sd_only_ticks=occ["sd_only"],none_ticks=occ["none"])
    ticks["cpu_free_ticks"]=ticks["wall_ticks"]-ticks["cpu_ticks"]
    ticks["delta"]=prior["wall_ticks"]-ticks["wall_ticks"]
    ticks["idle_saved"]=prior["wall_ticks"]-prior["cpu_ticks"]-ticks["cpu_free_ticks"]
    ticks["run_saved"]=prior["command_ticks"]-ticks["run_ticks"]
    ticks["pack_saved"]=ticks["previous_pack_ticks"]-ticks["once_ticks"]-ticks["repack_ticks"]
    need(ticks["cpu_free_ticks"]==occ["wire_only"]+occ["sd_only"]+occ["none"],"occupancy")
    need(ticks["delta"]==ticks["run_saved"]+ticks["pack_saved"]+ticks["idle_saved"]-ticks["join_ticks"],
         "nonclosing cost")
    adjacency=active_witness(pool,src,changed,actual,wires,marks) if mode=="gates_d" else None
    return dict(costs=dict(ticks),ring=ring,slots=slots,adjacency=adjacency)


def job(task):
    j,control=task
    lower=H.S.lower(*H.job_args(j)[:5],H.job_args(j)[6])
    base=observe(j,lower,control)
    return dict(id=j["id"],control=control,arms={
        mode:replay(j,lower,base,mode,control) for mode in MODES})


def evaluate(data,workers,check):
    need(1<=workers<=4,"worker count")
    bootstrap(data)
    jobs=[(j,c) for j in data["jobs"] if j["groups"]>=2 for c in CONTROL
          if j["pool"]==c.split("_")[0] and j["id"] in OLD]
    need(len(jobs)==27,"prefix set")
    if check:jobs=[x for x in jobs if x[0]["id"] in (98,239,395,536)]
    with get_context("fork").Pool(workers) as pool:
        answers=pool.map(job,jobs,chunksize=1)
    if check:
        return [(r["id"],r["control"],r["arms"]["site_d"]["costs"]["site_left_ticks"],
                 r["arms"]["site_d"]["costs"]["matched_idle"],
                 {k:round(a["costs"]["delta"]*MS,3) for k,a in r["arms"].items()}) for r in answers]
    return combine(data,answers)


def main():
    from . import haidass_qkv_reuse as q
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    panels=Path(__file__).resolve().parents[3]/q.ROOT
    route,data=q.prepare_data(panels)
    def read(name):return json.loads((panels/name).read_text())
    data.update(qkv_source=Path(q.__file__).read_text(),hqr_jobs=read("reuse/replay/schedules.json"),
                hqr_turns=read("reuse/replay/turns.json"), hrp_score=read("row-pair/score.json"))
    answer=route.remote(data,args.workers,args.check,entry=Path(__file__))
    if args.check:
        print(answer)
        return
    out=panels/"row-pair/replay"
    out.mkdir(exist_ok=True)
    (out/"score.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer["headline"])


if __name__=="__main__":main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.124
