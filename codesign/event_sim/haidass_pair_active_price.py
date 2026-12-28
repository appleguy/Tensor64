"""Physical HRA joint intervals from the accepted decoder's immutable capture."""
from collections import Counter
from pathlib import Path
import json
import sys
from .haidass_qkv_reuse import elapsed, require
from . import haidass_row_pair_price as hrp

PIN="073f631c82c3369c3fbf3747cc7cce78a9c6e62e82b33554d1a970a698fbc0da"
TARGET="haidass-pair-active"
TERMINAL="HRA,END,mode=image_c,cases=56,errors=0,restored=1"
ORDER="cdCD"+"cdCDDCdc"*3
PLAN={k:v for k,v in hrp.PLAN.items() if k not in ("out","dram")}
PLAN["arms"]=ORDER
MAPS=[dict(site=0,slab=8,dram=6962928,out=13568,original=58638720,cart=573824,dest=7359216,pi_bytes=53664),
      dict(site=1,slab=2,dram=7095024,out=8192,original=6315456,cart=679360,dest=7020720,pi_bytes=57792)]
SOURCE="mac.local:/Volumes/NVM/T64-build/haidass-pair-active-hw-20261228/capture.json"
PAIRS=("cd","CD","Cc","Dd")


def command(x,origin):
    get=lambda k:elapsed(x[k],origin)
    start,ready,sp,issued,prev,done,end=[get(k) for k in
                                       ("setup0","setup1","sp0","issued","sp_prev","sp1","end")]
    require(start<ready<sp<issued<=prev<done<end,"launch boundaries")
    require(x["before"]&13==1 and x["after"]&15==3,"bad SP status")
    p=dict(setup=ready-start,submit=issued-sp,wait=done-issued,poll_width=done-prev)
    require(all(p[k]==x[k] for k in p) and x["wall"]==end-start and
            x["total"]==done-sp,"command reduction")
    p.update(pre_submit=sp-ready)
    return p


def decompose(row):
    site,rep=divmod(row["id"],28)
    arm=ORDER[rep]
    active=arm.isupper()
    n=2 if arm.lower()=="c" else 1
    require((row["site"],row["arm"],row["warmup"],row["active"],row["commands"])==
            (site,arm,rep<4,active,n) and len(row["cmds"])==n,"wrong arm or position")
    chk,io=row["check"],row["io"]
    require(chk["id"]==io["id"]==row["id"] and chk["ok"]==1 and chk["words"]==1792 and
            not any(chk[k+"_bad"] for k in ("act","out","guard","carrier","panel","imem","pi")),
            "fixture mismatch")
    require(all((io[k]&(5 if active else 7))==int(active) for k in ("first","at_sp"))
            and not io["idle"]&7 and io["wr_len"]==(MAPS[site]["pi_bytes"]-1 if active else 0),
            "PI state or trigger")
    age=lambda t:elapsed(t,row["wall0"])
    length0,length1,prev,done,wall=[age(row[k]) for k in ("len0","len1","pi_prev","pi1","wall1")]
    cmds=row["cmds"]
    start=age(cmds[0]["setup0"])
    stop=age(cmds[-1]["sp1"])
    last=age(cmds[-1]["end"])
    require(0<length0<length1<start<stop<last<wall==row["wall"],"case timing")
    parts=Counter()
    previous=start
    for j,x in enumerate(cmds):
        require((x["id"],x["i"],x["imem"])==(row["id"],j,1816 if n==2 else 2320),"wrong image")
        parts.update(command(x,row["wall0"]))
        gap=age(x["setup0"])-previous
        require(age(cmds[j-1]["end"])<age(x["setup0"]) if j else not gap,"handoff")
        parts["handoff"]+=gap
        previous=age(x["sp1"])
    if active:
        require(age(cmds[0]["issued"])<=prev<done<last and row["pi"]==done and
                row["pi_poll_width"]==done-prev,"bad PI poll")
        require(any(age(c["issued"])<done<age(c["end"]) for c in cmds),"PI outside sample loop")
        pi=done
    else:
        require(prev==done==length1 and row["pi"]==row["pi_poll_width"]==0,"idle PI")
        pi=0
    work=stop-start
    tail=max(0,pi-stop)
    close=wall-max(pi,stop)
    require(work==row["work"]==sum(parts[k] for k in
            ("setup","pre_submit","submit","wait","handoff")) and tail==row["tail"] and
            wall==start+work+tail+close,"nonclosing interval")
    # Work includes the first command's return to the second setup. For a
    # carried transaction the end stamp may include PI time. Never add it twice.
    return dict(wall=wall,issue=start,pi=pi,wire=max(0,pi-start),work=work,sp_done=stop,tail=tail,
                after_join=close,command_return=last-start,poll_pi=done-prev,
                pi_slack=stop-pi if active else 0,pi_before_first=int(active and pi<=age(cmds[0]["sp1"])),
                work0=age(cmds[0]["sp1"])-start,
                work1=stop-age(cmds[-1]["setup0"]) if n==2 else 0,**parts)


def reduce_site(rows):
    blocks=[]
    for k in range(4,28,4):
        group={row["arm"]:row for row in rows[k:k+4]}
        require(len(group)==4,"unbalanced block")
        blocks.append(group)
    arms={a:hrp.summarize([block[a]["counts"] for block in blocks]) for a in "cdCD"}
    paired={}
    for name in PAIRS:
        u,v=name
        diffs=[]
        for block in blocks:
            a,b=block[u],block[v]
            diff={k:a["counts"][k]-b["counts"][k] for k in a["counts"]}
            require(diff["wall"]==sum(diff[k] for k in ("issue","work","tail","after_join")),
                    "paired wall")
            diffs.append(dict(ids=[a["id"],b["id"]],difference=diff))
        paired[name]=dict(pairs=diffs,**hrp.summarize([x["difference"] for x in diffs]))
    return dict(arms=arms,paired=paired)


def score(record):
    x=record["result"]
    require(record["evidence"]=="physical-capture" and record["action"]=="capture" and
            record["status"]=="complete" and record["phase"]=="done" and record["readback_verified"]
            and record["sram_before"]==record["sram_after"],"incomplete physical acquisition")
    require(record["target"]==TARGET and record["rom_zhash"]==PIN and record["rom_bytes"]==737280
            and x["terminal"]==record["terminal"]==TERMINAL,"different ROM")
    require(x["plan"]==PLAN and x["maps"]==MAPS and
            x["boot"]==dict(build="hra28r1",memory=8388608,schema=1,cases=56) and
            x["timing_usable"] and x["mode"]==x["image"]["mode"]=="image_c" and
            x["image"]["ok"] and x["units"]=="Count","bad fixture")
    require(x["warmup_ids"]==[0,1,2,3,28,29,30,31] and
            x["measured_ids"]==[i for i in range(56) if i%28>=4] and
            len(x["profiles"])==len(x["cases"])==56,"population")
    reduced=[]
    for i,(p,row) in enumerate(zip(x["profiles"],x["cases"],strict=True)):
        require(i==row["id"]==p["id"] and p["mode"]=="image_c" and p["ok"] and
                p["boot"]==p["restored"]==x["image"]["boot"] and
                p["data"]==x["image"]["tuned"]==0xf0028 and
                p["fast_on"]>>16==p["fast_end"]>>16==0x5b06 and p["fast_off"]>>16==0x5b00
                and row["wall"]<p["window"]<hrp.HZ,"profile or order")
        reduced.append(dict(id=i,arm=row["arm"],site=row["site"],warmup=row["warmup"],counts=decompose(row)))
    sites=[reduce_site(reduced[i:i+28]) for i in (0,28)]
    active=[r["counts"] for r in reduced if r["arm"].isupper()]
    metrics=dict(cases=56,retained=48,checked_words=56*1792,active_cases=len(active),
                 pi_tail_cases=sum(p["tail"]>0 for p in active),max_tail=max(p["tail"] for p in active),
                 pi_clear_first=sum(p["pi_before_first"] for p in active),hz=hrp.HZ,
                 verified_pi_bytes=14*sum(p["pi_bytes"] for p in MAPS))
    for site,prices in enumerate(sites):
        for arm,v in prices["arms"].items():
            for k in ("wall","issue","work","wait","setup","handoff","pi","tail","after_join","sp_done"):
                metrics[f"site{site}_{arm}_{k}"]=v["median"][k]
        for pair,v in prices["paired"].items():
            root=f"site{site}_{pair}_"
            for k in ("wall","work","wait","setup","tail","handoff","issue","after_join"):
                metrics[root+k]=v["median"][k]
            metrics[root+"wall_min"]=v["min"]["wall"]
            metrics[root+"wall_max"]=v["max"]["wall"]
            metrics[root+"positive"]=sum(p["difference"]["wall"]>0 for p in v["pairs"])
    return dict(evidence="MEASURED-PHYS",units="Count",hz=hrp.HZ,rom_zhash=PIN,terminal=TERMINAL,
                target=TARGET,source=SOURCE,firmware=record["firmware"],revision=record["revision"],
                plan=PLAN,maps=MAPS,sites=sites,decomposition=reduced,metrics=metrics,
                sign="first arm minus second inside each mirrored block. CD is saving, Dd is active cost.")


if __name__=="__main__":
    result=score(json.load(sys.stdin))
    dest=Path(__file__).resolve().parents[3]/hrp.ROOT/"row-pair/active/score.json"
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print([{k:v["median"]["wall"] for k,v in site["paired"].items()} for site in result["sites"]])

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.136
