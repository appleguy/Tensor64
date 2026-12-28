"""Score the immutable physical HRP receipt streamed on standard input.

Count arithmetic is modulo 2**32. Do not mix the paid pack with the repeated
run or count CPU polling, setup, issue and SP completion a second time.
"""
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
import sys

from .haidass_qkv_reuse import ROOT, HZ, elapsed, require

PIN="290e40526ac6025584bae260190922561c635fd12b79cdd994eb7ba2186cfc96"
TARGET="haidass-row-pair"
SOURCE="mac.local:/Volumes/NVM/T64-build/haidass-row-pair-hw-20261228/capture.json"
TERMINAL="HRP,END,mode=image_c,cases=14,errors=0,restored=1"
ORDER="cd"+"cddc"*3
PLAN=dict(arms=ORDER,rows=8,outputs=224,k=512,dram=6979440,bytes=57792,row0=4422192,
          row1=4557360,act=19712,sums=20736,out=6400,pitch=26880,panel0=4995184,
          panel1=5008496,paired=4990320)
WEIGHTS="l00.gate_up.weight"
RUN=("setup","pre_submit","submit","wait","exit","handoff")


def command(x):
    """Non-overlapping components plus the observation width within wait."""
    stamps=("setup0","setup1","sp0","issued","sp1","end")
    require(all(0<=x[k]<2**32 for k in stamps+("sp_prev",)), "Count width")
    c={k:elapsed(x[b],x[a]) for k,a,b in zip(RUN,stamps,stamps[1:])}
    require(min(c.values())>0 and sum(c.values())==x["wall"]==elapsed(x["end"],x["setup0"]),
            "launch span")
    c["poll_width"]=elapsed(x["sp1"],x["sp_prev"])
    require(0<c["poll_width"]<=c["wait"] and
            elapsed(x["sp_prev"],x["issued"])+c["poll_width"]==c["wait"],"poll order")
    require(all(x[k]==c[k] for k in ("setup","submit","wait","poll_width"))
            and x["total"]==c["submit"]+c["wait"], "decoded duration mismatch")
    require(x["before"]&13==1 and x["after"]&15==3 and (x["pi0"]|x["pi1"])&7==0,
            "SP or PI status")
    return c


def decompose(row):
    """One first use, with a CPU or SP panel pack, and one or two launches."""
    i=row["id"]
    arm=ORDER[i]
    paired=arm=="d"
    require((row["arm"],row["warmup"],row["commands"])==(arm,int(i<2),2-int(paired)),
            "case order")
    chk=row["check"]
    require((chk["id"],chk["words"],chk["ok"])==(i,1792,1) and
            not any(chk[k+"_bad"] for k in ("act","guard","carrier","panel","out","imem")),
            "bad check")
    require(len(row["cmds"])==2,"command count")
    x,y=row["cmds"]
    pc=Counter()
    m=Counter()
    for j,cmd in enumerate((x,y)):
        kind="p" if paired and not j else "r"
        size=(840,2320)[j] if paired else 1816
        require((cmd["id"],cmd["i"],cmd["kind"],cmd["imem"])==(i,j,kind,size),"image order")
        (pc if kind=="p" else m).update(command(cmd))
    first=(y if paired else x)["setup0"]
    require(row["first"]==first and row["last"]==y["end"], "wrong endpoints")
    m["handoff"]=0 if paired else elapsed(y["setup0"],x["end"])
    if not paired:
        require(m["handoff"]>0,"missing inter-command gap")
    m["wall"]=sum(m[k] for k in RUN)
    m["reformat"]=elapsed(row["pack1"],row["pack0"])
    m["prelaunch"]=elapsed(first,row["pack1"])
    m["once"]=m["reformat"]+m["prelaunch"]
    m["charged"]=m["once"]+m["wall"]
    require(all(m[k]==row[k] for k in ("reformat","prelaunch","wall","charged"))
            and m["wall"]==elapsed(row["last"],first)
            and m["charged"]==elapsed(row["last"],row["pack0"]), "case span")
    require(min(m["reformat"],m["prelaunch"])>0, "pack order")
    if paired:
        before=elapsed(x["setup0"],row["pack0"])
        after=elapsed(row["pack1"],x["end"])
        require(before+x["wall"]+after==m["reformat"],"SP preparation boundaries")
        m["pack_edges"]=before+after
    else:
        m["pack_edges"]=0
    m["pack_cpu"]=0 if paired else m["reformat"]
    for k in RUN[:-1]+("poll_width",):
        m["pack_"+k]=pc[k]
    require(m["pack_edges"]+m["pack_cpu"]+sum(pc[k] for k in RUN[:-1])==m["reformat"],
            "pack breakdown")
    return {k:m[k] for k in ("charged","wall","once","reformat","prelaunch")+RUN+
            ("poll_width","pack_cpu","pack_edges")+tuple("pack_"+k for k in RUN[:-1]+("poll_width",))}


def summarize(rows):
    return {fn.__name__:{k:fn(r[k] for r in rows) for k in rows[0]} for fn in (min,median,mean,max)}


def score(capture):
    require(capture["status"]=="complete" and capture["phase"]=="done" and
            capture["action"]=="capture" and capture["evidence"]=="physical-capture" and
            capture["readback_verified"] and capture["sram_before"]==capture["sram_after"],
            "incomplete acquisition")
    x=capture["result"]
    require(capture["target"]==TARGET and capture["rom_zhash"]==PIN and capture["rom_bytes"]==278528
            and x["terminal"]==capture["terminal"]==TERMINAL,"wrong target")
    require(x["plan"]==PLAN and x["boot"]==dict(build="hrp28r1",memory=8388608,schema=1,cases=14)
            and x["image"]["mode"]==x["mode"]=="image_c" and x["image"]["ok"]==1
            and x["units"]=="Count" and x["timing_usable"],"wrong fixture")
    require(x["warmup_ids"]==[0,1] and x["measured_ids"]==list(range(2,14)) and
            len(x["cases"])==len(x["profiles"])==14,"wrong population")
    prices=[]
    for i,(p,r) in enumerate(zip(x["profiles"],x["cases"],strict=True)):
        require(i==r["id"]==p["id"] and p["mode"]=="image_c" and p["ok"] and
                p["boot"]==p["restored"]==x["image"]["boot"] and
                p["data"]==x["image"]["tuned"]==0xf0028 and
                p["fast_on"]>>16==p["fast_end"]>>16==0x5b06 and p["fast_off"]>>16==0x5b00 and
                r["charged"]<p["window"]<HZ,"profile")
        prices.append(decompose(r))
    pairs=[]
    for i in range(2,14,2):
        c,d=sorted((i,i+1),key=lambda n:ORDER[n])
        diff={k:prices[c][k]-prices[d][k] for k in prices[c]}
        require(diff["wall"]+diff["once"]==diff["charged"],"paired charge")
        pairs.append(dict(c=c,d=d,difference=diff))
    arms={a:summarize([prices[i] for i in range(2,14) if ORDER[i]==a]) for a in "cd"}
    paired=summarize([p["difference"] for p in pairs])
    metrics=dict(cases=14,retained=12,pairs=6,hz=HZ,checked_words=14*1792,bytes=57792)
    for arm,stats in arms.items():
        metrics.update({arm+"_"+k+"_count":v for k,v in stats["median"].items()})
    for k in paired["median"]:
        for label in ("median","min","max"):
            metrics["paired_"+k+"_"+label]=paired[label][k]
    for k in ("charged","wall","once"):
        metrics[k+"_wins"]=sum(p["difference"][k]>0 for p in pairs)
    return dict(evidence="MEASURED-PHYS",units="Count",hz=HZ,target=TARGET,source=SOURCE,
                firmware=capture["firmware"],revision=capture["revision"],rom_zhash=PIN,
                rom_bytes=capture["rom_bytes"],terminal=TERMINAL,plan=PLAN,
                arms=arms,paired=paired,pairs=pairs,metrics=metrics,
                population="0 and 1 warm, six alternating adjacent pairs, c minus d",
                decomposition=[dict(id=i,arm=ORDER[i],warmup=i<2,counts=p) for i,p in enumerate(prices)])


if __name__=="__main__":
    result=score(json.load(sys.stdin))
    output=Path(__file__).resolve().parents[3]/ROOT/"row-pair/score.json"
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(result["paired"]["median"])

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.124
