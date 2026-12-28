"""Find A12 decisions where a live SD status would change the next transfer."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path

from .ledger import check,ticks
from .signed_handoff import schedules,bind,program,files
from .frame import Window
from .landing_frame import reserve
from .prefetch import prefetch


def statuses(w,bus):
    """Pair real non-idle reads by their host operation, never by value."""
    layer=w.layer
    reads={(w.origin+ticks(x["start"]),w.origin+ticks(x["end"])):x["head"]-layer.cursor
           for x in w.native["head_reads"]}
    differences=[]
    for sample in bus["reads"]:
        action=sample["action"]
        if sample["kind"]!=1:
            continue
        planned=reads[layer.reference[action]]
        if sample["seen"]==planned:
            continue
        delay=next((r for r in bus["reads"] if r["action"]>action),None)
        stop=delay["action"] if delay else len(layer.actions)
        before=[x for x in bus["pi"] if x["action"]<action]
        following=[x for x in bus["pi"] if action<x["action"]<=stop]
        prior=next((x for x in reversed(before) if x["rank"]<4),None)
        candidate=next((x for x in bus["pi"] if x["action"]>action),None)
        waiting=delay if delay and delay["kind"]==4 else None
        disputed=bus["sd"][min(sample["seen"],planned)]
        differences.append(dict(layer=layer.number,action=action,start=sample["start"],
             returned=sample["returned"],stop=sample["end"],planned=planned,seen=sample["seen"],
             head=disputed["head"],slot=disputed["slot"],posted=disputed["posted"],
             previous=prior["index"] if prior else None,following=[x["index"] for x in following],
             target=candidate["index"] if candidate else None,need=candidate["need"] if candidate else None,
             next_event=layer.actions[action+1][0],catchup=waiting))
    return differences


def witnesses(root,prior):
    raw=json.loads((prior/"events.json").read_text())
    for d,m,s,tr,layers in schedules(root):
        key=d+"_"+m
        windows=bind(s,tr,layers,d)
        bus=raw[key]["bus"]
        delta=[r for w,b in zip(windows,bus,strict=True) for r in statuses(w,b)]
        check(sum(b["end"]["catchup"] for b in bus)==sum(r["catchup"] is not None for r in delta),
              "unaccounted reactive status")
        yield key,s,tr,windows,raw[key],delta


def solve(w,donor,feedback=None):
    """Bind the same placement and calibrated costs as the packed guest."""
    from .signed_handoff import e
    p=e.p
    x=w.native
    i=w.layer.number
    down=e.DOWNS[i]
    owners=tuple(map(tuple,x["prefix_owners"]))
    depths=tuple(map(len,owners))
    release="stage611" if i else "taper888-fused"
    bound=p.v6c.bind_staging(owners,release,tuple(x["short_ranks"]))
    service,=[s for row in p.STATE["donors"] if (s:=p.trial.idle.prices(row,"phase")[0]).name==donor]
    channel=p.tariff_service(service,down,111,depths,0,native=True,release=bound)
    placement,plan=p.px.v6c_transfers(down,owners,release=bound)
    mask=p.px.bridge_mask(plan,0)
    data=e.STATE
    physical=data["physical"]
    consumer=e.broad.bank_prices(physical["active"],"signed-d",signed=physical["signed"])
    timing=consumer(p.trial.fit(p.STATE["range_ledger"],continuous=True),down)
    prep=e.prep_plan(data["decode"],"ringvalue611")[0](down)
    probe=p.SplitProbe(**data["split_clock"]["nominal"],band=None) if down==420 else None
    split=p.splits(depths)[x["first_demand"]%64]
    out=p.simulate(channel,depths,p.Policy(longer=True,rank_mask=15),
                   placement=placement,packed=plan,redispatch=True,split=split,
                   timing=timing,bridge=p.RankBridge(mask=mask) if mask else None,
                   prep=prep,row_probe=probe,detail=True,read_head=feedback)
    out["demand_dat"]=[channel.dat[r*10+j] for r,d in enumerate(depths) for j in range(10-d)]
    out["visibility"]=channel.visibility
    stats=(out["ticks"],(),out["stats"].get("terminal_window",0))
    replay=e.broad.native_trace(stats,out,down,e.SOURCES[i],x["service_keys"],depths,
                                x["first_early"],x["early_jobs"],owners,release=bound)
    replay=json.loads(json.dumps(replay))
    replay["keys"]=x["keys"]
    if feedback is None:
        for key,value in replay.items():
            check(value==x[key],f"incorrect guest binding {i} {key}")
    return dict(x,**replay)


def observed(w,b,*,end=None):
    """Return demand-only reads, excluding the fixed-order fallback."""
    n=w.layer.early
    refs={(w.origin+ticks(x["start"]),w.origin+ticks(x["end"])):x["kind"]
          for x in w.native["events"] if x["kind"].startswith("read_")}
    def reason(r):
        if r["kind"]==2:
            return "idle"
        name=refs[w.layer.reference[r["action"]]]
        return "consume" if name=="read_gate" else name.removeprefix("read_")
    return [(reason(r),r["tail"]-n,r["seen"]-n) for r in b["reads"]
            if r["action"]>b["posts"][1]["action"] and r["kind"]!=4 and
            (end is None or r["action"]<end)]


class Feed:
    def __init__(self,rows,*,resume=False):
        self.rows=rows
        self.index=0
        self.resume=resume

    def __call__(self,reason,ready,sent):
        if self.resume and self.index==len(self.rows):
            return None
        check(self.index<len(self.rows),"missing observed HEAD")
        kind,tail,head=self.rows[self.index]
        check(reason==kind and sent==tail and ready<=head<=tail,
              f"guest path changed at {self.index}: {reason} {ready} {sent} vs {kind} {head} {tail}")
        self.index+=1
        return head

    def complete(self):
        check(self.index==len(self.rows),"unused observed HEAD")


def revised(windows,events,tr,d):
    """Resolve a stale read, then continue the normal guest from that branch."""
    cases=[(i,r["action"]) for i,b in enumerate(events["bus"]) for r in b["reads"]
           if r["kind"]==4]
    (i,stop),=cases
    w=windows[i]
    old=w.native
    # The live bench already recomputes each idle loop. Keep its original
    # nominal Count endpoints for rounding. Feed back non-idle reads only
    # to construct the branch, then verify *all* reads on the new pins.
    samples=observed(w,events["bus"][i],end=stop)
    feed=Feed([x for x in samples if x[0]!="idle"],resume=True)
    def prior(reason,ready,sent):
        return None if reason=="idle" else feed(reason,ready,sent)
    solve(w,d)
    replay=solve(w,d,prior)
    feed.complete()
    # A serial Q6 consumer can switch between carry and synchronous PI.
    # Preserve the already charged projection and quiet intervals.
    check(not w.gates and not old["activation_enabled"] and
          replay["terminal_window"]==old["terminal_window"] and
          replay["count"]-replay["pi"][-1]["joined"]==old["count"]-old["pi"][-1]["joined"],
          "different activation, landing or terminal branch")
    row=tr["layers"][i]
    lay=prefetch(replay,row,tr)
    previous=int(tr["layers"][i-1]["expert"]+windows[i-1].native["pi"][-1]["joined"])
    post,=[int(a) for a,b,_,label in tr["spans"] if label==f"L{i} list publication"]
    now=reserve(Window(lay,replay,ticks(int(row["expert"]-post)),{},ticks(post-previous)),previous,tr)
    check(now.layer.descriptors==w.layer.descriptors and now.layer.fragments==w.layer.fragments and
          now.native["reserved"]==old["reserved"] and now.quiet==w.quiet and
          now.layer.actions[:stop]==w.layer.actions[:stop],"stimulus changed before stale read")
    return [*windows[:i],now,*windows[i+1:]],i,stop


def stimulus(build,series,windows,key,*,create=False):
    head,_,_=files(build,*key.split("_"))
    new=build/f"feedback_{key}.frame"
    log=build/f"feedback_{key}.log"
    check(head.read_text()==series.render(),"readout input changed")
    data=program(series,windows)
    if create and not new.exists():
        with new.open("x") as out:
            out.write(data)
    check(new.read_text()==data,"feedback input changed")
    return head,new,log


def run(root,prior,build):
    for key,s,tr,windows,ev,delta in witnesses(root,prior):
        if not any(x["catchup"] for x in delta):
            continue
        changed,i,j=revised(windows,ev,tr,key.split("_")[0])
        head,new,log=stimulus(build,s,changed,key,create=True)
        print(key,i,j,flush=True)
        line=shlex.join(["./Vtb_chip","+DIGEST=/dev/null","+LIMIT=300000000",
                         "+STRIPS="+head.name,"+HANDOFF="+new.name])
        cmd=(f"ulimit -c 0; set -C; if test ! -f {log.name}; then {line} >{log.name} 2>&1 || exit 1; fi; "
             f"awk '/^LEDGER_OK$/ {{n++}} /^HANDOFF_OK$/ {{ok++}} "
             f"END {{exit !(n==12 && ok==1)}}' {log.name}")
        subprocess.run(["fleet-ssh","-C",str(build),"mac.local",cmd],check=True)


def verify(w,b,donor):
    """Collapse idle repetitions, then check every substantive guest action."""
    samples=observed(w,b)
    feed=Feed(samples)
    guest=solve(w,donor,feed)
    feed.complete()
    def sequence(x):
        return [(q["kind"],q.get("args"),q["end"]-q["start"])
                for q in x["events"] if q["kind"] not in ("idle","unattributed_host")]
    check(sequence(w.native)==sequence(guest) and b["end"]["catchup"]==0,
          "guest moved a non-idle decision")
    cursor=w.layer.cursor
    pi=[p for p in b["pi"] if p["rank"]!=4]
    def signature(p):
        return tuple(p[k] for k in ("band","part","overlap","slot","dest","required_head"))
    for plan,r,p in zip(w.native["pi"],guest["pi"],pi,strict=True):
        check(signature(plan)==signature(r) and
              (r["head"]-cursor,r["required_head"]-cursor,r["ack"],r["cart"],r["size"],
               r["file_byte_offset"],r["rank"])==
              (p["seen"],p["need"],p["ack"],p["cart"],p["size"],p["source"],p["rank"]),
              "guest would change PI or byte ACK")
    for plan,p,q in zip(w.native["publications"],guest["publications"],b["posts"][1:],strict=True):
        check((p["band"],p["head"]-cursor,p["tail_before"]-cursor,p["tail_after"]-cursor)==
              (plan["band"],q["seen"],q["first"],q["tail"]) and p["release"]==plan["release"],
              "guest changed list order")
    return dict(layer=w.layer.number,reads=len(samples),idle=sum(x[0]=="idle" for x in samples),
                checked_pi=len(pi),posts=len(guest["publications"]),
                original_count=w.native["count"],observed_count=guest["count"])


def transition(before,after,old,new,i,j):
    """First intervention follows the same real read. No new service prices."""
    original=before["bus"][i]
    current=after["bus"][i]
    check(before["head"]==after["head"] and before["bus"][:i]==after["bus"][:i] and
          original["start"]==current["start"],"different initial memory history or phase")
    for k in ("posts","pi","reads","idle"):
        def prefix(x):
            return [r for r in x[k] if r["action"]<j]
        check(prefix(original)==prefix(current),"different observed prefix")
    prior,=[r for r in original["reads"] if r["action"]==j-1]
    wait,=[r for r in original["reads"] if r["action"]==j and r["kind"]==4]
    again,=[r for r in current["reads"] if r["action"]==j and r["kind"]==1]
    target,=[p for p in original["pi"] if p["action"]==j]
    actual=current["pi"][target["index"]]
    need=target["need"]
    cmd=original["sd"][need-1]
    check(cmd["head"]==current["sd"][need-1]["head"] and
          prior["seen"]<need<=wait["seen"] and prior["returned"]<cmd["head"]<=again["start"] and
          again["seen"]>=need and again["end"]<=actual["issue"] and
          target["issue"]==wait["end"],"changed branch or missing true HEAD")
    changes=[]
    for a,b in zip(old[i].native["pi"],new[i].native["pi"],strict=True):
        if a["overlap"]!=b["overlap"]:
            changes.append(dict(band=a["band"],rank=a["rank"],part=a["part"],
                                before=a["overlap"],after=b["overlap"],size=a["size"]))
    check(all(x.layer.descriptors==y.layer.descriptors and x.layer.fragments==y.layer.fragments
              for x,y in zip(old,new,strict=True)),"different card or consumer")
    def time(b):
        return b["close"]["end"]-b["start"]["origin"]
    return dict(layer=i,action=j,need=need,previous=prior,wait=wait,read=again,sd=cmd,changes=changes,
                target=target,actual=actual,layer_delta=time(current)-time(original),
                remaining_delta=sum(time(a)-time(b) for a,b in
                                    zip(after["bus"][i+1:],before["bus"][i+1:],strict=True)),
                total_delta=after["final"]["at"]-before["final"]["at"])


def score(root,prior,build):
    from .run import read_log
    from .signed_handoff_score import check_case,pair,compare_payload
    results=json.loads((prior/"summary.json").read_text())["results"]
    new_logs,verified,differences,updates={},{},{},{}
    for key,s,tr,windows,base,delta in witnesses(root,prior):
        d=key.split("_")[0]
        differences[key]=delta
        current=base
        if any(x["catchup"] for x in delta):
            revised_windows,i,j=revised(windows,base,tr,d)
            _,_,log=stimulus(build,s,revised_windows,key)
            item,current=check_case(read_log(log,"HANDOFF_OK"),s,tr,revised_windows)
            changes=transition(base,current,windows,revised_windows,i,j)
            check(changes["layer_delta"]+changes["remaining_delta"]==
                  changes["total_delta"]==item["metrics"]["elapsed"]-results[key]["metrics"]["elapsed"]
                  and compare_payload(current["bus"],revised_windows)==compare_payload(base["bus"],windows),
                  "changed payload or unpaid elapsed time")
            results[key]=item
            updates[key]=changes
            new_logs[key]=current
            windows=revised_windows
        verified[key]=[verify(w,b,d) for w,b in zip(windows,current["bus"],strict=True)]
    rows=[r for x in verified.values() for r in x]
    metrics={k:sum(r[k] for r in rows) for k in ("reads","idle","checked_pi","posts")}
    metrics.update(layers=len(rows),original_differences=sum(map(len,differences.values())),
                   revisions=len(updates),catchup=sum(s["metrics"]["catchup"] for s in results.values()))
    for k,v in updates.items():
        metrics[k+"_delta"]=v["total_delta"]
    paired={}
    for d in ("resident1","resident6"):
        paired[d]=pair(results[d+"_all"],results[d+"_phase"])
        for field in ("readout","decode","elapsed","planned","early_wait","demand","sd_sectors"):
            metrics[d+"_"+field]=paired[d]["delta"][field]
    return new_logs,dict(metrics=metrics,observations=verified,original=differences,
                         changes=updates,paired=paired)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","prior","build"):
        p.add_argument(k,type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--score",type=Path)
    args=p.parse_args()
    paths=args.root.resolve(),args.prior.resolve(),args.build.resolve()
    if args.run:
        run(*paths)
    else:
        raw,summary=score(*paths)
        args.score.mkdir(parents=True,exist_ok=True)
        for k,value in (("events",raw),("summary",summary)):
            with (args.score/(k+".json")).open("x") as f:
                json.dump(value,f,separators=(",",":"))
                f.write("\n")


if __name__=="__main__":
    cli()
