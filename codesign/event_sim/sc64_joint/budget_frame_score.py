"""Verify trimmed early lists against the active Image C bus at both guest clocks."""
import json

from .. import v6_consumer_pack as pack
from .activation_score import observe
from .active_cut_score import waiting
from .budget_frame import programs, arguments, POLICIES
from .frame import files, render
from .frame_score import decode, status, timeline
from .ledger import check, ticks
from .ledger_score import ERRORS
from .projection_control import demand
from .run import read_log


def short_boundary(data, layer, rank):
    """555 + 81 and the two complete PI bands that replace the split at 611."""
    pi = [x for x in data["pi"] if x["rank"]==rank]
    source, = {x["source"]-x["offset"] for x in pi}
    check(source%512==0,"misaligned expert")
    base = source//512
    sd = data["sd"]
    k, = [i for i,x in enumerate(sd) if x["lba"]==base+111]
    j, = [i for i,x in enumerate(sd) if x["lba"]==base+555]
    a,b = sd[k:k+2]
    x,y = sd[j:j+2]
    check(k+1<layer.early<=j and
          (a["sectors"],b["sectors"],b["lba"],b["cart"])==(256,188,base+367,a["cart"]+131072)
          and (x["cart"],x["sectors"],y["cart"],y["lba"])==
              (pack.SCRATCH+555*512,81,pack.SCRATCH+636*512,base+636) and
          y["sectors"]+636==(888 if rank==3 else 775),"wrong short demand extent")
    one,two = [p for p in pi if 555*512<=p["offset"]<666*512]
    for n,p in enumerate((one,two)):
        offset = 555*512+28416*n
        check((p["cart"],p["size"],p["offset"],p["need"],p["ack"],p["prefix"])==
              (pack.SCRATCH+offset,28416,offset,j+1+n,offset+28416,0)
              and sd[j+n]["visible"]<=p["issue"] and p["seen"]>=p["need"],
              "shortened prefix lacks observed HEAD or contiguous ACK")
    check(one["joined"]<=two["issue"] and
          max(p["ack"] for p in pi if p["joined"]<=one["issue"])==555*512,
          "incomplete preceding staged bytes")
    return dict(rank=rank,base=base,hot=k,cold=j,slot=x["slot"],ordinal=layer.cursor+j+1,
                first_seen=x["visible"],second_seen=y["visible"],first_issue=one["issue"],
                second_issue=two["issue"],first_join=one["joined"],second_join=two["joined"],
                first_ack=one["ack"],second_ack=two["ack"],first_need=j+1,second_need=j+2,
                first_lead=one["issue"]-x["visible"],second_lead=two["issue"]-y["visible"],
                before_second=int(one["issue"]<y["visible"]),
                distinct=int(x["visible"]<y["visible"]))


def normalized_count(trace,window):
    i = window.layer.number
    serial = [r["end"]-r["start"] for r in window.native["prep"] if r["kind"]=="normalized"]
    moved = [int(b-a) for a,b,_,label in trace["spans"] if
             label==f"L{i} normalized input after short HEAD"]
    check(bool(moved)==window.native["moved"] and len(serial)+len(moved)==1,
          "normalization missing or duplicated")
    return (serial+moved)[0]


def layer_score(bus,w,tr):
    layer = w.layer
    n = layer.early
    early = bus["sd"][:n]
    first = bus["reads"][0]
    idle = bus["idle"][0]
    end = bus["end"]
    post,demand_post = bus["posts"][:2]
    terminal = early[-1]
    nat = w.native
    norm = normalized_count(tr,w)
    moved = ticks(norm) if nat["moved"] else 0
    skip = layer.actions[first["action"]][1]
    check(first["kind"]==2 and first["seen"]<=n and
          terminal["visible"]==idle["end"]<=demand_post["start"]
          and ((first["seen"]<n)==(idle["iterations"]>1)) and
          (not moved or (skip and first["end"]+moved<=bus["reads"][1]["start"]))
          and bool(skip)==bool(moved),"first early observation or prep branch changed")
    cuts = nat["short_keys"]
    short = [short_boundary(bus,layer,r) for r in nat["short_ranks"]]
    activations = observe(bus,layer,nat,w.origin,w.gates)
    checks = [r for r in activations if r["checked"]]
    prior = [r for r in activations if not r["checked"] and r["carried"]]
    waits = waiting(bus,layer,nat)
    parts = demand(bus,layer)
    access = [x for x in bus["pi"] if x["rank"]==4]
    start = post["end"]
    record = dict(early_sectors=sum(x["sectors"] for x in early),
                  demand_sectors=sum(x["sectors"] for x in bus["sd"][n:]),
                  original=len(bus["seams"]),cuts=len(cuts),repaid=len(short),
                  changed_preps=int(bool(moved)),prep_count=norm,prep_covered=moved,
                  skip=skip,early_miss=int(first["seen"]<n),early_reads=idle["iterations"],
                  early_planned=layer.actions[first["action"]][5],first_read=first["end"]-start,
                  early_wait=terminal["visible"]-first["end"],
                  exposed=terminal["visible"]-first["end"]-moved,
                  gap=demand_post["start"]-terminal["visible"],
                  pre_demand=demand_post["start"]-start,publication=start-post["start"],
                  prepost=post["start"],
                  demand=parts["total"],joined=end["joined"]-start,
                  initial_wait=sum(r["planned"] for r in waits),
                  observed_wait=sum(r["actual"] for r in waits),
                  checks=len(checks),hits=sum(r["carried"] for r in checks),
                  prior_carries=len(prior),prejoined=sum(r["prejoined"] for r in activations),
                  first_before_second=sum(r["before_second"] for r in short),
                  distinct=sum(r["distinct"] for r in short),
                  markers=bus["marker_clocks"]+bus["trailing_clocks"],quiet=w.quiet,
                  pi_bytes=end["words"]*2,body_bytes=sum(p["size"] for p in access),
                  **{f"d_{k}":v for k,v in parts.items() if k!="total"})
    for k in ("jobs","stops","cmds","wrap","posts","requests","polls","catchup","sd_bytes",
              "visits","words","refresh","active_pi",*ERRORS):
        record[k]=end[k]
    check(record["pre_demand"]+record["demand"]==record["joined"] and
          record["first_read"]+record["early_wait"]+record["gap"]==record["pre_demand"] and
          record["exposed"]>=0 and
          (record["early_sectors"]+record["demand_sectors"])*512==record["sd_bytes"],
          "unaccounted layer time or bytes")
    return dict(layer=layer.number,first_seen=first["seen"],expected=n,minimum=end["minimum"],
                first_margin=first["start"]-terminal["head"],keys=nat["keys"],trimmed=cuts,
                short=short,waits=waits,activations=activations,metrics=record)


def frame(bus,close,words,windows,after,tr):
    counts=status("release",close,words)
    marks,span=timeline(bus,words)
    rows=[layer_score(b,w,tr) for b,w in zip(bus,windows,strict=True)]
    stats={k:sum(x["metrics"][k] for x in rows) for k in rows[0]["metrics"]}
    stats.update({f"trace_{k}":v for k,v in counts.items()})
    stats.update(trace_skew=span,minimum=min(x["minimum"] for x in rows),
                 marker_tail=close["end"]-bus[-1]["close"]["end"]-after,after=after,
                 span=close["end"]-close["first"],planned_count=int(tr["ticks"]))
    stats["planned"]=ticks(stats["planned_count"])
    stats["step"]=stats["prepost"]+stats["publication"]+stats["joined"]+stats["quiet"]+after
    stats["slip"]=stats["step"]-stats["planned"]
    check(stats["step"]+stats["markers"]+stats["marker_tail"]==stats["span"] and
          stats["trace_dma"]==stats["trace_dat"]==stats["jobs"] and
          not stats["trace_full"] and stats["jobs"]==stats["stops"] and
          stats["cmds"]==2*stats["jobs"],"bad trace or incomplete step")
    return dict(metrics=stats,layers=rows,markers=marks)


def compare(item,base,observed,reference):
    """Pin the cold charges, every source rank and early claim to the control."""
    for x,y,b,r in zip(item["layers"],base["layers"],observed,reference,strict=True):
        a,c=x["metrics"],y["metrics"]
        cut,repaid=a["cuts"],a["repaid"]
        check(x["keys"]==y["keys"] and x["layer"]==y["layer"] and
              all(a[k]==c[k] for k in ("pi_bytes","body_bytes","jobs","wrap","posts","quiet",
                                       "prep_count")) and abs(a["publication"]-c["publication"])<=1 and
              a["early_sectors"]==c["early_sectors"]-56*cut and
              a["demand_sectors"]==c["demand_sectors"]+56*repaid and
              a["requests"]==c["requests"]-repaid and
              a["original"]+repaid==c["original"],"changed traffic outside the 56-sector cuts")
        short={s["cold"] for s in x["short"]}
        for i,(u,v) in enumerate(zip(b["sd"],r["sd"],strict=True)):
            delta=v["sectors"]-u["sectors"]
            check(u["slot"]==v["slot"] and
                  ((delta in (0,56) and u["lba"]==v["lba"] and u["cart"]==v["cart"]
                    and (not delta or (i<x["expected"] and v["sectors"]==244))) or
                   (i in short and delta==-56 and u["lba"]+56==v["lba"]
                    and u["cart"]+56*512==v["cart"])),"moved unrelated sector or destination")
        def image(z):
            resident=[(p["cart"],p["size"]) for p in z["pi"] if p["rank"]==4]
            experts=[]
            for rank in range(4):
                chunks=sorted((p["offset"],p["size"],p["source"]) for p in z["pi"] if p["rank"]==rank)
                pos=0
                for offset,size,source in chunks:
                    check(offset==pos and source==chunks[0][2]+pos,"gap or overlap in PI image")
                    pos+=size
                experts.append((chunks[0][2],pos))
            return resident,experts
        check(image(b)==image(r),"changed projection order or expert bytes")
    m=item["metrics"]
    check(m["after"]==base["metrics"]["after"],"changed final quiet interval")
    item["delta"]={k:v-base["metrics"][k] for k,v in m.items()}


def score(root,build,donors,policies):
    raw,results,metrics={}, {}, {}
    check(policies[0]==POLICIES[0],"start with the Q4-only reference")
    for donor,policy,windows,after,tr in programs(root,donors,policies):
        name=f"{donor}_{policy}"
        source,log=files(build,name,11)
        check(source.read_text()==render(windows,after),"changed stimulus")
        bus,close,words=decode(read_log(log,"FRAME_OK"),11,windows,after)
        raw[name]=dict(bus=bus,close=close,words=words)
        entry=results[name]=frame(bus,close,words,windows,after,tr)
        ref=f"{donor}_{POLICIES[0]}"
        compare(entry,results[ref],bus,raw[ref]["bus"])
        for k in ("cuts","repaid","sd_bytes","requests","early_wait","prior_carries","hits",
                  "changed_preps","trace_events","observed_wait","demand","planned","step","slip"):
            metrics[name+"_"+k]=entry["metrics"][k]
        metrics[name+"_delta"]=entry["delta"]["step"]
    runs=[x["metrics"] for x in results.values()]
    metrics.update(frames=len(runs),layers=len(runs)*12,minimum=min(r["minimum"] for r in runs))
    for k in ("jobs","stops","visits","words","wrap","posts","requests","polls",
              "trace_events","trace_states","trace_time_only","trace_markers",*ERRORS):
        metrics[k]=sum(r[k] for r in runs)
    return raw,dict(metrics=metrics,results=results)


def cli():
    args=arguments(__doc__,reduce=True)
    raw,summary=score(args.root.resolve(),args.build.resolve(),args.donors,args.policies)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,content in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(content,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
