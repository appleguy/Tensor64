"""Check V6AD gate decisions, pin visibility and final ACK against the paired A12 export."""
import argparse
import json
from pathlib import Path

from .activation import cases, PAIRED
from .ledger import check, ticks, stem
from .ledger_score import ERRORS, load
from .prep import e, job, prefetch


def check_trace(native,layer,origin,trace,tag,donor="resident1"):
    i = layer.number
    row = trace["layers"][i]
    check((trace["policy"],trace["arm"],trace["id"],trace["step"],trace["hz"]) ==
          (tag,e.KEY.format(donor)+"/"+tag,"b01",1,46875000) and
          row["expert_end"]-row["expert"]==native["count"] and
          prefetch.prefetch(native,row,trace,fallback_period=layer.period)==layer,
          "different A12 witness")
    gates = [x for x in trace["spans"] if x[3].startswith(f"L{i} Observed HEAD ")
             and x[3].endswith(" before down activation")]
    mapped = {}
    for event,span in zip((x for x in native["events"] if x["kind"]=="read_gate"),gates,strict=True):
        a,b = event["start"],event["end"]
        need = event["required_head"]
        sample, = [x for x in native["head_reads"] if (x["start"],x["end"])==(a,b)]
        check(span[:2]==[a+row["expert"],b+row["expert"]] and
              span[3]==f"L{i} Observed HEAD {sample['head']} / need {need} before down activation"
              and event["clock"]=="read_consume","inconsistent planned observation")
        j, = [k for k,t in enumerate(layer.reference) if t==(origin+ticks(a),origin+ticks(b))]
        gate = max((x for x in native["events"] if x["kind"]=="gate" and x["end"]<=a),
                   key=lambda x:x["end"])
        rank, = gate["args"]
        check(layer.actions[j][0]==1 and rank not in mapped,"duplicate or non-status gate")
        mapped[rank] = dict(action=j,need=need-layer.cursor,expected=sample["head"]-layer.cursor,
                            entry=ticks(a)-ticks(gate["end"]))
    return mapped


def prior_launch(layer,native,origin,j,sample,sd,need,carried):
    """A ready consume read can authorize a carry without another gate probe."""
    start,end = layer.reference[j]
    previous, = [x for x in native["head_reads"] if
                 (origin+ticks(x["start"]),origin+ticks(x["end"]))==(start,end)]
    expected = previous["head"]-layer.cursor
    enabled = native.get("activation_enabled",True)
    ready = sample["seen"]>=need
    check(layer.actions[j][0]==1 and sample["action"]==j and sample["kind"]==1 and
          (expected>=need)==ready==(sd["visible"]<=sample["end"]) and
          carried==(enabled and ready),
          "different prior-read activation decision")
    return dict(predicted=expected,seen=sample["seen"],read=sample["start"],
                returned=sample["returned"],complete=sample["end"],
                obs_slack=sample["start"]-sd["head"])


def observe(data,layer,native,origin,gates):
    rows = []
    for rank in range(4):
        first, = [x for x in data["pi"] if x["rank"]==rank and x["offset"]==888*512]
        part, = [x for x in native["pi"] if x["band"]==rank*28+16 and x["part"]==0]
        act, = [x for x in native["prep"] if x["kind"]=="down_activation" and x["rank"]==rank]
        gate, = [x for x in native["events"] if x["kind"]=="gate" and x["args"]==[rank]]
        p = first["action"]
        need = first["need"]
        sd = data["sd"][need-1]
        carried = part["overlap"]=="activation"
        prejoined = part["joined"]<=gate["start"]
        checked = rank in gates
        check(native.get("activation_enabled",True) or not (checked or carried),
              "activation carry disabled by policy")
        check(first["size"]==part["size"] and first["ack"]==888*512+part["size"] and
              part["required_head"]==need+layer.cursor and part["size"] in (18944,26880)
              and not (prejoined and checked), "wrong down piece")
        row = dict(rank=rank,size=part["size"],need=need,posted=sd["posted"],head=sd["head"],
                   visible=sd["visible"],issue=first["issue"],joined=first["joined"],
                   ack=first["ack"],start=first["launch"],end=first["end"],
                   carried=carried,prejoined=prejoined,checked=checked)
        if prejoined:
            rows.append(row)
            continue
        if checked:
            g = gates[rank]
            j = g["action"]
            sample, = [x for x in data["reads"] if x["action"]==j and x["kind"]==1]
            before = max(x["seen"] for x in data["reads"] if x["end"]<=sample["start"])
            base = sample["start"]-g["entry"]
            ready = sample["seen"]>=need
            check(need==g["need"] and sd["posted"]<=base and j<p and
                  sample["end"]<=first["issue"] and before<need and
                  ready==(g["expected"]>=need)==carried and
                  ready==(sd["visible"]<=sample["end"]),"changed gate outcome")
            row.update(last=before,predicted=g["expected"],seen=sample["seen"],
                       read=sample["start"],returned=sample["returned"],complete=sample["end"],
                       obs_slack=sample["start"]-sd["head"])
        else:
            j=max(k for k,t in enumerate(layer.reference) if t[1]<=origin+ticks(gate["start"]))
            sample, = [x for x in data["reads"] if x["action"]==j and x["kind"]==1]
            base=sample["end"]+origin+ticks(gate["end"])-layer.reference[j][1]
            row.update(prior_launch(layer,native,origin,j,sample,sd,need,carried))
        ack=max((x["ack"] for x in data["pi"] if x["rank"]==rank and x["joined"]<=base),default=0)
        check(ack==888*512 and base<=first["issue"],"noncontiguous gate ACK")
        row.update(gate=base,gate_to_ack=first["joined"]-base,prior_ack=ack,
                   ready_at_gate=sd["head"]<=base)
        if carried:
            lo,hi = [first["issue"]+ticks(t)-ticks(part["issue"]) for t in part["activation"]]
            check(first["issue"]>=sample["end"] and sample["seen"]==first["seen"] and
                  first["launch"]<=lo<hi<=first["joined"] and
                  first["joined"]==max(first["issue"]+layer.actions[p][3],
                                       first["end"]+layer.actions[p][6]),
                  "invalid activation gate PI overlap")
            row.update(activation_start=lo,activation_end=hi,
                       overlap=max(0,min(hi,first["end"])-max(lo,first["launch"])),
                       wire_later=first["end"]-hi,after_wire=first["joined"]-first["end"])
        rows.append(row)
    return rows

def score(root,build):
    raw, layers, metrics, totals = {},{}, {},{}
    folder = root/"early/folded/slots/prep/carry/activation/paired"
    traces = {tag:json.loads((folder/f"trace-a12-{tag}.json").read_text()) for tag in PAIRED}
    for tag,i,name,layer,native,origin in cases(root):
        gates=check_trace(native,layer,origin,traces[tag],tag)
        key = f"{name}_{i:02}"
        args = job(build,name,layer)
        check((build/(stem(*args[1:])+".layer")).read_text()==layer.render(),"changed native input")
        if key not in raw:
            raw[key] = load(*args)
        data = raw[key]
        end = data["end"]
        rows = observe(data,layer,native,origin,gates)
        item = layers.setdefault(tag,{})[i] = dict(rows=rows,key=key,planned=native["count"],
                  polls=end["polls"],joined=end["joined"],visible=end["visible"],head=end["head"])
        base = layers["hot611"][i]
        ref = raw[base["key"]]
        for field,fields in (("pi",("rank","cart","size","source","ack","need")),
                             ("sd",("lba","cart","sectors","slot")),
                             ("posts",("tail","first"))):
            check(all(all(a[k]==b[k] for k in fields) for a,b in
                      zip(data[field],ref[field],strict=True)),"different transfer sequence")
        item.update(saved=base["joined"]-item["joined"],expected_saving=base["planned"]-item["planned"],
                    poll_delta=item["polls"]-base["polls"])
        for x,b in zip(rows,base["rows"],strict=True):
            check(x["prejoined"]==b["prejoined"],"different pending set")
            if not x["prejoined"]:
                x["local_saved"] = b["gate_to_ack"]-x["gate_to_ack"]
    for tag,group in layers.items():
        entries = list(group.values())
        allrows = [x for row in entries for x in row["rows"]]
        pending = [x for x in allrows if not x["prejoined"]]
        probes = [x for x in pending if x["checked"]]
        hits = [x for x in pending if x["carried"]]
        check(len(allrows)==48 and (not probes or len(probes)==len(pending)),"missing gate")
        total = totals[tag] = {k:sum(row[k] for row in entries)
             for k in ("polls","joined","visible","head","saved","expected_saving","poll_delta")}
        total.update(prejoined=48-len(pending),checks=len(probes),hits=len(hits),
                     full_head_matches=sum(x["seen"]==x["predicted"] for x in probes),
                     min_hit_margin=min((x["obs_slack"] for x in hits),default=0),
                     min_miss_margin=min((-x["obs_slack"] for x in probes if not x["carried"]),default=0),
                     q4=sum(x["size"]==18944 for x in hits),q6=sum(x["size"]==26880 for x in hits),
                     carried_bytes=sum(x["size"] for x in hits),
                     observed_overlap=sum(x["overlap"] for x in hits),
                     wire_later=sum(x["wire_later"]>0 for x in hits),
                     local_saved=sum(x["local_saved"] for x in pending),
                     carried_saved=sum(x["local_saved"] for x in hits),
                     fallback_saved=sum(x["local_saved"] for x in probes if not x["carried"]),
                     faster=sum(x["saved"]>0 for x in entries),
                     slower=sum(x["saved"]<0 for x in entries),
                     minimum=min(raw[x["key"]]["end"]["minimum"] for x in entries))
        total["reabsorbed"]=total["local_saved"]-total["saved"]
        total["tail_to_end"]=sum(x["joined"]-raw[x["key"]]["posts"][0]["end"] for x in entries)
        for prefix,size in (("q4",18944),("q6",26880)):
            same=[x for x in hits if x["size"]==size]
            total[prefix+"_local_saved"]=sum(x["local_saved"] for x in same)
            total[prefix+"_wire_delta"]=sum(x["wire_later"] for x in same)
            total[prefix+"_checks"]=sum(x["size"]==size for x in probes)
        for k in ("requests","jobs","stops","posts","wrap","words","visits","joins","sd_bytes"):
            total[k]=sum(raw[x["key"]]["end"][k] for x in entries)
        metrics.update({tag+"_"+k:v for k,v in total.items()})
    for k in ("words","visits","jobs","requests","stops","wrap","posts",*ERRORS):
        metrics[k]=sum(d["end"][k] for d in raw.values())
    metrics.update(cases=len(raw),calendars=sum(map(len,layers.values())))
    return dict(observed=raw),dict(metrics=metrics,totals=totals,layers=layers)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    raw,summary = score(args.root.resolve(),args.build.resolve())
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
