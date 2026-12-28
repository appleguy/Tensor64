"""Check the first-unretired restart contract against fault-free b01 controls."""
import argparse
import json
from pathlib import Path

from .ledger import check
from .ledger_score import load, ERRORS
from .repair import trials


def summarize(entry,reference,layer,fault):
    check(all(p[k]==r[k] for p,r in zip(entry["pi"],reference["pi"],strict=True)
              for k in ("ack","rank","cart","size","offset","source","need","prefix")),
          "retry changed an expert or a piece")
    check(all(p[k]==r[k] for p,r in zip(entry["sd"],reference["sd"],strict=True)
              for k in ("cart","sectors","lba","price")), "retry changed SD geometry")
    if fault is None:
        check(entry==reference,"changed no-fault replay")
    retry = entry.get("retry")
    high, = [x for x in entry["pi"] if x["rank"]==0 and x["offset"]==611*512]
    low = entry["pi"][high["index"]+1]
    check((high["size"],high["ack"],low["size"],low["ack"])==(28160,312576,256,340992)
          and high["joined"]<=low["issue"] and low["need"]==high["need"]
          and all(max(x["ack"] for x in entry["pi"] if x["rank"]==r)==layer.bundle
                  for r in range(4)), "PI completion crossed a gap")
    r = dict(first_head=entry["sd"][8]["head"],first_seen=entry["sd"][8]["visible"],
             high_issue=high["issue"],high_ack=high["ack"],low_join=low["joined"],low_ack=low["ack"],
             high_needed=high["need"],high_saw=high["seen"],floor=entry["end"]["minimum"],
             joined=entry["end"]["joined"],delay=entry["end"]["joined"]-reference["end"]["joined"],
             nominal_bytes=entry["end"]["sd_bytes"],attempted_write_bytes=entry["end"]["sd_bytes"])
    if retry:
        j=retry["kept"]
        sd=entry["sd"][j]
        require = entry["sd"][high["need"]-1]
        check(sd["slot"]==0 and sd["posted"]==retry["reposted"] and
              retry["reposted"] <= sd["rx_first"] <= sd["commit"] < sd["head"] <= sd["visible"]
              <= require["visible"] <= high["issue"] and
              all(p["need"]<=j or p["issue"]>=sd["visible"] for p in entry["pi"]) and
              all(x["head"]<=retry["drain"] for x in entry["sd"][:j]),
              "read of an unretired suffix")
        r.update(retry, restarted_sectors=sd["sectors"],source_sector=sd["lba"]+retry["sector"],
                 next_raw_tail=retry["tail"]-j,retry_commit=sd["commit"],retry_head=sd["head"],
                 retry_seen=sd["visible"],observed_after_retry=require["visible"],
                 attempted_write_bytes=r["nominal_bytes"]+retry["written"])
    return r


def score(root,build,stopped,stock,merged):
    raw,rows,metrics = {},{},{}
    for tag,layer,fault in trials(root):
        i=layer.number
        name=f"{tag}_{i:02}"
        source=stopped if stopped and tag=="split_nodata" else build
        entry=raw[name]=load(source,"repair_"+tag,layer,"off",fault=fault)
        reference=(stock[f"stage611_{i:02}"] if tag.startswith("split")
                   else merged[f"matched_{i:02}"])
        rows[name]=summarize(entry,reference,layer,fault)
    for k in ERRORS+["words","visits","jobs","wrap","requests","posts","joins","cmds","stops"]:
        metrics[k]=sum(d["end"][k] for d in raw.values())
    failures=[r for r in rows.values() if "kept" in r]
    metrics.update(cases=len(rows),controls=len(rows)-len(failures),recovered=len(failures),
                   crc=sum(r["reason"]==0 for r in failures),bad_writes=sum(r["errors"] for r in failures),
                   retry_write_bytes=sum(r["written"] for r in failures),
                   actual_visits=metrics["visits"]+sum(r["written"]//16 for r in failures),
                   floor=min(r["floor"] for r in rows.values()))
    pairs={}
    for i,case in ((1,"crc24"),(1,"crc25"),(1,"crc54"),(1,"crc163"),(1,"nodata"),(7,"crc25")):
        key=f"{case}_{i:02}"
        a,b=rows["split_"+key],rows["merged_"+key]
        check(a["source_sector"]==b["source_sector"],"fault sectors differ")
        pairs[key]=dict(layer=i,source_sector=a["source_sector"],
                        split_delay=a["delay"],merged_delay=b["delay"],
                        extra_delay=b["delay"]-a["delay"],extra_sectors=b["restarted_sectors"]-a["restarted_sectors"],
                        extra_writes=b["written"]-a["written"])
        metrics[key+"_extra_ticks"]=pairs[key]["extra_delay"]
    return dict(observed=raw), dict(metrics=metrics,pairs=pairs,layers=rows)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","stock","merged","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--stopped",type=Path,
                        help="corrected split missing-data case when scoring an older run")
    args=parser.parse_args()
    raw,summary=score(args.root.resolve(),args.build.resolve(),
                      args.stopped.resolve() if args.stopped else None,
                      json.loads(args.stock.read_text())["observed"],
                      json.loads(args.merged.read_text())["observed"])
    args.out.mkdir(parents=True,exist_ok=True)
    for name,value in (("events",raw),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(value,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
