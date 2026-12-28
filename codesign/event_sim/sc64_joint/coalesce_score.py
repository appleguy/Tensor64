"""Compare coalesced demand commands with observed unhinted stage611 controls."""
import argparse
import json
from pathlib import Path

from .coalesce import plans, job, MODES
from .ledger import check
from .ledger_score import load, ERRORS
from .staging_carry import measure


def paired(data,old,layer,control,removed):
    """Each retained ordinal must cover the same bytes as its old job or pair."""
    merged, changes = [], []
    new = data["sd"]
    oldsd = old["sd"]
    j = 0
    for i, current in enumerate(new):
        predecessor = oldsd[j]
        span = 1 + int(j+1 in removed)
        end = oldsd[j+span-1]
        check((predecessor["lba"],predecessor["cart"],sum(x["sectors"] for x in oldsd[j:j+span])) ==
              (current["lba"],current["cart"],current["sectors"]) and
              (span==1 or (end["posted"]==predecessor["posted"] and
                            end["lba"]==predecessor["lba"]+25 and
                            end["cart"]==predecessor["cart"]+25*512)),
              "non-contiguous or displaced merge")
        if span == 2:
            high, = [x for x in data["pi"] if x["need"]==i+1 and x["offset"]==611*512
                     and x["source"]==current["lba"]*512 and x["size"]==28160]
            low = data["pi"][high["index"]+1]
            check((high["ack"],low["ack"],low["size"],low["prefix"]) == (312576,340992,256,2)
                  and low["source"]+256 == high["source"] and low["need"]==high["need"] and
                  current["visible"] <= high["issue"], "staged ACK gap")
            merged.append(dict(layer=layer.number,rank=high["rank"],slot=current["slot"],
                        prior_slot=predecessor["slot"],lba=current["lba"],sectors=current["sectors"],
                        price=current["price"],prior_price=predecessor["price"]+end["price"],
                        final_write=current["commit"],head=current["head"],visible=current["visible"],
                        high_issue=high["issue"],high_join=high["joined"],low_join=low["joined"],
                        slack=high["issue"]-current["visible"],
                        service_delta=(current["head"]-current["rx_first"])-(end["head"]-predecessor["rx_first"]),
                        head_delta=current["head"]-end["head"],seen_delta=current["visible"]-end["visible"]))
        j += span
    check(j==len(oldsd) and len(removed)==len(merged) and
          data["end"]["stops"]+len(merged)==old["end"]["stops"] and not data["end"]["joins"],
          "wrong number of commands")
    for a,b in zip(data["pi"],old["pi"],strict=True):
        check(all(a[k]==b[k] for k in ("rank","source","offset","size","ack","cart","prefix")),
              "changed PI transfer")
        changes.append(a["issue"]-b["issue"])
    basic = measure(data,layer)
    base = measure(old,control)
    delta = {k:v-base[k] for k,v in basic.items()}
    check(not any(delta[k] for k in ("pi_bytes","sd_bytes","posts","demand_requests")),
          "different bytes or host work")
    return dict(original=base,merge=basic,delta=delta,boundaries=merged,
                cursor=layer.cursor,control_cursor=control.cursor,
                min_issue_delta=min(changes),max_issue_delta=max(changes))


def score(cases,build,control):
    raw,rows,totals,metrics = {},{},{},{}
    for mode,i,layer,old,removed,_ in cases:
        key = f"{mode}_{i:02}"
        data = raw[key] = load(*job(build,mode,layer))
        base = control[f"stage611_{i:02}"]
        rows[key] = paired(data,base,layer,old,removed)
    for mode in MODES:
        group = [rows[f"{mode}_{i:02}"] for i in range(1,12)]
        items = [x for row in group for x in row["boundaries"]]
        sums = {k:sum(row["delta"][k] for row in group) for k in group[0]["delta"]}
        totals[mode] = dict(sums,merged=len(items),min_slack=min(x["slack"] for x in items),
             first_start_charge=sum(x["price"] for x in items),
             pair_start_charge=sum(x["prior_price"] for x in items),
             min_fill=min(row["merge"]["floor"] for row in group),
             faster=sum(row["delta"]["joined"]<0 for row in group),
             slower=sum(row["delta"]["joined"]>0 for row in group),
             wraps=sum(row["merge"]["wrap"] for row in group),
             min_delta=min(row["delta"]["joined"] for row in group),
             max_delta=max(row["delta"]["joined"] for row in group))
        metrics.update({mode+"_"+k:v for k,v in totals[mode].items()})
    for k in ERRORS+["words","visits","jobs","wrap","requests","posts","joins","cmds","stops"]:
        metrics[k] = sum(d["end"][k] for d in raw.values())
    metrics["cases"]=len(raw)
    return dict(observed=raw), dict(metrics=metrics,totals=totals,layers=rows)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","build","control","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    events,summary=score(plans(args.root.resolve()),args.build.resolve(),
                         json.loads(args.control.read_text())["observed"])
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("events",events),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")


if __name__=="__main__":
    cli()
