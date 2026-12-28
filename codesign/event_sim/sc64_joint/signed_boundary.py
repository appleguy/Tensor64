"""Which first demand completions actually release a PI read in the b01 signed logs?"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .ledger import check


def first_access(frame, rank):
    """Locate a cut by source and scratch address, never by list position."""
    reads = [p for p in frame["pi"] if p["rank"] == rank]
    base, = {p["source"] - p["offset"] for p in reads}
    check(base % 512 == 0 and reads[-1]["ack"] in (1332*512, 1518*512), "unexpected bundle")
    high = next(p for p in reads if not p["prefix"])
    check(high["offset"] % 512 == 0, "unaligned cut")
    cut = high["offset"] // 512
    sd = frame["sd"]
    j, = [i for i, x in enumerate(sd)
          if x["lba"]*512 == high["source"] and x["cart"] == high["cart"]]
    a, b = sd[j:j+2]
    check(a["lba"] == base//512 + cut and a["lba"] + a["sectors"] == b["lba"] and
          (a["slot"]+1)%64 == b["slot"], "nonadjacent pair")
    for job in (a, b):
        check(job["ack"] <= job["commit"] < job["head"] <= job["visible"], "bad commit order")
    need = j + 1 + int(a["sectors"]*512 < high["size"])
    check(need == high["need"] <= high["seen"] and
          sd[need-1]["visible"] <= high["issue"] <= high["launch"] <= high["joined"],
          "released before required status")
    alone = a["visible"] < b["visible"]
    before = high["issue"] < b["visible"]
    check(before == (high["seen"] < j+2), "seen HEAD differs from sampled time")
    return dict(cut=cut, sectors=a["sectors"], following=b["sectors"], slot=a["slot"],
                bundle=reads[-1]["ack"]//512, rank=rank, base=base//512,
                first_need=int(need == j+1), first_alone=int(alone), issued_before_next=int(before),
                launched_before_next=int(high["launch"] < b["visible"]),
                joined_before_next=int(high["joined"] < b["visible"]),
                launched_before_retirement=int(high["launch"] < b["head"]),
                seen=high["seen"], need=need, bytes=high["size"], ack=high["ack"],
                dma=a["ack"], commit=a["commit"], idle=a["idle"], head=a["head"],
                first_seen=a["visible"], second_head=b["head"], second_seen=b["visible"],
                second_commit=b["commit"], issue=high["issue"], launch=high["launch"],
                joined=high["joined"], lead=high["launch"]-b["visible"],
                commit_lead=high["launch"]-b["commit"])


def summarize(rows):
    result = {key:sum(row[key] for row in rows) for key in (
        "first_need", "first_alone", "issued_before_next", "launched_before_next",
        "launched_before_retirement", "joined_before_next")}
    result.update(count=len(rows), first_late=sum(r["commit"]>r["idle"] for r in rows),
                  wrap=sum(r["slot"] == 63 for r in rows),
                  min_lead=min(r["lead"] for r in rows), max_lead=max(r["lead"] for r in rows),
                  min_commit_lead=min(r["commit_lead"] for r in rows),
                  before_second_commit=sum(r["commit_lead"] < 0 for r in rows))
    return result


def score(events):
    groups = defaultdict(list)
    rows = []
    totals = {}
    for case, data in sorted(events.items()):
        check(len(data["bus"]) == 12, "incomplete frame")
        local = []
        for layer, bus in enumerate(data["bus"]):
            for rank in range(4):
                item = dict(case=case, layer=layer, **first_access(bus, rank))
                local.append(item)
                groups[(item["cut"], item["sectors"])].append(item)
        totals[case] = summarize(local)
        rows.extend(local)
    check(len(events) == 4, "expected two paired schedules")
    stats = {f"cut_{cut}_job_{n}":summarize(items) for (cut,n),items in sorted(groups.items())}
    metrics = summarize(rows)
    for k, group in stats.items():
        for name in ("count", "first_need", "first_alone", "launched_before_next",
                     "before_second_commit", "joined_before_next", "min_lead"):
            metrics[k+"_"+name] = group[name]
    return dict(metrics=metrics, by_cut=stats, by_case=totals, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("events",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    data = score(json.loads(args.events.read_text()))
    with args.out.open("x") as dest:
        json.dump(data,dest,indent=2)
        dest.write("\n")
    print(json.dumps(data["by_cut"]))
