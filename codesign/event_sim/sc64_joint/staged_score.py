"""Check staged list, scratch handoff and fixed-address release on the A12 b01 schedules."""
import json

from .. import v6_consumer_pack as pack
from .ledger import check, ticks
from .ledger_score import ERRORS, load
from .staging_carry import measure
from .staged import BASE, NEW, CUTS, bind_cases, job, options


def boundary(data, layer, tag):
    """Resolve each used 611 seam by its actual source, including all ring phases."""
    rows = []
    for r in range(4):
        reads = [p for p in data["pi"] if p["rank"] == r]
        early = [p for p in reads if p["prefix"] == 2]
        check(reads[-1]["ack"] == layer.bundle, "short final ACK")
        if not any(p["offset"] == 611*512 for p in reads):
            continue
        check(tag != BASE and early, "unexpected extended prefix")
        source, = {p["source"]-p["offset"] for p in reads}
        check(source % 512 == 0, "unaligned bundle base")
        s = source//512
        sd = data["sd"]
        j, = [k for k,d in enumerate(sd) if d["lba"] == s+611]
        k, = [k for k,d in enumerate(sd) if d["lba"] == s+111]
        x,y = sd[j:j+2]
        first,last = sd[k:k+2]
        end, ready = CUTS.get(tag,(636,False))
        check(k+1 < layer.early <= j and
              (first["sectors"], last["sectors"], last["lba"], last["cart"]) ==
              (256,244,s+367,first["cart"]+131072) and
              (x["cart"],x["sectors"],y["cart"],y["lba"]) ==
              (pack.SCRATCH+611*512,end-611,pack.SCRATCH+end*512,s+end) and
              y["sectors"]+end == (888 if r==3 else 775), "wrong SD boundary")
        full, high, low = [p for p in reads if 555*512 <= p["offset"] < 666*512]
        need = j+1 if end >= 666 and (ready or r==3) else j+2
        check((full["offset"], full["size"], full["prefix"], full["need"], full["ack"]) ==
              (555*512,28416,2,layer.early,312576) and
              (high["offset"],high["size"],high["cart"],high["prefix"],high["ack"]) ==
              (611*512,28160,x["cart"],0,312576) and
              (low["offset"],low["size"],low["cart"],low["prefix"],low["ack"]) ==
              (312576,256,last["cart"]+244*512-256,2,340992) and
              full["joined"] <= high["issue"] < high["joined"] <= low["issue"] and
              high["need"] == low["need"] == need and
              high["seen"] >= need and sd[need-1]["visible"] <= high["issue"] and
              sd[layer.early-1]["visible"] <= full["issue"], "wrong staged PI or ACK fence")
        # The first consecutive descriptor can be visible alone but is
        # ineffective for a complete band if the next one is required.
        rows.append(dict(layer=layer.number, rank=r, base=s, hot=k, cold=j,
                    ring=x["slot"], ordinal=layer.cursor+j+1, end=end, need=need,
                    demand_start=data["posts"][1]["start"], first_posted=x["posted"],
                    last_hot_head=last["head"], early_seen=sd[layer.early-1]["visible"],
                    full_issue=full["issue"], full_join=full["joined"],
                    first_rx=x["rx_first"], first_ack=x["ack"], first_commit=x["commit"],
                    first_head=x["head"], first_seen=x["visible"],
                    next_head=y["head"], next_seen=y["visible"],
                    need_seen=sd[need-1]["visible"], seen=high["seen"],
                    high_issue=high["issue"], high_join=high["joined"], high_ack=high["ack"],
                    low_issue=low["issue"], low_join=low["joined"], low_ack=low["ack"],
                    first_alone=int(x["visible"] < y["visible"]),
                    need_one=int(need==j+1), issued_before_second=int(high["issue"]<y["visible"]),
                    early_first=int(full["joined"]<y["visible"]),
                    first_gap=x["head"]-x["commit"], next_gap=y["head"]-y["commit"],
                    first_to_next=y["visible"]-x["visible"],
                    slack=high["issue"]-sd[need-1]["visible"],
                    signed_slack=high["issue"]-y["visible"]))
    return rows


def detail(data, layer, duration, tag):
    check(not data["end"]["joins"] and data["end"]["stops"] == len(data["sd"]) and
          all(x["commit"] < x["head"] for x in data["sd"]), "not a stock retirement")
    info = measure(data,layer)
    boundaries = boundary(data,layer,tag)
    first = data["posts"][0]["end"]
    r = data["reads"][0]
    n = layer.early
    info.update(early_polls=data["idle"][0]["iterations"],
                expected_polls=layer.actions[r["action"]][5],
                early_hold=data["sd"][n-1]["visible"]-r["start"],
                early_sd=sum(x["sectors"]*512 for x in data["sd"][:n]),
                demand_sd=sum(x["sectors"]*512 for x in data["sd"][n:]),
                early_used=sum(p["size"] for p in data["pi"] if p["prefix"]==2),
                early_111=sum(x["sectors"]==111 for x in data["sd"][:n]),
                early_244=sum(x["sectors"]==244 for x in data["sd"][:n]),
                early_256=sum(x["sectors"]==256 for x in data["sd"][:n]),
                short_jobs=sum(x["sectors"]==25 for x in data["sd"][n:]),
                head_error=info["early_head"]-duration,
                planned_join=layer.reference[-1][1]-layer.reference[0][1],
                expected_demand=ticks(layer.counts),
                active_demand=info["demand_total"],
                final_seen=data["sd"][-1]["visible"]-first,
                hold_end=data["end"]["end"]-first,
                fragments=len(data["pi"]), seams=len(boundaries),
                under_pi=data["end"]["under_pi"])
    for name in ("first_alone","need_one","issued_before_second","early_first"):
        info[name] = sum(b[name] for b in boundaries)
    return info, boundaries


def score(build,tasks):
    check((BASE,0) in tasks and (NEW,1) in tasks, "include both slot controls")
    raw, rows, seams, totals = {}, {}, {}, {}
    for (tag,i),(layer,duration) in tasks.items():
        name = f"{tag}_{i:02}"
        data = raw[name] = load(*job(build,tag,layer))
        rows[name], seams[name] = detail(data,layer,duration,tag)
    metrics = dict(cases=len(tasks))
    for k in ERRORS+["words","visits","requests","jobs","posts","joins","wrap","stops","cmds"]:
        metrics[k] = sum(d["end"][k] for d in raw.values())
    for policy in dict.fromkeys(t for t,_ in tasks):
        group = [rows["aligned-fused_00"],*[rows[f"{policy}_{i:02}"] for i in range(1,12)]]
        tally = {k:sum(row[k] for row in group) for k in group[0]}
        tally["margin"] = min(row["margin"] for row in group)
        tally["floor"] = min(row["floor"] for row in group)
        tally["max_abs_head_error"] = max(abs(row["head_error"]) for row in group)
        boundaries = [b for i in range(1,12) for b in seams[f"{policy}_{i:02}"]]
        for label,field in (("issue_slack","slack"),("next_slack","signed_slack")):
            values = [b[field] for b in boundaries]
            tally["min_"+label] = min(values, default=0)
            tally["max_"+label] = max(values, default=0)
        tally["early_poll_changes"] = sum(row["early_polls"] != row["expected_polls"]
                                          for row in group)
        totals[policy] = tally
        label = policy.replace("-","_")
        metrics.update({label+"_"+k:v for k,v in tally.items()})
    delta = {}
    for policy in totals:
        if policy == BASE:
            continue
        control = BASE if policy == NEW else NEW
        d = delta[policy] = {k:v-totals[control][k] for k,v in totals[policy].items()}
        check(not d["pi_bytes"] and (policy == NEW or not (d["sd_bytes"] or d["fragments"])),
              "work changed at paired cut")
        change = [rows[f"{policy}_{i:02}"]["joined"]-rows[f"{control}_{i:02}"]["joined"]
                  for i in range(1,12)]
        check(sum(change) == d["joined"], "inconsistent paired result")
        d.update(layer_ticks=change, controls=control,
                 better=sum(x<0 for x in change), worse=sum(x>0 for x in change))
    return dict(observed=raw),dict(metrics=metrics,totals=totals,delta=delta,layers=rows,seams=seams)


def cli():
    args = options(__doc__, output=True)
    tasks = bind_cases(args.root.resolve(), args.policies)
    events, summary = score(args.build.resolve(),tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    for name,data in (("events",events),("summary",summary)):
        with (args.out/(name+".json")).open("x") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")


if __name__ == "__main__":
    cli()
