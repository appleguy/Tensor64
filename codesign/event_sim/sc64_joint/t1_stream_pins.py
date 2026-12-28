"""Drive a mixed compact wave on the stock eight-word Image C pin bench."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .ledger import check
from .paced import schedule
from .replay_run import run
from .replay_score import decode, describe, records
from .t1_stream import Lease, SIZE, plan


MODES = ("ordered","both","cut","resident","resident_phase","one_more")


def studies(scored, timed):
    costs = timed["cases"]["legacy_paced"]["service_clocks"]
    for mib in ("48","56"):
        sample = scored["scenarios"][mib]["sample"]
        leases = [Lease(**l) for l in sample["leases"]]
        for kind,delay in (("low",min(costs)),("high",max(costs))):
            for mode in MODES:
                p = plan(leases,mode,f"t1_{mib}_{kind}")
                check(len(p.reads) <= 1024 and sum(r.size for r in p.reads)==4*SIZE,
                      "not a four-rank wave")
                check(all(w.sectors>1 for w in p.writes),"ordinal cost requires CMD12")
                yield p, [delay]*len(p.writes), mode


def launch(build, item):
    p, costs, _ = item
    service = schedule(p,0,costs)
    for ext,body in ((".plan",p.manifest()),(".cost",service)):
        target = build/(p.name+ext)
        if not target.exists():
            with target.open("x") as out:
                out.write(body)
        check(target.read_text()==body, "changed native manifest")
    return run(build,p,service)


def reduce(build, items):
    raw, results, metrics = {}, {}, {}
    for p, costs, mode in items:
        log = (build/(p.name+".log")).read_text()
        data = decode(p,log)
        check([(x["n"],x["cost"]) for x in records(log,"RCOST",("n","cost"))]
              == list(enumerate(costs)), "card cost changed")
        info = describe(data)
        sd = data["sd"]
        last = sd[-1]
        last_reader = next(r for r in data["pi"] if r["need"]==len(sd))
        info.update(card_clocks=costs[0], final_ack=last["ack"], final_commit=last["commit"],
                    last_need_start=last_reader["start"],
                    terminal_slices=[s["sectors"] for s in sd[-3:]])
        base = results.get(p.name.removesuffix(mode)+"ordered",info)
        info["saved_ticks"] = base["pi_done"]-info["pi_done"]
        for key in ("words","requests","sd_bytes","visits"):
            check(base[key]==info[key], "comparison changed transfer totals")
        for key in ("pi_done","saved_ticks","final_ack","final_commit","final_head",
                    "final_visible","last_need_start","words","wrong","min_fill","sd_bad"):
            metrics[p.name+"_"+key] = info[key]
        results[p.name] = info
        raw[p.name] = data
        print(p.name, info["pi_done"],info["saved_ticks"],info["min_fill"])
    return raw, dict(cases=results,metrics=metrics)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score",type=Path)
    parser.add_argument("timed",type=Path)
    parser.add_argument("build",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    jobs = list(studies(json.loads(args.score.read_text()),json.loads(args.timed.read_text())))
    if args.run:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ok = list(pool.map(lambda x: launch(args.build,x),jobs))
        check(all(ok),"failed native replay")
    else:
        events, summary = reduce(args.build,jobs)
        for name,data in (("events",events),("summary",summary)):
            with (args.out/(name+".json")).open("x") as f:
                json.dump(data,f,separators=(",",":"))
                f.write("\n")
