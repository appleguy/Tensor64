"""Matched projection order contrast, keeping guest and recorder clocks independent.

The verified decoder provides local, complete SD intervals even when a fixed
oscillator ratio fails. Never place those edges on the CPU clock in that case.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from .v6_schedule import MS

MASK = (1 << 32)-1
ORDER = ("u0","s1","s2","u3","u4","s5","s6","u7")
REC = (0,1,0,1,1,0,1,0)
PAIRS = {"off": [["u0","s2"],["u7","s5"]], "on": [["u3","s1"],["u4","s6"]]}
PAGES = 63
SIZE = 131072


def dt(a,b):
    v = (b-a)&MASK
    if v >= 1 << 31:
        raise ValueError("negative or ambiguous Count interval")
    return v


def stamp_bound(start,end,span_ns,tick_ns):
    """Compatible average Count / nominal ratio, not a fitted alignment.

    Each marker occurs within its own CPU read window. Include one Count
    bin per clock difference and one FPGA bin in the recorder difference.
    """
    if not 0 < tick_ns < span_ns:
        raise ValueError("invalid recording duration")
    lo = dt(start[1],end[0])-1
    hi = dt(start[0],end[1])+1
    return [(lo*64/(3*(span_ns+tick_ns))-1)*1e6,
            (hi*64/(3*(span_ns-tick_ns))-1)*1e6]


def local(row):
    data = row["trace"]
    rec = data["recorder"]
    x = rec["from_open_ns"]
    if (data["lost"] or data["full"] or data["error_seen"] or data["declared"] != data["printed"]
            or len(x) != PAGES or data["declared"] != row["watch"]["events"]
            or row["watch"]["jobs"] != PAGES or row["watch"]["clear"] != 1
            or any("disjoint marker brackets" not in v for v in data["problems"])):
        raise ValueError("not an isolated clock-alignment issue")
    costs = [b-a for a,b in x]
    gaps = [b[0]-a[1] for a,b in zip(x,x[1:])]
    body = x[-1][1] - x[0][0]
    total = rec["close_ns"] - rec["open_ns"]
    if (min(costs)<=0 or min(gaps)<0 or sum(costs)+sum(gaps)!=body or
            x[0][0]<0 or total<x[-1][1]):
        raise ValueError("overlap or missing marker")
    return dict(interval_ns=body, busy_ns=sum(costs), gap_ns=sum(gaps),
                from_open_ns=x[-1][1], to_close_ns=total-x[-1][1],
                MB_s=1000*PAGES*SIZE/body, dat_ns=data["dat"]["occupied_ns"],
                aligned=not data["problems"], problems=data["problems"],
                rate_ppm=stamp_bound(row["opened"],row["closed"],total,data["tick_ns"]),
                pulses_ns=costs, gaps_ns=gaps)


def mapping(d):
    return [(x["id"],x["lba"],x["slot"],x["cart"]) for x in d["descriptors"]]


def score(measured,prior):
    if measured["mode"]!="image_c" or not measured["timing_usable"] or measured["rows"]!=32000:
        raise ValueError("requires complete physical guest timing")
    cases = measured["projection"]
    if (any(tuple(c["case"] for c in rows)!=ORDER for rows in (cases,prior["cases"]))
            or prior["pairs_u_minus_s"] != PAIRS):
        raise ValueError("wrong mirror")
    template = mapping(cases[0]["cross"])
    if (len(set(template))!=PAGES or len({x[1] for x in template})!=PAGES or
            len({x[3] for x in template})!=PAGES):
        raise ValueError("need 63 distinct file offsets and destinations")
    rows = {}
    for arm,on,price in zip(cases,REC,prior["cases"],strict=True):
        cross = arm["cross"]
        name = arm["case"]
        order = arm["order"]
        pairs = mapping(cross)
        expected = template if name.startswith("u") else sorted(template,key=lambda x:x[1])
        if (pairs!=expected or mapping(arm["post"])!=mapping(cases[0]["post"]) or
                mapping(arm["prime"])!=mapping(cases[0]["prime"]) or arm["watch"]["on"]!=on
                or cross["pieces"]!=[45,18] or (cross["first"],cross["tail"])!=(19,82)
                or arm["post"]["tail"]!=90 or order["policy"]!=name[0]
                or arm["checks"]["bytes"]!=1 or arm["checks"]["choices"]!=1
                or arm["total"]!=sum(arm["costs"].values())):
            raise ValueError("changed plan, slot identity, output or clock partition")
        timing = dict(arm["costs"],order=dt(order["lo"],order["hi"]),total=arm["total"],
                      snap=dt(arm["watch"]["snap_lo"],arm["watch"]["snap_hi"]),
                      first_poll=dt(cross["post_hi"],cross["polls"][0]["lo"]),
                      drain=cross["drain"],stage=cross["stage"])
        row = rows[name] = dict(times=timing,ready=cross["first_ready"],reads=cross["reads"],
                                head=cross["polls"][0]["head"],order_error=timing["order"]-price["order"],
                                nonsequential=sum(b[1]-a[1]!=256 for a,b in zip(pairs,pairs[1:])))
        if on:
            row["sd"] = local(arm)
    def delta(u,s):
        return {k:v-rows[s]["times"][k] for k,v in rows[u]["times"].items()}
    groups = {}
    m = dict(cases=len(rows),first_complete=sum(r["ready"]==PAGES for r in rows.values()),
             single_poll=sum(r["reads"]==1 for r in rows.values()),
             min_first_poll_ms=min(r["times"]["first_poll"] for r in rows.values())*MS,
             ordered_bytes=PAGES*SIZE,aligned=sum(r["sd"]["aligned"] for r in rows.values() if "sd" in r),
             complete_local_jobs=PAGES*sum(REC))
    for mode,indices in prior["pairs_u_minus_s"].items():
        diffs = [delta(u,s) for u,s in indices]
        mu = {k:mean(d[k] for d in diffs) for k in diffs[0]}
        groups[mode]=dict(pairs=indices,contrasts=diffs,mean=mu)
        for k in ("total","order","sweep","confirmed"):
            m[mode+"_"+k+"_us"] = 1000*MS*mu[k]
    trace = {k:v["sd"] for k,v in rows.items() if "sd" in v}
    media = [{k:(trace[u][k]-trace[s][k])/1e6 for k in
              ("interval_ns","busy_ns","gap_ns","dat_ns","from_open_ns")}
             for u,s in groups["on"]["pairs"]]
    for k in media[0]:
        m[k[:-3]+"_saved_ms"] = mean(d[k] for d in media)
    for tag in ("u","s"):
        chosen = [r for n,r in trace.items() if n.startswith(tag)]
        m[tag+"_span_ms"] = mean(d["interval_ns"] for d in chosen)/1e6
        m[tag+"_to_close_ms"] = min(d["to_close_ns"] for d in chosen)/1e6
        m[tag+"_order_count"] = mean(r["times"]["order"] for n,r in rows.items() if n.startswith(tag))
        m[tag+"_trace_cost_us"] = 1000*MS*(mean(rows[n]["times"]["total"] for n in trace if n.startswith(tag))-
                                 mean(rows[n]["times"]["total"] for n in rows if n.startswith(tag) and n not in trace))
    m.update(prior_raw_saved_ms=prior["metrics"]["raw_saved"]*MS,
             rate_lo_ppm=max(d["rate_ppm"][0] for d in trace.values()),
             rate_hi_ppm=min(d["rate_ppm"][1] for d in trace.values()))
    return dict(metrics=m, rows=rows, groups=groups, local_u_minus_s_ms=media,
                scope="u minus s. CPU wall in Count. SD from first busy to last idle on the recorder alone. "
                      "The frozen raw prior used TAIL, a different origin. No wall credit from hidden work.")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("scatter",type=Path)
    p.add_argument("--metrics",type=Path)
    a=p.parse_args()
    record=score(json.loads((a.scatter/"measured/comparison.json").read_bytes()),
                 json.loads((a.scatter/"prior/timing.json").read_bytes()))
    if a.metrics:
        a.metrics.write_text(json.dumps(record["metrics"],indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
