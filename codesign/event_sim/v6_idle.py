"""Repeated HEAD reads, processor overhead and replay cost for the v6 controller.

Train host prices on the two older four-page hit controls. Test the frozen
service and guest clocks on later, separately collected physical fixtures.
The slow scenario exercises the loop. It is not a fitted DAT law.
"""
from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from platform import node
from statistics import median, mean
from time import perf_counter, process_time

from . import v6_pi_queue as queue
from .v6_cart_leases import place
from .v6_depth_diagnosis import host_prior
from .v6_lease_search import index, phase_cuts, compare
from .v6_pi_lookahead import simulate, Policy
from .v6_schedule import Service, IDLE_COUNT, MS, summarize


def idle_profile(c):
    """Use consecutive retries only, excluding intervals containing real work."""
    spans = c["poll_spans"]
    busy = [(t.get("launch_lo", t["start"]), t["end"])
            for key in ("publications", "consumer_spans", "gate_spans", "transfers")
            for t in c[key]]
    gap = [b["lo"] - a["hi"] for a,b in zip(spans,spans[1:])
           if a["reason"] == b["reason"] == "idle" and a["head"] == b["first"] and
           a["sent"] == b["sent"] and not any(l < b["lo"] and r > a["hi"] for l,r in busy)]
    waits = [p["hi"] - p["lo"] for p in spans if p["reason"] == "idle"]
    normal = [p["hi"] - p["lo"] for p in spans if p["reason"] != "idle"]
    if sum(normal)+sum(waits) != c["observe_count"] or not normal or not waits or not gap:
        raise ValueError("incomplete polling evidence")
    if min(gap) < IDLE_COUNT:
        raise ValueError("gap shorter than programmed idle")
    return dict(waits=len(waits), uninterrupted=len(gap), median_gap=median(gap),
                retry_gap=round(mean(gap)), shortest=min(gap), longest=max(gap),
                idle_poll=round(mean(waits)), poll=round(mean(normal)), active=len(normal))


def calibration(c, service):
    """Reassign the donor's existing Count budget, with no extra time added."""
    x = idle_profile(c)
    clock, old = host_prior(c,service)
    # Retain original launch and join costs. Separate idle poll duration and
    # the control flow between adjacent polls from per-consumer host costs.
    n = x["waits"]
    fee = x["retry_gap"] - IDLE_COUNT
    charged = (x["retry_gap"]+x["idle_poll"])*n + x["active"]*x["poll"]
    rest = c["unmarked_count"] + c["observe_count"] - charged
    groups = clock["joins"].consumer
    if rest < 0:
        raise ValueError("poll controller exceeds donor overhead")
    # Divide the remaining unmarked costs evenly with integer boundaries.
    offsets = [rest*(i+1)//len(groups) - rest*i//len(groups) for i in range(len(groups))]
    adjusted = replace(clock["joins"], poll=x["poll"],
                       consumer=tuple(v+w for v,w in zip(groups,offsets,strict=True)))
    x.update(old_per_band=old["outside_per_band"], residual_per_band=rest/len(groups),
             reassigned=fee*n, closure=charged+sum(offsets)-c["unmarked_count"]-c["observe_count"])
    return dict(phase=asdict(clock["phase"]), retry=asdict(adjusted), donor=x,
                kwargs=dict(idle_poll=x["idle_poll"],idle_extra=fee))


def samples(cases, source):
    """Strip targets to comparison outputs only. Never price from target stamps."""
    rows = []
    for i,c in enumerate(cases):
        name = c["case"]
        choice = c["handoff"].get("choice")
        mask = choice["ranks"] if choice else (15 if name.startswith("l") else 0)
        rows.append(dict(name=name, depths=c["landed_pages"], mask=mask,
                         release=source=="range" and name.startswith("r"),
                         wall=c["total_count"], posts=[p["band"] for p in c["publications"]],
                         carried=c["launch_ids"], retry=idle_profile(c)))
    return rows


def inputs(root):
    directory = root/"console-cycle-20261227"
    def read(name):
        return json.loads((directory/name).read_bytes())
    data = queue.inputs(root)
    rank = read("v6/rank/measured/comparison.json")
    donors = [calibration(rank["cases"][4+i],Service(**s)) for i,s in enumerate(data["services"])]
    target = {}
    for source, loc in (("depth","depth/bench"),("order","lookahead/bench"),
                        ("choice","lookahead/rank-choice"),("range","leases/bench")):
        log = read("search/"+loc+"/measured/comparison.json")
        if log["mode"]!="image_c" or not log["timing_usable"] or len(log["cases"])!=12:
            raise ValueError("need all verified comparison cases")
        target[source] = samples(log["cases"],source)
    lease = "search/leases/"
    half = read(lease+"prices/exact_adjustment.json")
    brackets = read(lease+"slow/brackets.json")
    return dict(donors=donors, target=target, masks=data["masks"], half=half,
                routes=read(lease+"prices/routes.json")["0"],
                outside=read(lease+"prices/overhead.json")["0"],
                original=read(lease+"range.json")["steps"]["0"],
                slow=round(mean(brackets["seven_mean"])))


def prices(donor, version):
    row = donor[version]
    return (replace(Service(**row),pi={int(k):v for k,v in row["pi"].items()}),
            donor["kwargs"] if version=="retry" else {})


def spec(d, rank_mask, release, split=-1):
    return dict(depths=d, policy=Policy(longer=True,test=128,rank_mask=rank_mask),
                placement=place(d,d,10,guard="range" if release else True),
                split=split,redispatch=True)


PAIRS = dict(depth=((1,5),(10,6),(4,2),(7,9)),
             order=((0,1),(2,3),(4,5),(7,6),(9,8),(11,10)),
             choice=((0,1),(0,2),(3,4),(3,5),(8,7),(8,6),(11,10),(11,9)),
             range=((0,1),(2,3),(4,5),(7,6),(9,8),(11,10)))


def comparisons(data, version):
    result = {}
    for source, targets in data["target"].items():
        rows = []
        for i,t in enumerate(targets):
            s, kw = prices(data["donors"][i//6],version)
            task = spec(tuple(t["depths"]),t["mask"],t["release"])
            r = simulate(s, detail=True, **task, **kw)
            fast = simulate(s, detail=True, fast_idle=True, **task, **kw)
            if r!=fast:
                raise ValueError("changed detailed event")
            carries = [p["band"] for p in r["pi"] if p["overlap"]!="sync"]
            posts = [x[0] for x in r["posts"]]
            rows.append(dict(name=t["name"], predicted=r["ticks"], measured=t["wall"],
                             error=r["ticks"]-t["wall"], retries=r["stats"].get("idle",0),
                             observed_retries=t["retry"]["waits"],
                             changed=sorted(set(carries)^set(t["carried"])),
                             posts=posts, observed_posts=t["posts"],
                             measured_gap=t["retry"]["retry_gap"]))
        pairs = []
        for a,b in PAIRS[source]:
            u,v = rows[a],rows[b]
            pred = u["predicted"]-v["predicted"]
            obs = u["measured"]-v["measured"]
            pairs.append(dict(a=u["name"],b=v["name"],predicted=pred,measured=obs,
                              error=pred-obs,correct=pred*obs>0))
        result[source] = dict(rows=rows, pairs=pairs)
    return result


def errors(results):
    def totals(groups):
        rows = [r for x in groups for r in x["rows"]]
        pairs = [p for x in groups for p in x["pairs"]]
        return dict(cases=len(rows),pairs=len(pairs),wall_mae=mean(abs(r["error"]) for r in rows),
                    pair_mae=mean(abs(p["error"]) for p in pairs),
                    correct=sum(p["correct"] for p in pairs),
                    changed=sum(len(r["changed"]) for r in rows),
                    posts=sum(i!=j for r in rows for i,j in zip(r["posts"], r["observed_posts"],strict=True)),
                    retry_mae=mean(abs(r["observed_retries"]-r["retries"]) for r in rows))
    return dict(all=totals(results.values()),**{k:totals([v]) for k,v in results.items()})


def states(data):
    return [[(tuple(row[:4]), phase_cuts(tuple(row[:4]))[row[4]]) for row in t[2:]]
            for t in data["routes"]]


def benchmark(data, requests, count, repetitions):
    """Paired elapsed and process times. Compare every call, including its counters."""
    s, kw = prices(data["donors"][0],"retry")
    results = {}
    for name,k,slow in (("nominal",count,()),("seven",min(count,256),range(26,33)),
                        ("persistent",min(count,64),range(40))):
        # The controller sees nominal and deliberately stressed service.
        # The latter substitutes a bounded observation interval for work
        # plus gap. It is not an estimate of a physical DAT duration.
        service = replace(s,dat=tuple(data["slow"]-s.gaps[i] if i in slow else n
                                    for i,n in enumerate(s.dat)))
        samples = [requests[i*len(requests)//k] for i in range(k)]
        jobs = [spec(d,data["masks"][index(d)],i%2,split) for i,(d,split) in enumerate(samples)]
        records = {False:[], True:[]}
        for flags in jobs:
            simulate(service,**kw,**flags)
        for repeat in range(repetitions):
            reference = None
            for fast in ((False,True) if not repeat%2 else (True,False)):
                start = perf_counter()
                cpu = process_time()
                rows = [simulate(service,fast_idle=fast,**flags,**kw) for flags in jobs]
                records[fast].append(dict(cpu=process_time()-cpu,elapsed=perf_counter()-start))
                if reference is not None and reference!=rows:
                    raise ValueError("batching changed a control time or event count")
                reference = rows
        ref,fast = [median(x["cpu"] for x in records[v]) for v in (False,True)]
        results[name] = dict(schedules=k,calls_per_mode=k*repetitions,
                             retries=sum(r["stats"].get("idle",0) for r in reference),
                             reference=records[False],fast=records[True],
                             reference_cpu=ref,fast_cpu=fast,speedup=ref/fast,per_cpu_second=k/fast)
    return results


def route_scores(data,rows,requests,version):
    totals = {}
    folds = [[i for i,t in enumerate(data["routes"]) if t[0]==f] for f in range(7)]
    for donor in data["donors"]:
        s,kw = prices(donor,version)
        scores = []
        for release in (False,True):
            by_key = {}
            for d,split in requests:
                task = spec(d,data["masks"][index(d)],release,split)
                r = simulate(s,**task,**kw)
                by_key[d,split] = r["ticks"]+256
            scores.append([data["outside"][s.name][i]+data["half"][s.name][i]+
                           sum(by_key[k] for k in t) for i,t in enumerate(rows)])
        control, candidate = scores
        result = compare(control,candidate,folds)
        result.update(control_ms=mean(control)*MS,control_p95_ms=summarize(control)["p95"]*MS)
        original = data["original"]["host_"+s.name]
        result["delta_control_ms"] = (mean(control)-mean(original["control"]))*MS
        result["delta_candidate_ms"] = (mean(candidate)-mean(original["wall"]))*MS
        if version=="phase" and (original["wall"]!=candidate or original["control"]!=control):
            raise ValueError("archived route control mismatch")
        totals[s.name] = result
    return totals


def evaluate(_, data, args):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=int)
    p.add_argument("--repeat",type=int,default=4)
    opt = p.parse_args(args)
    rows = states(data)
    requests = sorted({k for token in rows for k in token})
    if opt.repeat<1 or opt.pilot is not None and not 1<=opt.pilot<=len(requests):
        raise ValueError("invalid trial count")
    b = benchmark(data,requests,opt.pilot or len(requests),opt.repeat)
    out = dict(host=node(),args=args,slow_interval=data["slow"],states=len(requests),
               donors=[v["donor"] for v in data["donors"]],benchmark=b)
    if opt.pilot is None:
        metrics = {tag+"_"+k:v[k] for tag,v in b.items()
                   for k in ("schedules","retries","speedup","per_cpu_second")}
        for v in ("phase","retry"):
            tests = comparisons(data,v)
            error = errors(tests)
            estimates = route_scores(data,rows,requests,v)
            out[v] = dict(tests=tests,errors=error,estimates=estimates)
            for name,row in error.items():
                for key in ("pair_mae","wall_mae","posts","changed","correct","retry_mae"):
                    metrics[v+"_"+name+"_"+key] = row[key]
            for name,row in estimates.items():
                for key in ("mean_ms","gain_ms","losses","p95_ms"):
                    metrics[v+"_"+name+"_"+key] = row[key]
        out["metrics"] = metrics
    print(json.dumps(out,indent=2,allow_nan=False))
