"""Known-route rotating PI queues. Only joined fragments advance scratch ownership.

This module separates a lower bound with continuous host access from implementable
points at which a CPU could begin a single PI transfer. No new SD, PI or RSP
resources, speculative reads, instruction-level timing or cache credit are assumed.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import partial
from multiprocessing import get_context
from os import cpu_count
from platform import node
from time import process_time, perf_counter
import json

from .v6_depth_diagnosis import host_prior
from .v6_pi_lookahead import Policy, geometry, simulate
from .v6_release_search import inputs as release_inputs, splits, CONTROL
from .v6_schedule import BANDS, IDLE_COUNT, LAYERS, MS, Service, _price_pi

SLOT_STRIDE = 0xe000
SPARE = 153336
FEE = 256


@dataclass(frozen=True)
class Window:
    """One choice per consumer. The optional gate is an additional opportunity."""
    slots: int
    order: str
    mask: int
    gate: bool = False
    check: int = 0
    cross: bool = True

    def choose(self, bands, done, ready, i, work, gate):
        # No view of raw completion times or future observations.
        if (gate and not self.gate) or i+1 == len(bands):
            return 0, None
        end = min(len(bands), i+self.slots+int(gate))
        if not self.cross:
            end = min(end,(i//BANDS+1)*BANDS)
        fee = 0
        best = None
        for band in range(i+1,end):
            need, pieces = bands[band]
            if band > i+1 or band//BANDS != i//BANDS or gate:
                fee += self.check
            long_first = bool((self.mask >> (band//BANDS)) & 1)
            if len(pieces)==2 and long_first:
                fee += 128
            if ready < need:
                continue
            for part, (_,size,_,_) in enumerate(pieces):
                if done[band] & (1 << part):
                    continue
                key = (size if long_first else 0, -part)
                score = ((-band, *key) if self.order == "due" else
                         (size, -band, -part))
                if best is None or score > best[0]:
                    best = score,(band,part)
            if self.order == "due" and best is not None:
                break
        return fee, best[1] if best is not None else None


def relax(service, depths, slots):
    """Optimistic precedence bound for this fixed SD order and rotating lease.

    Remove all fees and host exclusions. The SD path can start at time zero.
    Each rank's next SD writes need the PI floor for *complete* bands before
    the overwrite boundary. A partially read boundary band is relaxed away.
    PI can move all fragments of a band at its first legal media endpoint.
    For each mandatory prefix, sort its PI work by earliest release: any legal
    order must take at least this long to finish all the included transfers.
    Consumers stay in order, preserving the slot until the last consumer ends.
    """
    starts,bands = geometry(depths,None)
    raw = [0]
    finished,joined,items = [],[],[]
    body = 0
    for i,(fence,parts) in enumerate(bands):
        rank,local = divmod(i,BANDS)
        if not local:
            previous = (raw[min(starts[rank],starts[rank-1]+8)] if rank else 0)
            prefix = joined[i-BANDS+12] if rank else 0  # 13 * 102 <= 1424 < 14 * 102
            tail = joined[i-1] if rank else 0
            for j in range(10-depths[rank]):
                k = 10*rank+j
                after = prefix if j < 6-depths[rank] else tail
                raw.append(max(previous,after,raw[-1]+(service.gaps[k] if k else 0))+service.dat[k])
        release = max(raw[fence],finished[i-slots] if i >= slots else 0)
        ticks = sum(service.pi[size] if size in service.pi else _price_pi(size)
                    for _,size,_,_ in parts)
        items.append((release,ticks))
        limit = 0
        for begin,cost in sorted(items):
            limit = max(limit,begin)+cost
        joined.append(limit)
        body = max(body,limit)+service.consumer[i]
        finished.append(body)
        if local == 15:
            body += service.gates[rank]
    return dict(wall=body,media=raw[-1],pi=joined[-1],compute=sum(service.consumer)+sum(service.gates))


def inputs(root):
    base = root/"console-cycle-20261227"
    data = release_inputs(root)
    prior = json.loads((base/"v6/rank/measured/comparison.json").read_bytes())
    data["host"] = [asdict(host_prior(prior["cases"][4+i],Service(**d))[0]["phase"])
                    for i,d in enumerate(data["services"])]
    data["masks"] = json.loads((base/"search/lookahead/selected.json").read_bytes())["masks"]
    return data


def policies(mask, fee):
    # No CPU time is available for issuing more than one transfer per
    # consumer. Whole gates are tested separately as an optimistic option.
    yield "current",None
    for n in (2,3,4):
        yield f"plain{n}",Window(n,"due",mask,check=fee,cross=False)
        yield f"due{n}",Window(n,"due",mask,check=fee)
        yield f"large{n}",Window(n,"large",15,check=fee)
        yield f"gate{n}",Window(n,"due",mask,gate=True,check=fee)


def run_depth(arg, *, redispatch=False):
    d, weights, services, mask, fee = arg
    start = process_time()
    cases = sum(weights.values())
    stats = {}
    for name,s in services.items():
        counts = defaultdict(Counter)
        for n in (2,3,4,112):
            bound = relax(s,d,n)
            counts["floor"+str(n)]["ticks"] = cases*bound["wall"]
        lower = counts["floor112"]["ticks"]//cases
        for split,weight in weights.items():
            for tag,q in policies(mask,fee):
                result = simulate(s,d,Policy(),split=split,queue=q,redispatch=redispatch)
                added = FEE if q and q.order=="due" else 0
                ticks = result["ticks"]+added
                if (q and ticks < counts["floor"+str(q.slots)]["ticks"]//cases) or ticks < lower:
                    raise ValueError("invalid bound")
                if tag=="plain2":
                    expected = simulate(s,d,Policy(longer=True,rank_mask=mask,test=128),
                                        split=split,redispatch=redispatch)
                    if result["ticks"] != expected["ticks"]:
                        raise ValueError("two-slot implementation mismatch")
                a = result["stats"]
                stats_row = counts[tag]
                stats_row["ticks"] += ticks*weight
                stats_row["pi"] += a["exposed"]*weight
                stats_row["idle"] += a.get("idle",0)*IDLE_COUNT*weight
                stats_row["poll"] += a["polls"]*s.poll*weight
                stats_row["checks"] += (added+a.get("fees",0))*weight
                stats_row["far"] += sum(v for k,v in a.items() if k.startswith("distance_") and k!="distance_1")*weight
                stats_row["gates"] += a.get("gate",0)*weight
        stats[name] = counts
    return dict(d=d,cases=cases,stats=stats,cpu=process_time()-start)


def evaluate(_, data, args):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fee",type=int,default=128)
    p.add_argument("--limit",type=int)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--redispatch",action="store_true",help="re-enter on idle retries and partial joins")
    opt = p.parse_args(args)
    if not 1<=opt.workers<=cpu_count() or opt.fee<0:
        raise ValueError("invalid run settings")
    services = {}
    for group in ("services","host"):
        for obj in data[group]:
            s = Service(**obj)
            services[group+"_"+s.name] = replace(s,pi={int(k):v for k,v in s.pi.items()})
    hist = defaultdict(Counter)
    for *depth,p,n in data["histogram"]:
        hist[tuple(depth)][splits(depth,CONTROL)[p]] += n
    keys = sorted(hist,key=lambda d:(-sum(hist[d].values()),d))[:opt.limit]
    todo = [(d,hist[d],services,data["masks"][125*d[0]+25*d[1]+5*d[2]+d[3]],opt.fee)
            for d in keys]
    begin = perf_counter()
    price = partial(run_depth,redispatch=opt.redispatch)
    if opt.workers == 1:
        records = list(map(price,todo))
    else:
        with get_context("fork").Pool(opt.workers) as pool:
            records = pool.map(price,todo,chunksize=2)
    seconds = perf_counter()-begin
    layers = sum(r["cases"] for r in records)
    metrics = dict(workers=opt.workers,fee=opt.fee,wall=seconds,cpu=sum(r["cpu"] for r in records),
                   layers=layers,patterns=len(keys),splits=sum(len(hist[k]) for k in keys))
    summary = {}
    for name in services:
        aggregate = defaultdict(Counter)
        for r in records:
            for tag,ct in r["stats"][name].items():
                aggregate[tag].update(ct)
        out = summary[name] = {}
        for tag,ct in aggregate.items():
            out[tag] = {k:v*(1 if k in ("far","gates") else MS)*LAYERS/layers for k,v in ct.items()}
            for ref in ("current","plain2"):
                out[tag]["vs_"+ref] = (aggregate[ref]["ticks"]-ct["ticks"])*MS*LAYERS/layers
            metrics[name+"_"+tag+"_vs_plain2"] = out[tag]["vs_plain2"]
    print(json.dumps(dict(metrics=metrics,host=node(),summary=summary,redispatch=opt.redispatch,
                          weights="fixed 69+8 depth four. Totals per token normalized to 12 layers; times ms.",
                          spare_by_slots={n:SPARE-625-(n-2)*SLOT_STRIDE for n in (2,3,4)},
                          records=[dict(d=r["d"],cases=r["cases"],
                                        ticks={k:{a:b["ticks"] for a,b in v.items()}
                                               for k,v in r["stats"].items()}) for r in records]),
                     separators=(",",":")))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.9
