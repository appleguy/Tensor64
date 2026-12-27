"""Transfer measured guest timing to unobserved schedules.

Fit disjoint CPU intervals. The consumer is timed inside a carried PI
envelope. Predictions use the larger of the wire and consumer endpoints,
then add only the exposed join. Inputs have already passed the independent
capture decoder. Raw card service still comes from other recordings.
"""
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, median

from .v6_schedule import BANDS, TOP, IDLE_COUNT, _price_pi


def observations(c):
    """One lossless partition of the CPU clock, discarding absolute phase."""
    spans = c["consumer_spans"]
    if len(spans) != BANDS*TOP or any(p["end"]-p["start"] != p["count"] for p in spans):
        raise ValueError("incomplete consumer brackets")
    carried = set()
    intervals = []
    def add(lo, hi, event, *key):
        intervals.append((lo,hi,event,key))
    for p in c["transfers"]:
        n = p["bytes"]
        if "nested_band" not in p:
            add(p["start"],p["end"],"sync",n)
            continue
        i = p["nested_band"]
        cpu = spans[i]
        lo = p["launch_lo"]
        if (i in carried or i+1!=p["index"] or i//BANDS!=p["index"]//BANDS or
                not lo<=p["start"]<=cpu["start"]<cpu["end"]<=p["end"]):
            raise ValueError("expected a single two-slot carry over one consumer")
        carried.add(i)
        add(lo,p["end"],"carry",i,n,p["start"]-lo,cpu["start"]-lo,cpu["count"])
    for i,p in enumerate(spans):
        if i not in carried:
            add(p["start"],p["end"],"consume",i)
    for i,p in enumerate(c["publications"]):
        add(p["start"],p["end"],"post",i,p["jobs"])
    for i,p in enumerate(c["gate_spans"]):
        add(p["start"],p["end"],"gate",i)
    for p in c["poll_spans"]:
        key = p["reason"]
        if key not in ("idle","join","pi","consume"):
            raise ValueError("unsupported in-flight register access")
        add(p["lo"],p["hi"],"idle" if key=="idle" else "read_"+key)
    add(c["total_count"],c["total_count"],"end")
    prior = 0
    rows = []
    for lo,hi,event,key in sorted(intervals):
        if lo < prior or hi < lo or hi > c["total_count"]:
            raise ValueError("CPU clock is not a disjoint sequence")
        rows.append((event,key,lo-prior,hi-lo))
        prior = hi
    if (sum(x[2] for x in rows)!=c["unmarked_count"] or
            sum(x[3] for x in rows if x[0] in ("sync","consume","carry"))!=
            c["consumer_count"]+c["exposed_pi_count"]):
        raise ValueError("CPU events do not close the measured ledger")
    return dict(case=c["case"],depths=c["landed_pages"],rows=rows)


@dataclass(frozen=True)
class Clock:
    """All costs in CPU Count. No reference to the target's observed schedule."""
    gaps: dict
    read: dict
    wire: dict
    posts: dict
    consume: tuple
    gate: tuple
    carries: dict
    donors: tuple
    count_per_byte: float = 0
    intercepts: tuple = ()

    def gap(self,previous,event):
        return self.gaps.get((previous,event),self.gaps[event])

    def post(self,k,n):
        if (k,n) in self.posts:
            return self.posts[k,n]
        return self.posts[n] if n in self.posts else self.posts[None,k]

    def carry(self,i,n):
        # Same band first. A different expert at the same local band
        # still has the same row count and PI geometry.
        prediction = (self.carries.get((i,n)) or self.carries.get(("local",i%BANDS,n))
                      or self.carries.get(("band",i))
                      or self.carries.get(("row",i%BANDS)) or self.carries["all"])
        if self.intercepts:
            start,lead,_,tail = prediction
            return (start,lead,round(self.intercepts[i]+self.count_per_byte*n),tail)
        return prediction


def slope(by_band):
    """Within-band changes, so differing consumer shapes cannot set the slope."""
    cov = square = 0
    centers = []
    for i in range(BANDS*TOP):
        if not by_band.get(i):
            raise ValueError("missing consumer band")
        sizes,spans = zip(*by_band[i])
        x,y = mean(sizes),mean(spans)
        centers.append((x,y))
        for n,t in by_band[i]:
            cov += (n-x)*(t-y)
            square += (n-x)**2
    if not square:
        raise ValueError("no variation in concurrent traffic")
    beta = cov/square
    return beta,tuple(y-beta*x for x,y in centers)


def fit(controls, *, by_size=True, by_edge=True, continuous=False):
    if not controls:
        raise ValueError("empty timing population")
    samples = defaultdict(list)
    clocks = defaultdict(list)
    work = defaultdict(list)
    products = defaultdict(list)
    posts = defaultdict(list)
    wires = defaultdict(list)
    traffic = defaultdict(list)
    carries = []
    for case in controls:
        prev = "begin"
        for event,key,gap,ticks in case["rows"]:
            if by_edge:
                samples[prev,event].append(gap)
            samples[event].append(gap)
            clocks[event].append(ticks)
            prev = event
            if event=="sync":
                wires[key[0]].append(ticks)
            elif event=="post":
                i,n = key
                posts[i,n].append(ticks)
                posts[None,i].append(ticks)
                posts[n].append(ticks)
            elif event=="gate":
                products[key[0]].append(ticks)
            elif event=="carry":
                i,n,start,lead,busy = key
                traffic[i].append((n,busy))
                carries.append((i,n,start,lead,busy,ticks))
                work["any",i].append(busy)
            elif event=="consume":
                i = key[0]
                traffic[i].append((0,ticks))
                work["any",i].append(ticks)
                work["alone",i].append(ticks)
                work["local",i%BANDS].append(ticks)
    def center(values):
        return round(median(values))
    def table(d):
        return {k:center(v) for k,v in d.items()}
    wire = table(wires)
    lookup = defaultdict(list)
    for i,n,start,lead,busy,ticks in carries:
        wire_end = start+(wire[n] if n in wire else _price_pi(n))
        join = max(0,ticks-max(lead+busy,wire_end))
        parts = (start,lead,busy,join)
        if by_size:
            lookup[i,n].append(parts)
            lookup["local",i%BANDS,n].append(parts)
        else:
            lookup["band",i].append(parts)
        lookup["row",i%BANDS].append(parts)
        lookup["all"].append(parts)
    parts = {k:tuple(map(center,zip(*rows))) for k,rows in lookup.items()}
    consume = tuple(center(work.get(("alone",i)) or work.get(("local",i%BANDS))
                           or work["any",i]) for i in range(BANDS*TOP))
    beta,base = 0,()
    if continuous:
        beta,base = slope(traffic)
        consume = tuple(map(round,base))
    read = {k:center(clocks["read_"+k]) for k in ("join","pi","consume")}
    read["idle"] = center(clocks["idle"])
    gaps = table(samples)
    if min(gaps["idle"],gaps.get(("idle","idle"),gaps["idle"])) < IDLE_COUNT:
        raise ValueError("invalid retry calibration")
    return Clock(gaps,read,wire,table(posts),consume,tuple(center(products[i]) for i in range(TOP)),
                 parts,tuple(x["case"] for x in controls),beta,base)
