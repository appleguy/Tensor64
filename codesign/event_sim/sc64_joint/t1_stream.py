"""Discrete SD tail lengths at fixed PI fragments and packed T1 Q4 leases."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

from ..t1_packed import HEAD, Lease, NATIVE_ZHASH, PAGE, PI, SD, SECTOR, layout, replay
from .ledger import check
from .t1_ordered import fragments, schedule
from .traffic import Plan, Read, Write

BLOCKS = layout("q4-head").expert(0)
SIZE = sum(b.payload for b in BLOCKS)
LIMIT = PAGE//SECTOR
TOTAL = SIZE//SECTOR
TAIL = TOTAL-LIMIT
STOCK = (256,256,256,256,16)
SIMPLE = (256,256,256,164,108)
MODES = ("ordered","cut","phase","resident","both","resident_phase","one_more")
UNIT = SECTOR/(SD*PI)


@lru_cache(None)
def starts(phase):
    """For each tail sector, where does its PI fragment begin? Units of sectors."""
    offsets = []
    for _,_,begin,end in fragments(BLOCKS, phase):
        if begin < PAGE:
            continue
        check(begin % SECTOR == end % SECTOR == 0, "not a sector boundary")
        offsets.extend([(begin-PAGE)//SECTOR]*((end-begin)//SECTOR))
    check(len(offsets) == TAIL, "tail coverage")
    return tuple(offsets)


def minimize(first, count, limit=LIMIT):
    """Minimize the largest return time less preceding PI, in integer units.

    At an allowed lag L, a command starting at x must end by
    floor((L + first[x]*SD)/PI). This bound and x+limit are nondecreasing.
    Taking the farthest valid endpoint therefore dominates shorter choices,
    including when several consecutive sectors belong to the same PI piece.
    """
    n = len(first)
    check(count <= n <= count*limit, "unrepresentable split")

    def fit(lag):
        cursor = 0
        jobs = []
        for remaining in reversed(range(count)):
            end = min(cursor+limit, (lag+first[cursor]*SD)//PI, n-remaining)
            if end <= cursor:
                return ()
            jobs.append(end-cursor)
            cursor = end
        return tuple(jobs) if cursor == n else ()

    lo,hi = -1,n*PI
    while hi-lo > 1:
        mid = (lo+hi)//2
        if fit(mid):
            hi = mid
        else:
            lo = mid
    return fit(hi)


@lru_cache(None)
def recipe(phase, mode):
    if mode == "stock":
        return STOCK
    if mode == "cut":
        return SIMPLE
    check(mode in ("phase","extra"), "unknown cut")
    return minimize(starts(phase), 5 if mode == "phase" else 6)


@lru_cache(None)
def pressure(phase, mode):
    """HEAD wait relative to wire-only PI, measured from tail entry."""
    s,lag = 0,0
    for n in recipe(phase, mode):
        lag = max(lag, (s+n)*PI-starts(phase)[s]*SD)
        s += n
    check(s == TAIL, "wrong tail")
    return lag


def strategy(mode):
    if mode in ("ordered", "resident"):
        return "stock"
    return "cut" if mode in ("cut", "both") else "phase"


def mode_order(leases, mode):
    check(mode in MODES, "unknown mode")
    order = tuple(range(len(leases)))
    if mode in ("resident","both","resident_phase","one_more"):
        # Serve complete resident leases first. Keep all misses in native order.
        order = tuple(sorted(order, key=lambda i: leases[i].ready_B != SIZE))
    return order


def evaluate(leases, mode):
    """Return paid seconds, number of extra descriptors and physical rank order."""
    order = mode_order(leases,mode)
    cut = strategy(mode)
    media = lag = extra = 0
    final = order[-1]
    for i,idx in enumerate(order):
        rank = leases[idx]
        if rank.ready_B == SIZE:
            continue
        check(rank.ready_B in (0,PAGE), "ungranted prefix")
        if rank.ready_B == 0:
            media += LIMIT
            lag = max(lag,media*PI-i*TOTAL*SD)
        offset = media*PI-(i*TOTAL+LIMIT)*SD
        phase = rank.tail % PAGE
        normal = max(lag, offset+pressure(phase,cut))
        if idx == final and mode == "one_more":
            # The final miss is known when the wave is posted. Charge the extra
            # descriptor only when it buys back more than the fixed HEAD fee.
            shorter = max(lag, offset+pressure(phase,"extra"))
            if (normal-shorter)*UNIT > HEAD:
                extra = 1
                normal = shorter
        lag = normal
        media += TAIL
    elapsed = lag*UNIT + len(leases)*SIZE/PI + extra*HEAD
    return elapsed, extra, order


def plan(leases, mode, label="t1", *, separate_sources=False):
    """Synthesize card data only. Reuse packed placement and exact PI cuts."""
    _, extra, order = evaluate(leases, mode)
    cut = strategy(mode)
    writes, reads = [], []
    for index in order:
        l = leases[index]
        first = len(writes)
        ends = []
        # A one-sector spacer keeps a continuation trial inside each expert.
        base = 7000 + index*(TOTAL+int(separate_sources))
        cursor = l.ready_B
        if cursor != SIZE:
            if cursor == 0:
                writes.append(Write(l.prefix,LIMIT,base))
                cursor = PAGE
                ends.append(cursor)
            use = "extra" if extra and index == order[-1] else cut
            for sectors in recipe(l.tail % PAGE, use):
                writes.append(Write(l.tail+cursor-PAGE,sectors,base+cursor//SECTOR))
                cursor += sectors*SECTOR
                ends.append(cursor)
        check(cursor == SIZE,"incomplete demand")
        for band, (_,_,begin,end) in enumerate(fragments(BLOCKS,l.tail % PAGE)):
            need = 0 if end <= l.ready_B else first + bisect_left(ends,end)+1
            cart = l.prefix+begin if begin < PAGE else l.tail+begin-PAGE
            reads.append(Read(cart,end-begin,need,base*SECTOR+begin,0,index,band))
    return Plan(label+"_"+mode,tuple(writes),tuple(reads)).check()

def score(tape, forecasts, mib, expected, *, kind="q4-head", modes=MODES):
    costs = Counter()
    stats = defaultdict(Counter)
    cases = []
    sample = {}
    waves = []

    def wave(leases, blocks, cost, pools, free):
        check(blocks == BLOCKS, "not compact Q4")
        control = schedule(leases,blocks)
        baseline = max(len(leases)*SIZE/PI,cost["demand_B"]/SD) + control["extra_s"]
        for mode in modes:
            elapsed, jobs, order = evaluate(leases,mode)
            if mode == "ordered":
                check(abs(elapsed-baseline)<1e-12,"incorrect baseline")
            costs[mode] += baseline-elapsed
            costs[mode+"_extra"] += jobs
            costs[mode+"_moves"] += int(tuple(sorted(order)) != order)
        waves.append(leases)

    def observe(case, stop, label, current):
        ref = expected[len(cases)]
        check((ref["case"],ref["stop"],ref["position"]) == (case,stop,label)
              and all(ref[k]==v for k,v in current.items()), "changed input")
        phase = label.split(":")[0]
        row = dict(case=case,stop=stop,position=label)
        base = ref["ordered_s"]
        for mode in modes:
            saving = costs[mode]
            value = base-saving
            row[mode] = value
            n = costs[mode+"_extra"]
            for group in ("all",stop):
                stats[group,phase,mode].update(
                    positions=current["positions"], elapsed_s=value, saved_s=saving,
                    wins=int(saving>1e-10), losses=int(saving < -1e-10),
                    misses=int(phase=="later" and value>1.2), added=n,
                    reorders=costs[mode+"_moves"])
        if phase == "later" and stop == "lf":
            for leases in waves:
                if len(leases)==4 and sorted(l.ready_B for l in leases)==[0,PAGE,PAGE,SIZE]:
                    delta = evaluate(leases,"ordered")[0]-evaluate(leases,"both")[0]
                    if delta > sample.get("saving_s",-1):
                        sample.update(case=case,position=label,layer=leases[0].key[0],
                                      saving_s=delta,leases=[l._asdict() for l in leases])
        cases.append(row)
        waves.clear()
        costs.clear()

    replay(tape,forecasts,mib,kind=kind,observe=observe,observe_wave=wave)
    check(len(cases)==len(expected), "incomplete tape")
    summary = {}
    for (group,phase,mode), totals in stats.items():
        n = totals["positions"]
        record = dict(totals,mean_s=totals["elapsed_s"]/n,mean_save_s=totals["saved_s"]/n)
        if phase == "later":
            record["margin_s"] = 1.2-record["mean_s"]
        summary.setdefault(group,{}).setdefault(phase,{})[mode] = record
    return dict(cohorts=summary,sample=sample), cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    tape, forecasts = (json.loads(sys.stdin.readline()) for _ in range(2))
    check(forecasts["native_zhash"]==NATIVE_ZHASH and len(tape["cases"])==64, "wrong tape")
    with gzip.open(args.parent/"positions.json.gz","rt") as f:
        ledger = json.load(f)
    scenarios, positions, metrics = {}, {}, {}
    for mib in (48,56):
        result, positions[mib] = score(tape,forecasts,mib,ledger[f"{mib}-q4-head"])
        scenarios[mib] = result
        for group, phases in result["cohorts"].items():
            for mode, row in phases["later"].items():
                for field in ("mean_s","mean_save_s","misses","added","losses"):
                    metrics[f"{mib}_{group}_{mode}_{field}"] = row[field]
                metrics[f"{mib}_{group}_{mode}_first_s"] = phases["prefill"][mode]["mean_s"]
            print(mib,group,*(f"{k}={v['mean_s']:.6f}" for k,v in phases["later"].items()))
        leases = [Lease(**l) for l in result["sample"]["leases"]]
        for mode in MODES:
            p = plan(leases,mode,f"t1_{mib}")
            (args.out/(p.name+".plan")).write_text(p.manifest())
    recipes = {phase:{mode:recipe(phase,mode) for mode in ("stock","cut","phase","extra")}
               for phase in range(0,PAGE,8192)}
    with gzip.open(args.out/"positions.json.gz","wt") as f:
        json.dump(positions,f,separators=(",",":"))
    (args.out/"score.json").write_text(json.dumps(dict(
        scenarios=scenarios, recipes=recipes, metrics=metrics),indent=2)+"\n")


if __name__=="__main__":
    main()
