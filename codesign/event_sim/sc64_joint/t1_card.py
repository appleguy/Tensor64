"""Price complete and delayed packed SD commands from archived service cohorts.

The donor rate remains the original reference. The hardware data here are
other reads; neither their addresses nor their service times are T1 observations.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys

from ..t1_natural import FORMATS, paired_inputs
from ..t1_packed import HEAD, PAGE, PI, SD, SECTOR, SETUP, layout, replay
from .ledger import check
from .t1_stream import LIMIT, SIMPLE, SIZE, STOCK, TOTAL, mode_order, starts

HZ = 46_875_000
ATTENTION = sum(b.payload for b in layout("q4-head").attention)/PI
NATIVE_WIDTHS = (16,108,164,256)


def model_ns(n):
    # Same simulated DAT framing and interblock gap as paced.card_costs.
    return 22030+(n-1)*20940


@dataclass(frozen=True)
class Profile:
    name: str
    clocks: tuple
    gaps: tuple

    def card_clocks(self,n):
        return self.clocks[NATIVE_WIDTHS.index(n)]

    def seconds(self,n,retained=100):
        if self.name == "donor":
            check(retained==100,"cannot unbundle donor setup")
            return n*SECTOR/SD
        i = NATIVE_WIDTHS.index(n)
        paid = (self.clocks[i]*retained+50)//100
        return (model_ns(n)+20*paid)*1e-9+self.gaps[i]/HZ


def profiles(price):
    """Nearest available transfer sizes. Carry only the excess across lengths."""
    p = price["physical"]
    prefix = p["rank102"]["by_size"]["102"]
    cut = p["isolated"]["by_size"]["160"]
    short = p["stream"]["4us_adjacent_queued_later"]
    yield Profile("donor",(),())
    for source, quantile, name in (("isolated","median","isolated"),
                                   ("rank102","median","ranked"),
                                   ("rank102","maximum","slow")):
        full = p[source]["by_size"]["256"]
        clocks, gaps = [], []
        for row,n in ((short,16),(prefix,102),(cut,160),(full,256)):
            dat = row["dat_count"][quantile]/HZ
            clocks.append(round((dat*1e9-model_ns(n))/20))
            gaps.append(row.get("incoming_gap_count",full["incoming_gap_count"])[quantile])
        check(all(0<c<=100000 for c in clocks),"unusable pulse")
        yield Profile(name,tuple(clocks),tuple(gaps))
    # Separate stress from legacy-effective delay observed on other commands.
    delay = max(price["legacy_costs"])
    yield Profile("stress",(delay,)*4,tuple(gaps))


def policies(price):
    for profile in profiles(price):
        for mode in ("ordered","both"):
            yield profile.name+"_"+mode, profile, mode, None
        if profile.name == "ranked":
            for retained in (100,50,0):
                yield f"follow{retained}",profile,"both",retained


@lru_cache(None)
def service(profile, phase, cold, balanced, retained, pi=PI, *, extra=False):
    """Time for one independent miss, optionally holding a second prefix page.

    Continuation can only follow a previous read within this same demand.
    Never join different experts, or a forecast prefix to its future tail.
    """
    elapsed = lag = 0.
    if cold:
        elapsed = lag = profile.seconds(LIMIT)
    check(not extra or (balanced and not cold),"extension without the first prefix")
    first = cursor = LIMIT if extra else 0
    joins = 0
    for n in (SIMPLE if balanced else STOCK)[int(extra):]:
        follow = retained is not None and (cursor>first or cold)
        elapsed += profile.seconds(n,retained if follow else 100)
        begin = max(first,starts(phase)[cursor])
        lag = max(lag, elapsed - (LIMIT+begin)*SECTOR/pi)
        joins += int(follow)
        cursor += n
    check(cursor+LIMIT==TOTAL,"missing tail")
    return elapsed, lag, joins


def price_wave(leases, profile, mode, retained, forecasts, pi=PI):
    """If HEAD for the last prefix is late, hold the wave and its pages."""
    available = ATTENTION*PI/pi-SETUP
    one = profile.seconds(LIMIT)+HEAD
    granted = min(forecasts,int(available/one))
    spill = max(0.,forecasts*one-available)
    media = idle = 0.
    joins = 0
    for rank,index in enumerate(mode_order(leases,mode)):
        l = leases[index]
        if l.ready_B==SIZE:
            continue
        check(l.ready_B in (0,PAGE,2*PAGE),"invalid ready extent")
        duration, delay, links = service(profile,l.tail%PAGE,l.ready_B==0,mode=="both",retained,pi,
                                         extra=l.ready_B==2*PAGE)
        idle = max(idle,media+delay-rank*SIZE/pi)
        joins += links
        media += duration
    return Counter(elapsed_s=idle+len(leases)*SIZE/pi+spill,
                   late=forecasts-granted, spill_s=spill, joins=joins,
                   media_s=media,waves=1,forecasts=forecasts)


def evaluate(tapes, parent, profiles_to_test, budgets=(48,56)):
    paired = paired_inputs(tapes)
    variants = list(profiles_to_test)
    output, metrics = {}, {}
    for mib in budgets:
        baseline = parent["capacities"][str(mib)]
        cohort = {r["case"]:r["group"] for r in baseline["requests"]}
        results = {}
        for arm,kind in FORMATS.items():
            rows = defaultdict(Counter)
            requests = defaultdict(Counter)
            pending = defaultdict(Counter)
            transport = []

            def wave(leases, blocks, cost, pools, free):
                check(sum(b.payload for b in blocks)==SIZE,"not compact Q4")
                transport.append(max(len(leases)*SIZE/PI,cost["demand_B"]/SD))
                for label, profile, mode, retained in variants:
                    pending[label].update(price_wave(leases,profile,mode,retained,cost["forecast_grants"]))

            def observe(case,stop,label,counters):
                phase = label.split(":")[0]
                fixed = counters["floor_s"]-sum(transport)
                check(fixed>=-1e-10,"negative fixed charge")
                for policy,tally in pending.items():
                    tally.update(elapsed_s=fixed,positions=counters["positions"])
                    if phase=="later":
                        tally["misses"] = int(tally["elapsed_s"]>1.2)
                    for group in ("all",cohort[case],stop):
                        rows[policy,group,phase].update(tally)
                    requests[case][policy] += tally["elapsed_s"]
                pending.clear()
                transport.clear()

            replay(*tapes[arm],mib,kind=kind,observe=observe,observe_wave=wave)
            check(requests.keys()==paired[arm].keys(),"incomplete replay")
            for reference in baseline["requests"]:
                for mode in ("ordered","both"):
                    check(abs(requests[reference["case"]]["donor_"+mode] -
                              reference[arm+"_"+mode+"_s"]) < 1e-8,"changed .337 reference")
            summary = {}
            for (policy,group,phase),tally in rows.items():
                n = tally["positions"]
                summary.setdefault(policy,{}).setdefault(group,{})[phase] = dict(
                    tally,mean_s=tally["elapsed_s"]/n,mean_spill_s=tally["spill_s"]/n)
            for policy, groups in summary.items():
                for group, phases in groups.items():
                    phases["total_s"] = sum(x["elapsed_s"] for x in phases.values())
                    if group in ("all","lf_lf"):
                        stem = f"{mib}_{arm}_{policy}_{group}"
                        metrics[stem+"_later_s"] = phases["later"]["mean_s"]
                        metrics[stem+"_total_s"] = phases["total_s"]
                        metrics[stem+"_late"] = phases["later"]["late"]
            results[arm] = dict(summary=summary,requests=requests)
        output[mib] = results
    return dict(capacities=output,metrics=metrics)


def inputs(price,timed):
    raw = json.loads(price.read_text())
    raw["legacy_costs"] = json.loads(timed.read_text())["cases"]["legacy_paced"]["service_clocks"]
    return raw


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent","price","timed","out"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    price = inputs(args.price,args.timed)
    parent = json.loads(args.parent.read_text())
    tapes = {a:[json.loads(sys.stdin.readline()) for _ in range(2)] for a in FORMATS}
    for arm,(_,forecast) in tapes.items():
        check(forecast["native_zhash"]==parent["source_zhash"][arm+"_k-routes.json"],"forecast mismatch")
    result = evaluate(tapes,parent,policies(price))
    result["profiles"] = {p.name:dict(card_clocks=p.clocks,gap_count=p.gaps,
        service_us={n:p.seconds(n)*1e6 for n in NATIVE_WIDTHS},
        three_margin_us=(ATTENTION-SETUP-3*(HEAD+p.seconds(256)))*1e6)
        for p in profiles(price)}
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
