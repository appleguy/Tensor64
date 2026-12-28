"""T1 mixed-warm page ownership and HEAD-gated PI on the immutable route tape.

Only service times are modeled. Legal slot reuse is checked on every actual
layer transition. No assumption of tail-to-head continuation is made.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

from ..t1_causal import NATIVE_ZHASH, PI, SD, plan
from ..t1_traffic import LAYERS, PAGE, TOP_K, calc, layout, model_geometry, phase_floor
from .ledger import check

SECTOR = 512
MAX_JOB = PAGE//SECTOR
SETUP, POST = 100e-6, 25e-6
MODEL = layout("mixed")
GEOMETRY = model_geometry(MODEL, 48, 3)
ATTENTION = sum(b.payload for b in MODEL.attention)/PI
CAPACITY = GEOMETRY["cart_cache_slots"]
PITCH = GEOMETRY["cart_cache_pitch_B"]
POLICIES = ("demand", "pages", "first52-q4", "first56", "first96", "first111", "fourth96")


def commands(sectors):
    return tuple(min(MAX_JOB,sectors-i) for i in range(0,sectors,MAX_JOB))


@lru_cache(None)
def requests(layer):
    """PI order is gate, up, down. Preserve every tile and 128 KiB edge."""
    rows, off = [], 0
    for block in MODEL.expert(layer):
        check(block.rows%block.tile == 0 and block.payload==block.media, "tile geometry")
        for tile in range(block.tiles):
            end = off+block.tile*block.row
            while off < end:
                stop = min(end,(off//PAGE+1)*PAGE)
                check(off%8 == stop%8 == 0 and stop<=PITCH, "unaligned PI")
                rows.append((block.name,tile,off,stop))
                off = stop
    check(off==GEOMETRY["expert_media_B_by_layer"][layer], "incomplete expert")
    return tuple(rows)


def prepare(policy, order, layer, resident):
    """Select by forecast and residency only. No inspection of realized misses."""
    if policy == "demand":
        return {}
    candidates = [(layer,k) for k in order if (layer,k) not in resident]
    pages = plan(order,layer,resident,ATTENTION,POST)
    check(pages==candidates[:3], "unexpected binding budget")
    widths = dict.fromkeys(pages,MAX_JOB)
    if len(pages)==3:
        if policy=="fourth96" and len(candidates)==4:
            widths[candidates[3]] = 96
        elif policy=="first111":
            # 222 sectors are four full 64-row gate tiles. 367 is 256 + 111.
            widths[pages[0]] += 111
            widths[pages[2]] = 222
        elif policy=="first52-q4":
            if MODEL.down[layer].fmt=="affine4":
                widths[pages[0]] += 52
        elif policy in ("first56","first96"):
            widths[pages[0]] += int(policy[5:])
    check(policy in POLICIES and len(widths)<=4, "unknown forecast")
    return widths


class Store:
    """Whole-slot swaps. Hold every old lease until the entire layer joins."""
    def __init__(self, before):
        self.live = {key:i for i,key in enumerate(sorted(before))}

    def swap(self, before, misses, after, early):
        check(before==self.live.keys() and len(before)<=CAPACITY, "stale resident map")
        check(not before.intersection(early), "forecast alias")
        free = sorted(set(range(CAPACITY+TOP_K))-set(self.live.values()))
        # Bind the early jobs before the real misses are revealed. By the
        # demand boundary all early commands have retired, including wrong ones.
        posted = dict(zip(early,free))
        slots = {k:posted[k] for k in misses if k in posted}
        vacant = iter(i for i in free if i not in slots.values())
        for key in misses:
            if key not in slots:
                slots[key] = next(vacant)
        check(len(slots)==len(set(slots.values()))==len(misses), "duplicate scratch")
        check(not set(slots.values()).intersection(self.live.values()), "overwrite live slot")
        kept = {key:slot for key,slot in self.live.items() if key in after and key not in slots}
        admitted = {key:slot for key,slot in slots.items() if key in after}
        self.live = kept | admitted
        check(after==self.live.keys() and len(after)<=CAPACITY, "wrong admitted set")
        return Counter(early_retained=len(admitted.keys() & posted.keys()), admitted=len(admitted),
                       resident_reloads=len(before.intersection(misses)),
                       wrong_reused=len(set(slots.values()) & {s for k,s in posted.items() if k not in slots}),
                       transit=len(misses)-len(admitted),full_rank_sets=int(len(misses)==4))


@lru_cache(None)
def calendar(layer, prefixes):
    """-1 denotes an existing resident. Other entries are ready sector counts.

    SD and PI respect the actual rank order. A piece waits for the command
    containing its last byte. PI reads cannot consume a partial SD job.
    """
    sectors = GEOMETRY["expert_media_B_by_layer"][layer]//SECTOR
    pi = sd = 0.0
    sd_jobs = pi_calls = crossings = backed = 0
    for prefix in prefixes:
        if prefix >= 0:
            check(prefix<sectors, "bad eligible prefix")
            count = sectors-prefix
            runs = commands(count)
            sd_jobs += len(runs)
        else:
            count = 0
        for _,_,left,right in requests(layer):
            pi_calls += 1
            if prefix>=0 and right>prefix*SECTOR:
                # The final extent can contain fewer than 256 sectors.
                last = (right-1)//SECTOR-prefix
                ready = sd+min(count,(last//MAX_JOB+1)*MAX_JOB)*SECTOR/SD
                if pi < ready:
                    backed += 1
                    pi = ready
                if left<prefix*SECTOR:
                    crossings += 1
            pi += (right-left)/PI
        sd += count*SECTOR/SD
    floor = max(sd,len(prefixes)*sectors*SECTOR/PI)
    check(pi+1e-12>=floor and sd_jobs<=24, "impossible service")
    return dict(floor_s=floor, heads_s=pi, wait_s=pi-floor, demand_jobs=sd_jobs,
                pi_calls=pi_calls, split_ready_tiles=crossings, blocked_pieces=backed)


def price(layer, actual, early, misses, policy):
    check(len(set(actual))==len(actual)==TOP_K, "duplicate rank")
    check(set(misses).issubset(actual), "invalid miss")
    useful = sum(n for k,n in early.items() if k in misses)
    issued = sum(early.values())
    posted = sum(len(commands(n)) for n in early.values())
    fees = 0.0 if policy=="demand" else SETUP+POST*posted
    margin = ATTENTION-fees-issued*SECTOR/SD
    check(margin>=0,"forecast spilled into demand")
    prefixes = tuple(early.get(k,0) if k in misses else -1 for k in actual)
    row = calendar(layer,prefixes)
    return Counter(row, layers=1, posted=posted, useful_B=useful*SECTOR, issued_B=issued*SECTOR,
                   unused_B=(issued-useful)*SECTOR, fees_s=fees, full_issues=int(posted==4),
                   total_jobs=posted+row["demand_jobs"]), margin

def replay(native, forecasts, reference, prior):
    check(forecasts["native_zhash"]==NATIVE_ZHASH,"forecast tape")
    check(len(native["cases"])==len(reference["requests"])==64,"request set")
    out = defaultdict(Counter)
    margin, peaks = {}, {}
    for case, prediction, control in zip(native["cases"],forecasts["cases"],reference["requests"],strict=True):
        check(case["case"]==prediction["case"], "case mismatch")
        prompt,answers,routes = (case[k] for k in ("prompt","predictions","routes"))
        forecasts_here = prediction["forecasts"]
        check(len(forecasts_here)==len(answers)-1,"forecast length")
        snapshots = {}

        def observe(i,layer,before,misses,after):
            snapshots[i,layer] = before,misses,after

        stages = calc(prompt,answers,routes,MODEL,GEOMETRY,cache_policy="frequent-rows",
                      final_row_only=True,observe=observe)
        stores = {}
        for i, orders in enumerate(forecasts_here,1):
            stage = stages[f"later:{i}"]
            baseline = phase_floor(stage,PI,SD)
            recorded = control["positions"][f"later:{i}"]
            check(abs(baseline-phase_floor(recorded,PI,SD))<1e-9,"reference time")
            fixed = sum(stage[k]["pi_B"] for k in ("attention","router_norm","embedding","head"))/PI
            actual = routes[len(prompt)+i-1]
            terms = {policy: Counter(positions=1,fixed_s=fixed) for policy in POLICIES}
            for layer, (order,rank) in enumerate(zip(orders,actual,strict=True)):
                before, misses, after = snapshots[i,layer]
                keys = tuple((layer,x) for x in rank)
                check(len(set(order))==len(order)==TOP_K,"wrong forecast shape")
                for policy,tally in terms.items():
                    store = stores.get(policy)
                    if store is None:
                        stores[policy] = store = Store(before)
                    early = prepare(policy,order,layer,before)
                    counts, slack = price(layer,keys,early,misses,policy)
                    margin[policy] = min(margin.get(policy,ATTENTION),slack)
                    peaks[policy] = max(peaks.get(policy,0),counts["total_jobs"])
                    counts.update(store.swap(before,misses,after,early))
                    tally.update(counts)
            check(abs(terms["demand"]["floor_s"]+fixed-baseline)<1e-8,"changed floor")
            for policy,row in terms.items():
                row["charged_s"] = fixed+row["floor_s"]+row["fees_s"]
                row["ordered_s"] = fixed+row["heads_s"]+row["fees_s"]
            for policy,row in terms.items():
                delta = terms["pages"]["ordered_s"]-row["ordered_s"]
                row["saved_s"] = delta
                row["wins"] = int(delta>1e-9)
                row["losses"] = int(delta< -1e-9)
                for group in ("all",case["stop"]):
                    out[group,policy].update(row)
    base = next(r for r in prior["rows"] if r["group"]=="all" and r["policy"]=="native"
                and r["setup_us"]==100 and r["post_us"]==25)
    check(all(out["all","pages"][k]==base[k] for k in ("positions","issued_B","useful_B","unused_B")),
          "forecast totals")
    check(abs(out["all","pages"]["charged_s"]-base["after_s"])<1e-7,"forecast floor")
    metrics, rows = {}, []
    for (group,policy),tally in sorted(out.items()):
        name = f"{group}_{policy.replace('-','_')}"
        avg = {k:v/tally["positions"] for k,v in tally.items()}
        rows.append(dict(group=group,policy=policy,totals=tally,mean=avg))
        if group=="all":
            metrics[name+"_minimum_lead_us"] = margin[policy]*1e6
            metrics[name+"_max_jobs"] = peaks[policy]
            for key in ("ordered_s","charged_s","total_jobs","wait_s","saved_s","unused_B","pi_calls"):
                metrics[f"{name}_{key}"] = avg[key]
            for key in ("early_retained","resident_reloads","wrong_reused","positions","wins","losses"):
                metrics[f"{name}_{key}"] = tally[key]
        else:
            metrics[name+"_ordered_s"] = avg["ordered_s"]
            metrics[name+"_saved_s"] = avg["saved_s"]
    details = []
    for layer in (0,1):
        pieces = requests(layer)
        sectors = GEOMETRY["expert_media_B_by_layer"][layer]//SECTOR
        details.append(dict(layer=layer,sectors=sectors,commands=commands(sectors),
                            fifth_gate=[b-a for k,i,a,b in pieces if k=="gate" and i==4],
                            pieces=pieces))
    metrics.update(slot_B=PITCH,slots=CAPACITY,temporary_B=TOP_K*PITCH,
                   attention_us=ATTENTION*1e6,aligned_page_B=PAGE,pi_Bps=PI,sd_Bps=SD,
                   three_pages_plus_111_slack_us=(ATTENTION-SETUP-4*POST-(3*MAX_JOB+111)*SECTOR/SD)*1e6)
    return dict(metrics=metrics,geometry=GEOMETRY,rows=rows,details=details)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    native, forecasts = (json.loads(sys.stdin.readline()) for _ in range(2))
    with gzip.open(args.ledger,"rt") as fb:
        frozen = json.load(fb)
    result = replay(native,forecasts,frozen,json.loads(args.prior.read_text()))
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result["metrics"]))
