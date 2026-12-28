"""S5 CPU release policy with a causal choice per input position.

Price full and intermediate rows separately. Learn release rules from
odd positions at equal weight, without reading any evaluation lengths.
Apply the base rule unchanged to the dispatch and conversion sensitivities.
"""
import argparse
from itertools import product
import json
from multiprocessing import get_context
import sys

from .native_klm_attention import policy
from .native_klm_controller import inputs as controller_inputs, with_rsp
from .native_klm_curve import live_cost
from .native_klm_margin import panel_lengths, summary
from .native_klm_yields import interleave

LAYOUTS = ("kv2_1024", "kv4_1024", "gate_kv2_1024", "gate_kv4_1024",
           "full_kv4_512", "full_gate_kv4_512", "kv4_512", "full_kv2_1024")
FIXED = ("stages", "group", "tile8", "tile16", "tile32", "tile64")
# Saved CPU clocks per duplicate conversion, RSP launch, check, selector in Count.
PRICES = dict(base=(10,112,38,38), high=(10,284,284,112), save5=(5,112,38,38))


def inputs(doc):
    p = controller_inputs(doc)
    p["cases"] = {key:p["cases"][key] for key in LAYOUTS}
    return p


def simulate(p, key, price, first=1, last=128):
    src = p["cases"][key]
    saved, launch, check, _ = PRICES[price]
    stage = with_rsp(policy(p,src,grouped=True,saving=saved),launch=launch,priority=True)
    plain = policy(p,src,grouped=True,saving=saved,issue=False)
    rows = []
    for pos in range(first,last+1):
        row = {}
        for name in FIXED:
            tile = int(name[4:]) if name.startswith("tile") else None
            if tile and tile >= pos:
                # No interior checkpoint in the longest group.
                row[name] = row["group"]
                continue
            case = stage
            if name != "stages":
                case, _ = interleave(p,src,pos,saved,tile,check,launch=launch,plain=plain)
            row[name] = live_cost(case,p["resources"],pos)
        rows.append(row)
    return rows


def block(job):
    key, price, first, last = job
    return key, price, first, simulate(_packet,key,price,first,last)


def replay(p, workers):
    global _packet
    _packet = p
    jobs = [(k,c,n,n+15) for k,c,n in product(p["cases"],PRICES,range(1,129,16))]
    raw = {k:{c:[None]*128 for c in PRICES} for k in p["cases"]}
    def gather(parts):
        for key, price, first, rows in parts:
            raw[key][price][first-1:first+15] = rows
    if workers > 1:
        with get_context("fork").Pool(workers) as pool:
            gather(pool.imap_unordered(block,jobs))
    else:
        gather(map(block,jobs))
    return dict(tick_hz=p["tick_hz"], panel=p["panel"], price_fields=[
        "saved_cycles", "launch_count", "check_count", "selector_count"],
        prices=PRICES, pair_fields=["decode_count","intermediate_count"], positions=raw)


def fit(rows):
    """Odd positions only, equal weight for the two row types. One cut or 16 bins."""
    sums = {name:[0] for name in FIXED}
    for pos, row in enumerate(rows,1):
        for name in FIXED:
            sums[name].append(sums[name][-1] + (sum(row[name]) if pos % 2 else 0))
    def best(a,b):
        return min(FIXED,key=lambda name:sums[name][b]-sums[name][a])
    def score(pair):
        k,a,b = pair
        return sums[a][k]+sums[b][-1]-sums[b][k]
    cut,left,right = min(((i,best(0,i),best(i,128)) for i in range(0,129,2)),key=score)
    bins = [best(i,i+8) for i in range(0,128,8)]
    return dict(cut=cut, early=left, late=right, bins=bins,
                fixed=best(0,128))


def rule(plan, name, pos):
    if name in FIXED:
        return name
    if name == "switch":
        return plan["early"] if pos <= plan["cut"] else plan["late"]
    if name == "bins":
        return plan["bins"][(pos-1)//8]
    raise ValueError("unknown selector")


def apply(rows, plan, name, cost):
    fee = cost if name not in FIXED else 0
    d, m = {}, {}
    for pos,row in enumerate(rows,1):
        a,b = row[rule(plan,name,pos)]
        d[pos],m[pos] = a+fee,b+fee
    return d,m


def totals(panel, d, m):
    prompts, replies, turns = [], [], []
    for length, count in panel["pairs"]:
        prompt = sum(m[j] for j in range(1,length))+d[length]
        reply = sum(d[j] for j in range(length+1,length+count))
        prompts.append(prompt)
        replies.append(reply)
        turns.append(prompt+reply)
    return dict(prefill=prompts, post=replies, turn=turns)


def compare(rows, plan, panel, ms, selector):
    """Give each fixed baseline its strongest aggregate at this load."""
    costs = {}
    stats = {}
    for name in (*FIXED,"switch","bins"):
        d,m = apply(rows,plan,name,selector)
        costs[name] = totals(panel,d,m)
        stats[name] = dict(workload=summary(panel,d,m,ms),
                           held_even_decode_ms=sum(d[n] for n in range(2,129,2))*ms/64,
                           all_decode_ms=sum(d.values())*ms/128,
                           endpoints_ms={n:d[n]*ms for n in (1,16,32,48,64,77,96,128)})
    results = {}
    for target in ("turn","prefill","post"):
        best = min(FIXED,key=lambda n:sum(costs[n][target]))
        base = costs[best][target]
        count = sum((p+n-1 if target == "turn" else p if target == "prefill" else n-1)
                    for p,n in panel["pairs"])
        comparisons = {}
        for name in ("switch","bins"):
            wins = [u-v for u,v in zip(base,costs[name][target])]
            comparisons[name] = dict(saved_mean_ms=sum(wins)*ms/len(wins),
                                     saved_per_row_ms=sum(wins)*ms/count if count else None,
                                     selection_ms=count*selector*ms/len(wins),
                                     fee_break_even_count=selector+sum(wins)/count if count else None,
                                     wins=sum(x>0 for x in wins), losses=sum(x<0 for x in wins),
                                     ties=wins.count(0), saved_ms=[x*ms for x in wins])
        results[target] = dict(best=best, best_mean_ms=sum(base)*ms/len(base), **comparisons)
    # Use one fixed implementation across both phases. Independently winning
    # prefill and decode baselines are useful sensitivities but do not add.
    best = results["turn"]["best"]
    for name in ("switch","bins"):
        row = results["turn"][name]
        for phase in ("prefill","post"):
            row[phase+"_vs_turn_best_ms"] = (
                sum(costs[best][phase])-sum(costs[name][phase]))*ms/len(base)
        assert abs(row["prefill_vs_turn_best_ms"]+row["post_vs_turn_best_ms"]
                   - row["saved_mean_ms"]) < 1e-8
        row["saved_if_selected_at_every_visit_ms"] = (
            row["saved_mean_ms"]-23*row["selection_ms"])
    for target in ("held_even_decode_ms","all_decode_ms"):
        best = min(FIXED,key=lambda n:stats[n][target])
        results[target] = dict(best=best,best_ms=stats[best][target],
                               switch_ms=stats[best][target]-stats["switch"][target],
                               bins_ms=stats[best][target]-stats["bins"][target])
    return dict(policies=stats, compared=results)


def score(grid, panels):
    data = {}
    ms = 1000/grid["tick_hz"]
    for key, rates in grid["positions"].items():
        plan = fit(rates["base"])
        cases = {}
        for price, rows in rates.items():
            fee = grid["prices"][price][-1]
            cases[price] = {k:compare(rows,plan,v,ms,fee) for k,v in panels.items()}
        data[key] = dict(plan=plan, cases=cases)
    return dict(evidence="SIM-UNVALIDATED", allocation=128, panels=panels, results=data,
                scope="Odd live rows in the base clock select the policy before panel lengths. "
                "One selector per input including intermediate rows. Positive saved_ms favors adaptation.")


def hybrid_turns(document, panels):
    """Use the same length pairs on the saved scalar S5 and GDN-2 clocks.

    These curves already include the complete serial reader. They never
    inherit savings from the separate shared-KV release comparison.
    """
    if document["capacity"] != 128:
        raise ValueError("the saved hybrid curves must use the c128 allocation")
    cases = {}
    for key in ("s5", "fp32_low", "fp32_high"):
        raw = document["plans"][key]["curve"]
        decode, middle = ({int(n): v for n, v in raw[field].items()}
                          for field in ("decode_ms", "intermediate_ms"))
        cases[key] = {}
        for name, panel in panels.items():
            rows = totals(panel, decode, middle)
            price = summary(panel, decode, middle, 1)
            assert abs(sum(rows["turn"]) / len(rows["turn"]) - price["mean_serial_turn_ms"]) < 1e-7
            cases[key][name] = dict(price, per_request_ms=rows)
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--replay",action="store_true")
    modes.add_argument("--score",metavar="GRID")
    cli.add_argument("--hybrid", metavar="PRICES",
                     help="also apply --score panels to the original scalar and FP32 hybrid curves")
    cli.add_argument("--workers",type=int,default=1)
    args = cli.parse_args()
    if args.hybrid and not args.score:
        cli.error("--hybrid requires --score")
    doc = json.load(sys.stdin)
    if args.score:
        with open(args.score) as stream:
            grid = json.load(stream)
        panels = {"visitor32":grid["panel"]}
        for name, panel in doc.items():
            if name in panels:
                raise ValueError("duplicate panel")
            panels[name] = panel_lengths(panel)
        out = score(grid,panels)
        if args.hybrid:
            with open(args.hybrid) as stream:
                out["hybrid"] = hybrid_turns(json.load(stream), panels)
    elif args.prepare:
        out = inputs(doc)
    else:
        out = replay(doc if args.replay else inputs(doc),args.workers)
    print(json.dumps(out,separators=(",",":")))
