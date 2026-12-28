"""Natural compact replies under alternate physical service orders, same grants.

Each tape keeps its own stop and predictions. Recreate the .336 request ledger
before comparing cuts, resident-first reads, and the paired intervention.
"""
import argparse
from collections import Counter
import csv
import json
from math import fsum, isclose
from pathlib import Path
import sys

from ..t1_natural import FORMATS, PHASES, compare, ordered, paired_inputs, request_costs
from .ledger import check
from .t1_stream import score

MODES = ("ordered", "cut", "resident", "both")


def service(rows, times, mode):
    """Replace only the rank-service term. All counts and fees are immutable."""
    for row, estimate in zip(rows, times, strict=True):
        check(all(row[k] == estimate[k] for k in ("case","stop","position")), "mismatched step")
        check(isclose(row["ordered_s"],estimate["ordered"],abs_tol=1e-10), "changed control")
        if mode=="ordered":
            yield row
            continue
        value = estimate[mode]
        check(row["floor_s"]-1e-10 <= value <= row["ordered_s"]+1e-10, "invalid service saving")
        out = dict(row,ordered_s=value,extra_s=value-row["floor_s"])
        if row["position"].startswith("later:"):
            out["miss_after"] = int(value>1.2)
        yield out


def pair_rows(reports):
    """One record per prompt and capacity. No generated tokens are retained."""
    pairs = []
    for results in zip(*(reports[m]["requests"] for m in MODES), strict=True):
        base = results[0]
        row = dict(case=base["case"],prompt=base["prompt"],
                   group=base["q6_stop"]+"_"+base["q4_stop"])
        for arm in FORMATS:
            row[arm+"_decisions"] = base[arm+"_decisions"]
        for mode, sample in zip(MODES,results,strict=True):
            check(sample["case"]==base["case"],"mispaired request")
            row[mode+"_q4_minus_q6_s"] = sample["q4_minus_q6_s"]
            for arm in FORMATS:
                stem = arm+"_"+mode
                row[stem+"_s"] = sample[arm+"_seconds"]
                row[stem+"_save_s"] = base[arm+"_seconds"]-sample[arm+"_seconds"]
                for phase in PHASES:
                    row[stem+"_"+phase+"_s"] = sample[arm+"_"+phase+"_ordered_s"]
        pairs.append(row)
    return pairs


def aggregate(reports, pairs):
    effects = {}
    for key, base in reports["ordered"]["paired"].items():
        subset = [p for p in pairs if key=="all" or p["group"]==key]
        effects[key] = {}
        for mode in MODES[1:]:
            detail = {}
            for arm in FORMATS:
                prior = base[arm]
                after = reports[mode]["paired"][key][arm]
                saved = [p[arm+"_"+mode+"_save_s"] for p in subset]
                check(isclose(fsum(saved),prior["total_s"]-after["total_s"],abs_tol=1e-8),
                      "unreconciled request total")
                detail[arm] = dict(requests=len(saved),saved_s=fsum(saved),
                                   mean_saved_s=fsum(saved)/len(saved),
                                   wins=sum(s>1e-9 for s in saved), losses=sum(s< -1e-9 for s in saved),
                                   ties=sum(abs(s)<=1e-9 for s in saved),
                                   later_misses=after["later"]["miss_after"])
            old = [p["ordered_q4_minus_q6_s"] for p in subset]
            new = [p[mode+"_q4_minus_q6_s"] for p in subset]
            detail["q4_to_q6"] = sum(x < -1e-9 and y > 1e-9 for x,y in zip(old,new))
            detail["q6_to_q4"] = sum(x > 1e-9 and y < -1e-9 for x,y in zip(old,new))
            effects[key][mode] = detail
    return effects


def sensitivity(tapes, parent, budgets=(48,56)):
    inputs = paired_inputs(tapes)
    output, metrics = {}, {}
    for mib in budgets:
        controls = parent["capacities"][str(mib)]
        variants = {m:{} for m in MODES}
        for arm,kind in FORMATS.items():
            bootstrap, ref, rows = ordered(*tapes[arm],mib,kind)
            check(bootstrap==controls["startup"][arm] and
                  json.loads(json.dumps(ref["geometry"]))==controls["geometry"][arm],"placement drift")
            _, changed = score(*tapes[arm],mib,rows,kind=kind,modes=MODES)
            for mode in MODES:
                variants[mode][arm] = request_costs(inputs[arm],service(rows,changed,mode))
        reports = {}
        for mode, requests in variants.items():
            paired, own, cases = compare(requests)
            reports[mode] = dict(paired=paired,own=own,requests=cases)
            if mode=="ordered":
                for field, value in reports[mode].items():
                    check(value==controls[field],f"changed .336 {field} at {mib}")
            for key, group in paired.items():
                stem = f"m{mib}_{key}_{mode}_"
                for field in ("q4_minus_q6_s","q4_faster","q6_faster"):
                    metrics[stem+field] = group[field]
                for arm in FORMATS:
                    for field in ("total_s","later_s_per_position","first_s_per_request"):
                        if group[arm][field] is not None:
                            metrics[stem+arm+"_"+field] = group[arm][field]
        pairs = pair_rows(reports)
        effects = aggregate(reports,pairs)
        for mode, report in reports.items():
            del report["requests"]
            report["with_one_start_s"] = {
                arm:report["paired"]["all"][arm]["total_s"]+controls["startup"][arm]["seconds"]
                for arm in FORMATS}
        output[str(mib)] = dict(schedules=reports, gain=effects, requests=pairs,
                                startup=controls["startup"], geometry=controls["geometry"])
    return dict(capacities=output, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    prior = json.loads(args.parent.read_text())
    tapes = {a:[json.loads(sys.stdin.readline()) for _ in range(2)] for a in FORMATS}
    for arm,(demand,forecast) in tapes.items():
        check(forecast["native_zhash"]==prior["source_zhash"][arm+"_k-routes.json"]
              and (demand["source_job"],forecast["native_job"])==(1114,1115),"wrong native inputs")
    result = sensitivity(tapes,prior)
    result["source_zhash"] = prior["source_zhash"]
    for mib,record in result["capacities"].items():
        pairs = record["requests"]
        check(Counter(r["group"] for r in pairs)=={"lf_lf":56,"lf_cap":3,"cap_cap":5},
              "unexpected stop groups")
        with (args.out/f"pairs-{mib}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        for group, row in record["schedules"]["both"]["paired"].items():
            print(mib,group,*(round(row[a]["total_s"],6) for a in FORMATS),
                  round(row["q4_minus_q6_s"],6))
    with (args.out/"score.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
