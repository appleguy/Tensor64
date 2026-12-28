"""Price two *different* compact T1 completions with the ordered SD/PI model.

Read Q6 demand, Q6 forecast, Q4 demand, Q4 forecast as four JSON lines.
Only the prompt IDs are paired. A final LF or capped choice is scored once
and is never fed back. Emit aggregate and per-request costs, without text.
"""

import argparse
from collections import defaultdict
import csv
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median
import sys

from .sc64_joint.t1_ordered import score
from .t1_packed import PI, SD, replay
from .t1_traffic import CAPACITY, EXPERTS, LAYERS, TOP_K

FORMATS = {"q6": "q4", "q4": "q4-head"}  # Key = tied format. Both bodies are Q4.
LF = 206
PHASES = ("prefill", "later")
FIELDS = ("positions", "pi_B", "sd_B", "unused_B", "useful_B", "issued_B",
          "hits", "reads", "demand_jobs", "pi_fragments", "held_to_join",
          "setup_s", "forecast_grant_s", "demand_grant_s", "seam_s", "fees_s",
          "head_serial_s", "floor_s", "extra_s", "ordered_s", "miss_after")


def validate(demand, forecast):
    """Validate one free trajectory before binding its own grants."""
    by_id = {}
    for item, predictions in zip(demand["cases"], forecast["cases"], strict=True):
        name = item["case"]
        if name in by_id or predictions["case"] != name:
            raise ValueError(f"duplicate or mismatched case {name}")
        prompt, ids, end = item["prompt"], item["predictions"], item["stop"]
        if not prompt or not ids or end not in ("lf", "cap"):
            raise ValueError(f"missing prompt, choice or terminal in {name}")
        if (LF in ids[:-1] or (ids[-1] == LF) != (end == "lf") or
                (end == "cap" and len(prompt) + len(ids) != CAPACITY)):
            raise ValueError(f"incorrect stopping point in {name}")
        if len(item["routes"]) != len(prompt) + len(ids) - 1:
            raise ValueError(f"terminal fed back or missing routes in {name}")
        hints = predictions["forecasts"]
        if len(hints) != len(ids)-1 or any(
                len(layers) != LAYERS or any(
                    len(row) != TOP_K or len(set(row)) != TOP_K or any(
                        type(k) is not int or not 0 <= k < EXPERTS for k in row)
                    for row in layers) for layers in hints):
            raise ValueError(f"invalid before-attention forecasts in {name}")
        by_id[name] = item
    if not by_id:
        raise ValueError("empty panel")
    return by_id


def paired_inputs(tapes):
    indexed = {arm: validate(*tapes[arm]) for arm in FORMATS}
    for arm, (demand, forecast) in tapes.items():
        if demand.get("compact_tied", arm + "_K") != arm + "_K":
            raise ValueError("incorrect tied table for demand history")
        for field in ("compact_tied", "checkpoint", "tokenizer_sha256", "panel_sha256",
                      "saved_zhash", "counts", "context"):
            if field in demand and forecast.get(field) != demand[field]:
                raise ValueError(f"{arm} forecast mismatch for {field}")
    if indexed["q6"].keys() != indexed["q4"].keys():
        raise ValueError("nonmatching case IDs")
    for name, left in indexed["q6"].items():
        if left["prompt"] != indexed["q4"][name]["prompt"]:
            raise ValueError(f"different prompt in {name}")
    return indexed


def ordered(demand, hints, mib, kind):
    # Build the volume reference on the same trajectory in memory. The original
    # ordered scorer checks every parent position, allocation and wire count.
    expected = []

    def record(case, stop, position, counts):
        expected.append(dict(case=case, stop=stop, position=position, **counts))

    parent = replay(demand, hints, mib, kind=kind, observe=record)
    result, rows = score(demand, hints, mib, kind, json.loads(json.dumps(parent)), expected)
    charges = parent["startup"]
    startup = dict(charges, seconds=charges["sd_B"]/SD + charges["pi_B"]/PI)
    return startup, result, rows


def phase_sums(rows):
    return {field: sum(row.get(field, 0) for row in rows) for field in FIELDS}


def request_costs(inputs, rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = row["case"]
        if row["stop"] != inputs[name]["stop"]:
            raise ValueError(f"changed terminal for {name}")
        phase, i = row["position"].split(":")
        grouped[name][phase].append((int(i), row))
    if grouped.keys() != inputs.keys():
        raise ValueError("missing requests")
    requests = {}
    for name, item in inputs.items():
        p, n = len(item["prompt"]), len(item["predictions"])
        charges = dict(case=name, stop=item["stop"], prompt=p, decisions=n)
        for phase, expected in (("prefill", range(0, p, 32)), ("later", range(1, n))):
            entries = grouped[name][phase]
            if [i for i, _ in entries] != list(expected):
                raise ValueError(f"missing or repeated choices in {name} {phase}")
            charges[phase] = phase_sums([row for _, row in entries])
        if charges["prefill"]["positions"] != 1 or charges["later"]["positions"] != n-1:
            raise ValueError(f"wrong prediction count in {name}")
        charges["seconds"] = sum(charges[ph]["ordered_s"] for ph in PHASES)
        requests[name] = charges
    return requests


def summary(cases):
    n = len(cases)
    if not n:
        return {"requests": 0}
    phases = {ph: phase_sums([r[ph] for r in cases]) for ph in PHASES}
    first, later = (phases[k]["ordered_s"] for k in PHASES)
    steps = phases["later"]["positions"]
    return dict(requests=n, prompt=sum(r["prompt"] for r in cases),
                decisions=sum(r["decisions"] for r in cases),
                lf=sum(r["stop"] == "lf" for r in cases),
                caps=sum(r["stop"] == "cap" for r in cases),
                first_s_per_request=first/n,
                later_s_per_position=later/steps if steps else None,
                later_positions=steps, total_s=first+later,
                mean_s=(first+later)/n, median_s=median(r["seconds"] for r in cases),
                **phases)


def compare(requests):
    """Paired totals for disjoint stop outcomes and each format's own LF group."""
    groups = defaultdict(list)
    pairs = []
    for name in sorted(requests["q6"]):
        left, right = (requests[a][name] for a in FORMATS)
        pair = (left, right)
        groups["all"].append(pair)
        groups[left["stop"] + "_" + right["stop"]].append(pair)
        record = {"case": name, "prompt": left["prompt"]}
        for arm, entry in zip(FORMATS, pair):
            for key in ("stop", "decisions", "seconds"):
                record[f"{arm}_{key}"] = entry[key]
            for phase in PHASES:
                for key in ("ordered_s", "sd_B", "pi_B", "unused_B", "fees_s", "miss_after"):
                    record[f"{arm}_{phase}_{key}"] = entry[phase][key]
        record["q4_minus_q6_s"] = right["seconds"] - left["seconds"]
        pairs.append(record)
    paired = {}
    for key, subset in groups.items():
        deltas = [b["seconds"]-a["seconds"] for a,b in subset]
        results = {arm: summary([pair[i] for pair in subset]) for i,arm in enumerate(FORMATS)}
        delta = fsum(deltas)
        if not isclose(delta, results["q4"]["total_s"] - results["q6"]["total_s"], abs_tol=1e-8):
            raise ValueError("mismatched totals")
        paired[key] = dict(results, q4_minus_q6_s=delta, median_delta_s=median(deltas),
                           q4_faster=sum(d < -1e-9 for d in deltas),
                           q6_faster=sum(d > 1e-9 for d in deltas),
                           ties=sum(abs(d) <= 1e-9 for d in deltas))
    own = {arm: {stop: summary([r for r in records.values() if r["stop"] == stop])
                 for stop in ("lf", "cap")} for arm,records in requests.items()}
    return paired, own, pairs


def evaluate(tapes, *, cross=False, budgets=(48, 56)):
    index = paired_inputs(tapes)
    out = {"PI_Bps": PI, "SD_Bps": SD, "capacities": {}, "metrics": {}}
    for mib in budgets:
        requests, placement, starts, crossed = {}, {}, {}, {}
        for arm, kind in FORMATS.items():
            starts[arm], sim, rows = ordered(*tapes[arm], mib, kind)
            placement[arm] = sim["geometry"]
            requests[arm] = request_costs(index[arm], rows)
            if cross:
                other = "q4" if arm == "q6" else "q6"
                _, _, swapped = ordered(*tapes[arm], mib, FORMATS[other])
                values = request_costs(index[arm], swapped)
                crossed[arm + "_history_" + other + "_geometry"] = summary(list(values.values()))
        paired, own, pairs = compare(requests)
        result = dict(paired=paired, own=own, startup=starts, geometry=placement,
                      requests=pairs, fixed_history_cross=crossed)
        out["capacities"][str(mib)] = result
        for key, group in paired.items():
            stem = f"m{mib}_{key}"
            for field in ("q4_minus_q6_s", "q6_faster", "q4_faster", "ties"):
                out["metrics"][stem+"_"+field] = group[field]
            for arm in FORMATS:
                s = group[arm]
                for field in ("requests", "decisions", "total_s", "mean_s", "first_s_per_request",
                              "later_s_per_position", "later_positions", "lf", "caps"):
                    if s[field] is not None:
                        out["metrics"][f"{stem}_{arm}_{field}"] = s[field]
        for arm in FORMATS:
            total = paired["all"][arm]["total_s"]
            boot = starts[arm]["seconds"]
            n = len(pairs)
            result.setdefault("including_startup", {})[arm] = dict(
                once_s=total+boot, per_request_s=total+n*boot)
            out["metrics"][f"m{mib}_all_{arm}_once_s"] = total+boot
    return out


def save(result, out):
    out.mkdir(exist_ok=True, parents=True)
    for mib, data in result["capacities"].items():
        with (out/f"pairs-{mib}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data["requests"][0]))
            writer.writeheader()
            writer.writerows(data["requests"])
    (out/"score.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write summaries and per-request CSV")
    parser.add_argument("--cross", action="store_true", help="also vary only layout within each history")
    args = parser.parse_args()
    tapes = {arm: [json.loads(sys.stdin.readline()) for _ in range(2)] for arm in FORMATS}
    result = evaluate(tapes, cross=args.cross)
    if args.out:
        save(result, args.out)
    else:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
