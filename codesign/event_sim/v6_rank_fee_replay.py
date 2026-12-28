"""Replace the frozen .65 lookup fee on already-paired expert ledgers."""
import argparse
from collections import Counter
import gzip
import json
from math import ceil
from pathlib import Path

from .v6_contention_replay import BASES, IDENTITY, JOIN, ORDER, load

HZ = 46_875_000
SHAPES = {4*1332*512: "q4", 4*1518*512: "q6"}
FORMATS = ("q6", "q4", "q4", "q6", "q4", "q4", "q6", "q4", "q4", "q6", "q6", "q6")
WORK_TERMS = ("exposed", "work", "idle_wait", "host_gap", "publish", "read_cost", "gate_cost")


def fees(q4, q6, q4_order_high):
    """Each shape maps to (changed order, identity order) costs in Count."""
    return {
        "primary": {"q4": (q4["changed_nominal"], q4["unchanged_nominal"]),
                    "q6": (q6["changed_nominal"], q6["unchanged_nominal"])},
        "conservative": {"q4": (q4["changed_selector"]+ceil(q4["order_excluding_pi_delta"]),
                                q4["unchanged_nominal"]),
                         "q6": (q6["changed_nominal"], q6["unchanged_nominal"])},
        "upper": {"q4": (q4["changed_high"]+ceil(q4_order_high), q4["unchanged_high"]),
                  "q6": (q6["changed_high"], q6["unchanged_high"])},
        "outer_signed": {"q4": (q4["lookup_total_delta"], q4["indexed_total_delta"]),
                         "q6": (q6["ac_total_delta"], q6["ac_total_delta"])},
    }


def layer_delta(old, lookup, quotes):
    for field in ("id", "step", "layer", "keys", "early_slate", "early_jobs", "cursor",
                  "body_wrap_count", "combine_count", "terminal_window"):
        if old[field] != lookup[field]:
            raise ValueError(f"unmatched layer field {field}")
    perm = lookup["service_to_logical"]
    if (sorted(perm) != IDENTITY or [old["keys"][j] for j in perm] != lookup["service_keys"]
            or any([old[k][j] for j in perm] != lookup[k] for k in ("depths", "owners"))):
        raise ValueError("unmatched service order")
    before, after = old["components"], lookup["components"]
    for field in ("pi_bytes", "demand_sectors", "pi", "cold_jobs"):
        if before[field] != after[field]:
            raise ValueError(f"unmatched traffic field {field}")
    shape = SHAPES[before["pi_bytes"]]
    if shape != FORMATS[old["layer"]]:
        raise ValueError("unexpected down format")
    charged = lookup["selector_count"]
    if charged != 512 or lookup["controller_count"]-old["controller_count"] != charged:
        raise ValueError("unexpected archived selector")
    changed = perm != IDENTITY
    archived = old["expert_count"] - lookup["expert_count"]
    gross = archived + charged
    replacement = {scenario: costs[shape][not changed] for scenario, costs in quotes.items()}
    parts = {term: before[term]-after[term] for term in WORK_TERMS}
    if sum(parts.values()) != gross:
        raise ValueError("gross work ledger does not close")
    return dict(shape=shape, changed=changed, archived=archived, gross=gross,
                replacement=replacement, gains={name: gross-fee for name, fee in replacement.items()},
                service_to_logical=perm, original_keys=old["keys"], logical_depths=old["depths"],
                pi_bytes=before["pi_bytes"], demand_sectors=before["demand_sectors"], parts=parts)


def per_donor(old, lookup, positions, quotes):
    rows = iter(zip(old, lookup, strict=True))
    result = []
    witnesses = {}
    totals = {name: Counter() for name in quotes}
    parts = Counter()
    layout = Counter()
    archived = gross = pi_bytes = demand_sectors = 0
    for pos in positions:
        gains = Counter()
        for layer in range(12):
            a, b = next(rows)
            if [a["id"], a["step"]] != pos or a["layer"] != layer:
                raise ValueError("unexpected position index")
            row = layer_delta(a, b, quotes)
            archived += row["archived"]
            gross += row["gross"]
            pi_bytes += row["pi_bytes"]
            demand_sectors += row["demand_sectors"]
            parts.update(row["parts"])
            layout[row["shape"]+("_changed" if row["changed"] else "_identity")] += 1
            gains.update(row["gains"])
            if pos == ["b01", 1] and layer in (2, 11):
                witnesses[layer] = row
        for name, gain in gains.items():
            totals[name].update(saved=gain, wins=int(gain > 0), losses=int(gain < 0), ties=int(gain == 0))
        result.append([gains[name] for name in quotes])
    if next(rows, None) is not None:
        raise ValueError("extra ledger rows")
    n = len(positions)
    for summary in totals.values():
        summary["mean_saved_ms"] = summary["saved"]*1000/(HZ*n)
        summary["replacement_mean_count"] = (gross-summary["saved"])/n
    return dict(totals=totals, witnesses=witnesses, position_gains_count=result,
                layout_layers=layout, gross=gross, archived=archived, gross_parts=parts,
                matched_pi_bytes=pi_bytes, matched_demand_sectors=demand_sectors)


def read_ledger(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def read_history(root, history, base, quotes):
    old = read_ledger(root / base / "prices.json.gz")
    lookup = read_ledger(root / ORDER / history / "prices.json.gz")
    headers = ("schema", "position_index", "cohort", "training_prompts", "pin_sectors", "route_source")
    if any(old[k] != lookup[k] for k in headers) or old["results"].keys() != lookup["results"].keys():
        raise ValueError("unmatched episode or ledger")
    positions = old["position_index"]
    donors = {arm["donor"]: per_donor(arm["rows"], lookup["results"][key]["rows"], positions, quotes)
              for key, arm in old["results"].items()}
    if len(positions) != old["positions"] or old["positions"] != lookup["positions"]:
        raise ValueError("unmatched position count")
    return dict(position_index=positions, donors=donors)


def run(root):
    physical = {shape: load(root / JOIN / f"logical/physical/{shape}/score.json")
                for shape in ("q4", "q6")}
    q4_high = physical["q4"]["pairs"]["order"]["ranges"]["excluding_pi"][1]
    quotes = fees(physical["q4"]["metrics"], physical["q6"]["metrics"], q4_high)
    histories = {history: read_history(root, history, base, quotes) for history, base in BASES.items()}
    metrics = {}
    for history, data in histories.items():
        metrics[f"{history}_positions"] = len(data["position_index"])
        for donor, evidence in data["donors"].items():
            for trial, summary in evidence["totals"].items():
                key = f"{history}_{donor}_{trial}"
                for field in ("mean_saved_ms", "wins", "losses", "ties"):
                    metrics[f"{key}_{field}"] = summary[field]
    return dict(count_hz=HZ, fees=quotes, position_gain_columns=list(quotes),
                physical_metrics={k: v["metrics"] for k, v in physical.items()},
                histories=histories, metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="resource-limits evidence directory")
    args = parser.parse_args()
    print(json.dumps(run(args.root), separators=(",", ":")))


if __name__ == "__main__":
    main()
