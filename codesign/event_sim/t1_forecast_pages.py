"""Compare T1 prefix issue limits with retained and right-sized reservations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from .sc64_joint.t1_ordered import Arena, schedule
from .t1_packed import HEAD, PAGE, PI, SD, SETUP, placement, replay
from .t1_traffic import SECTOR, TOP_K, layout, model_geometry, pad


def allocation(mib, kind, pages):
    ref = model_geometry(layout(kind), mib, 3)
    fixed = pad(ref["fixed_media_B"] - ref["retained_head_B"], SECTOR)
    return placement(mib, fixed, ref["expert_media_B_by_layer"], forecast_pages=pages)


def run(tape, forecasts, mib, kind, limit, pages):
    geo = allocation(mib, kind, pages)
    arena = Arena(geo)
    positions = []
    wave_cost = Counter()

    def wave(leases, blocks, cost, pools, free):
        size = sum(b.payload for b in blocks)
        counts = schedule(leases, blocks)
        if (counts["covered_B"], counts["covered_jobs"], counts["checked_pi"]) != (
                cost["demand_B"], cost["demand_jobs"], cost["pi_fragments"]):
            raise ValueError("ordered service changed bytes or grants")
        if sum(lease.ready_B == PAGE for lease in leases)*PAGE != cost["useful_B"]:
            raise ValueError("early service without a returned prefix")
        wave_cost.update(counts)
        wave_cost["held_to_join"] += arena.joined(leases, size, pools, free)

    def record(case, stop, position, cost):
        row = Counter(cost)
        row.update(wave_cost)
        wave_cost.clear()
        row["ordered_s"] = row["floor_s"] + row["extra_s"]
        row["sd_busy_s"] = row["sd_B"]/SD
        row["pi_busy_s"] = row["pi_B"]/PI
        row["demand_sd_exposed_s"] = row["pi_idle_s"]
        row["demand_sd_hidden_s"] = row["demand_B"]/SD - row["pi_idle_s"]
        row["forecast_sd_busy_s"] = row["issued_B"]/SD
        row["fees_s"] = row["grant_s"] + row["seam_s"]
        row["over_budget"] = int(position.startswith("later:") and row["ordered_s"] > 1.2)
        positions.append((case, stop, position, row))

    result = replay(tape, forecasts, mib, kind=kind, observe=record, observe_wave=wave,
                    forecast_limit=limit, forecast_pages=pages)
    return result, positions


def summarize(baseline, candidate):
    totals = defaultdict(Counter)
    for (case, stop, position, old), (name, end, label, row) in zip(baseline, candidate, strict=True):
        if (case, stop, position, old["positions"], old["pi_B"]) != (
                name, end, label, row["positions"], row["pi_B"]):
            raise ValueError("changed tape or PI payload")
        phase = position.split(":")[0]
        for group in ("all", stop):
            total = totals[group, phase]
            total.update(row)
            total["delta_ordered_s"] += row["ordered_s"] - old["ordered_s"]
            total["removed_sd_B"] += old["sd_B"] - row["sd_B"]
            total["removed_pi_B"] += old["pi_B"] - row["pi_B"]
            total["wins"] += row["ordered_s"] < old["ordered_s"] - 1e-10
            total["losses"] += row["ordered_s"] > old["ordered_s"] + 1e-10
    result = {}
    for (group, phase), counter in totals.items():
        result.setdefault(group, {})[phase] = dict(
            totals=counter, mean={key: value/counter["positions"]
                                  for key, value in counter.items() if counter["positions"]})
    return result


def compare(tape, forecasts, *, kind="q4-head", budgets=(48, 56)):
    window = sum(block.payload for block in layout(kind).attention)/PI
    arms = tuple(dict.fromkeys((limit, pages) for limit in range(TOP_K+1)
                               for pages in (max(3, limit), limit))) + ((3, 4),)
    result = dict(kind=kind, SD_Bps=SD, PI_Bps=PI, attention_window_s=window,
                  first_prefix_group_s=[0] + [SETUP + n*(PAGE/SD+HEAD) for n in range(1, TOP_K+1)],
                  sizes={}, metrics={})
    for mib in budgets:
        control, original = run(tape, forecasts, mib, kind, 3, 3)
        entry = result["sizes"][mib] = {}
        for limit, pages in arms:
            current, positions = ((control, original) if (limit, pages) == (3, 3)
                                  else run(tape, forecasts, mib, kind, limit, pages))
            name = f"issue{limit}_pages{pages}"
            cohorts = summarize(original, positions)
            entry[name] = dict(geometry=current["geometry"], startup=current["startup"], cohorts=cohorts)
            for group, phases in cohorts.items():
                for phase, data in phases.items():
                    for key in ("ordered_s", "delta_ordered_s", "sd_B", "pi_B", "demand_sd_exposed_s"):
                        if key in data["mean"]:
                            result["metrics"][f"m{mib}_{name}_{group}_{phase}_{key}"] = data["mean"][key]
    result["capacity_grid"] = {
        family: {mib: [allocation(mib, family, n) for n in range(TOP_K+1)] for mib in budgets}
        for family in ("mixed", "q4", "q4-head")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("q4-head", "q4", "mixed"), default="q4-head")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tape, forecasts = (json.loads(sys.stdin.readline()) for _ in range(2))
    result = json.dumps(compare(tape, forecasts, kind=args.kind), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
