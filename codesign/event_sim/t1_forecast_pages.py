"""Compare T1 prefix issue limits with retained and right-sized reservations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from .sc64_joint.t1_ordered import Arena, schedule
from .t1_packed import HEAD, PAGE, PI, SD, SETUP, forecast_capacity, placement, replay
from .t1_traffic import SECTOR, TOP_K, layout, model_geometry, pad


def allocation(mib, kind, pages, *, mirrored=False):
    ref = model_geometry(layout(kind), mib, 3)
    fixed = ref["fixed_media_B"] - (0 if mirrored else ref["retained_head_B"])
    fixed = pad(fixed, SECTOR)
    return placement(mib, fixed, ref["expert_media_B_by_layer"], forecast_pages=pages)


def run(tape, forecasts, mib, kind, limit, pages, *, mirrored=False, observe=None):
    geo = allocation(mib, kind, pages, mirrored=mirrored)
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
        if observe is not None:
            observe(case, stop, position, cost)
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
                    forecast_limit=limit, forecast_pages=pages, mirrored=mirrored)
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


def timing_key(geo, limit, capacity):
    """Uniform page shifts cost the same under the current address-free rates."""
    return (limit > 0, min(limit, capacity),
            tuple((size, tuple(tail % PAGE for _, tail in slots))
                  for size, slots in geo["pools"].items()),
            tuple(tail % PAGE for _, tail in geo["bypass"]))


def discovery_arms(mib, kind, *, mirrored=False):
    """Enumerate valid placements before any trace work."""
    window = sum(block.payload for block in layout(kind).attention)/PI
    capacity = forecast_capacity(window)
    invoked = [(3, 3), (0, 3)]
    invoked.extend((issue, pages) for pages in range(TOP_K+1) for issue in range(pages+1)
                   if (issue, pages) not in ((3, 3), (0, 3)))
    candidates, rejected = {}, {}
    for issue, pages in invoked:
        name = f"issue{issue}_pages{pages}"
        try:
            geo = allocation(mib, kind, pages, mirrored=mirrored)
        except ValueError as error:
            rejected[name] = str(error)
            continue
        candidates[name] = (issue, pages, geo, timing_key(geo, issue, capacity))
    return capacity, candidates, rejected


def objective(candidate):
    totals = candidate["cohorts"]["all"].values()
    return (sum(phase["totals"]["ordered_s"] for phase in totals),
            sum(phase["totals"]["sd_B"] for phase in totals),
            sum(phase["totals"]["pi_B"] for phase in totals),
            candidate["forecast_pages"],
            -candidate["geometry"]["slack_B"],
            *(-n for n in candidate["geometry"]["slots_by_size"].values()))


def frontier(candidates):
    values = {name: objective(candidate) for name, candidate in candidates.items()}
    keep = [name for name, value in values.items() if not any(
            other != value and all(a <= b for a, b in zip(other, value))
            for other in values.values())]
    return sorted(keep, key=values.__getitem__)


def discover(tape, forecasts, mib, kind, *, mirrored=False, observe=None):
    """Evaluate each distinct feasible timing once, while reporting every layout."""
    capacity, arms, rejected = discovery_arms(mib, kind, mirrored=mirrored)
    candidates, priced = {}, {}
    control = disabled = baseline = None
    for name, (issue, pages, geo, signature) in arms.items():
        if signature in priced:
            source = priced[signature]
            cohorts = candidates[source]["cohorts"]
        else:
            result, positions = run(tape, forecasts, mib, kind, issue, pages, mirrored=mirrored,
                                    observe=observe if (issue, pages) == (3, 3) else None)
            if (issue, pages) == (3, 3):
                control, baseline = result, positions
            if (issue, pages) == (0, 3):
                disabled = result
            cohorts = summarize(baseline if baseline is not None else positions, positions)
            priced[signature] = source = name
        candidates[name] = dict(
            forecast_limit=issue, forecast_pages=pages, usable_limit=min(issue, capacity),
            priced_as=source,
            geometry={k: v for k, v in geo.items() if k not in ("pools", "bypass", "forecast")},
            cohorts=cohorts)
    finalists = frontier(candidates)
    result = dict(prefix_B=PAGE, bypass_packets=TOP_K, donor_issue_capacity=capacity,
                  candidates=candidates, rejected=rejected, distinct_replays=len(priced),
                  selected=finalists[0], frontier=finalists)
    return result, control, disabled


def replay_selected(tape, forecasts, mib, kind, selection, *, mirrored=False):
    """Replay exact selected addresses and return ordered totals and position rows.

    Pass the chosen entry from `plan["candidates"]`, or a mapping with
    `forecast_limit` and `forecast_pages`. The returned data is separate from
    the legacy packed control. A plan's `priced_as` alias is used only during
    discovery and never substitutes for these addresses.
    """
    limit, pages = selection["forecast_limit"], selection["forecast_pages"]
    result, positions = run(tape, forecasts, mib, kind, limit, pages, mirrored=mirrored)
    aggregates = summarize(positions, positions)
    if "geometry" in selection and (json.dumps(result["geometry"], sort_keys=True) !=
                                    json.dumps(selection["geometry"], sort_keys=True)):
        raise ValueError("selected replay changed geometry")
    paired_fields = {"delta_ordered_s", "removed_sd_B", "removed_pi_B", "wins", "losses"}
    for group, phases in aggregates.items():
        for phase, data in phases.items():
            totals = {k: v for k, v in data["totals"].items() if k not in paired_fields}
            if "cohorts" in selection:
                planned = selection["cohorts"][group][phase]["totals"]
                if any(planned.get(k) != v for k, v in totals.items()):
                    raise ValueError("selected replay changed ordered costs or bytes")
            result["cohorts"][group][phase] = Counter(totals)
    window = sum(block.payload for block in layout(kind).attention)/PI
    result["selection"] = dict(forecast_limit=limit, forecast_pages=pages, mirrored=mirrored,
                               usable_limit=min(limit, forecast_capacity(window)),
                               objective="pooled_prefill_plus_later_ordered_s")
    ledger = [dict(case=case, stop=stop, position=label, **row)
              for case, stop, label, row in positions]
    return result, ledger


def compare(tape, forecasts, *, kind="q4-head", budgets=(48, 56)):
    window = sum(block.payload for block in layout(kind).attention)/PI
    result = dict(kind=kind, SD_Bps=SD, PI_Bps=PI, attention_window_s=window,
                  first_prefix_group_s=[0] + [SETUP + n*(PAGE/SD+HEAD) for n in range(1, TOP_K+1)],
                  sizes={}, metrics={}, rejected={})
    for mib in budgets:
        # Keep this standalone comparison on the packed entry's placement
        # menu. Replay each geometry here for its exact startup record.
        _, arms, result["rejected"][mib] = discovery_arms(mib, kind)
        control, original = run(tape, forecasts, mib, kind, 3, 3)
        entry = result["sizes"][mib] = {}
        for name, (limit, pages, _, _) in arms.items():
            current, positions = ((control, original) if (limit, pages) == (3, 3)
                                  else run(tape, forecasts, mib, kind, limit, pages))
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
