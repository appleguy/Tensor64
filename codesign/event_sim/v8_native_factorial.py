"""Matched native b18 cartridge transport, residency and Q4 CPU band replay."""

import argparse
from collections import Counter
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean, median

from .v8_native_buffers import chains, projection_runs
from .v8_native_combined import Transfer, bindings, check_residency, schedule
from .v8_native_overlap import bands
from .v8_native_rdram import Chain, Policy
from .v8_sd_answer import SECTOR, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, guest_arm, observations

WORK = "trial-dlq.12.45.24.358"
PHASES = ("init", "prefill", "piece0", "decode1", "piece1", "decode2", "piece2", "decode3")


def treatment(band, rows, skew, scope):
    if band.phase != "prefill" or band.jobs != 23 or band.item not in ("q", "k", "o"):
        return False
    if scope == "shape":
        return True
    return scope == "restricted" and (band.item, rows, skew) == ("q", 241, 224)


def rates(physical):
    """Use the same four matched triplets for both arms."""
    groups = physical["groups"]
    if (physical["hz"] != HZ or len(groups) != 4
            or any(set(g) != {"s", "r", "w"} or not g["s"] > g["w"] > 0 for g in groups)):
        raise ValueError("expected four matched Q4BG triplets")
    scalar = median(g["s"] for g in groups)
    saved = median(g["s"]-g["w"] for g in groups)
    return {"scalar": int(scalar), "whole": int(scalar-saved)}, groups


def with_cpu(parts, rows, work, requests, scope, arm, clocks):
    callback = {r.index: r for r in rows}
    selected = Counter()
    covered = set()
    out = {}
    for phase, calls in parts.items():
        updated = []
        for call in calls:
            i = callback[call.index].file_call
            b = work[i]
            skew = requests[i][1][0] % SECTOR
            if treatment(b, call.rows, skew, scope):
                selected[(b.item, call.rows, skew)] += 1
                covered.add(i)
                count = round(Fraction(clocks[arm]*call.rows, 241))
                updated.append(replace(call, slots=2*count))
            else:
                updated.append(call)
        out[phase] = updated
    all_ids = {i for i, b in work.items() if b.phase == "prefill"}
    eligible = {i for i in all_ids if treatment(
        work[i], (requests[i][1][1]-requests[i][1][0])//432,
        requests[i][1][0] % SECTOR, scope)}
    if eligible != covered:
        raise ValueError("eligible consumer missing a single direct callback")
    return out, [dict(item=k[0], rows=k[1], skew=k[2], calls=v)
                 for k, v in sorted(selected.items())]


def replay(parts, rows, clocks, control, transfers, chained, seam, extra_cpu):
    rows_by_phase = {phase: [] for phase in PHASES}
    for r in rows:
        rows_by_phase[r.phase].append(r)
    phases = {}
    for phase in PHASES:
        calls = parts.get(phase, ())
        chunks = list(chains(calls, "chain")) if chained else [(c,) for c in calls]
        out = []
        for rep in range(len(ORDERS)):
            totals = Counter()
            for chunk in chunks:
                totals.update(schedule(chunk, transfers, rep, seam=seam))
            row = Counter(work=totals["work"]+extra_cpu.get(phase, 0))
            for r in rows_by_phase[phase]:
                t = transfers.get(r.index, Transfer())
                arm = guest_arm(r)
                row["pi_B"] += SECTOR*r.sectors
                row["sd_B"] += 0 if t.resident else SECTOR*r.sectors
                row["sd_calls"] += 0 if t.resident else (1 if arm == "fast" else (r.sectors+15)//16)
                row["extra_pi_pieces"] += t.extra_pieces
                data = clocks[r.sectors][rep]
                if arm == "fast":
                    terms = data["charges"]["fast"]
                    row["sd_wait"] += 0 if t.resident else terms["sd_wait"]
                    row["pi_wait"] += terms["pi_wait"]
                    row["fast_nonwait"] += data["wall"]["fast"]-terms["pi_wait"]-terms["sd_wait"]
                else:
                    row["opaque_stock"] += data["wall"]["direct"]
                    row["opaque_B"] += SECTOR*r.sectors
            bound = sum(c.costs[rep][1] for c in calls if not transfers.get(c.index, Transfer()).resident)
            hidden = bound-totals["exposed_wait"]
            if hidden < 0 or (hidden and not chained):
                raise ValueError("invalid hidden service")
            row["sd_hidden"] = hidden
            row["sd_exposed"] = row["sd_wait"]-hidden
            row["seam"] = row["extra_pi_pieces"]*seam
            row["io"] = control[phase]["wall_by_order"][rep]-totals["saved"]
            if row["io"] != sum(row[k] for k in ("sd_exposed", "pi_wait", "fast_nonwait", "opaque_stock", "seam")):
                raise ValueError("callback clock did not close")
            row["partial"] = row["io"]+row["work"]
            row["pending_hits"] = totals["hits_with_pending"]
            out.append(dict(row))
        phases[phase] = summarize(out)
    phases["all"] = summarize([dict(sum((Counter(phases[p]["orders"][rep]) for p in PHASES), Counter()))
                               for rep in range(len(ORDERS))])
    return phases


class BoundaryChain(Chain):
    """Suppress row checks where the consumer traverses whole prompt planes."""

    def __init__(self, *args, whole_calls, **kwargs):
        super().__init__(*args, **kwargs)
        self.whole_calls = whole_calls
        self.row_policy = self.policy

    def demand(self, i):
        call = self.calls[i]
        self.policy = (replace(self.row_policy, rows=call.rows)
                       if call.index in self.whole_calls else self.row_policy)
        super().demand(i)


def two_landings(parts, original, rows, clocks, work, reference):
    """Uncached .355 sensitivity. Checks on unchanged bands only in whole arm."""
    before = {c.index: c.slots for calls in original.values() for c in calls}
    modified = {c.index for calls in parts.values() for c in calls if before[c.index] != c.slots}
    retained = {r.index: work[r.file_call].retained for r in rows if r.file_call in work}
    result = {}
    for label, policy in (("nominal", Policy()), ("downside", Policy(
            wire_pct=50, sd_blocked=True, cpu_slow_pct=20))):
        phases = {}
        for phase in PHASES:
            orders = []
            for rep in range(len(ORDERS)):
                totals = Counter()
                for chunk in chains(parts.get(phase, ()), "chain"):
                    totals.update(BoundaryChain(chunk, clocks, retained, 2, rep, policy,
                                                whole_calls=modified).run())
                source = reference[phase]["orders"][rep]
                background = source["io"]-sum(sum(c.costs[rep][:3]) for c in parts.get(phase, ()))+source["sd_hidden"]
                io = background + totals["io"]
                orders.append(dict(totals, baseline_io=source["io"], io=io,
                                   partial=source["work"]+io))
            phases[phase] = summarize(orders)
        phases["all"] = summarize([dict(sum((Counter(phases[p]["orders"][rep]) for p in PHASES), Counter()))
                                   for rep in range(len(ORDERS))])
        result[label] = phases
    return result


def summarize(orders):
    avg = {k: mean(row.get(k, 0) for row in orders) for k in set().union(*orders)}
    elapsed_fields = ("work", "partial", "io", "sd_wait", "sd_hidden", "sd_exposed",
                      "pi_wait", "fast_nonwait", "opaque_stock", "seam")
    return dict(orders=orders, mean=avg, seconds={k: avg.get(k, 0)/HZ for k in elapsed_fields})


def effects(grid, binding):
    """Signed differences of savings, with the third factor held explicit."""
    values = {}
    for phase in (*PHASES, "all"):
        def get(transport, resident, math):
            return grid[f"{transport}/{resident}/{math}"][phase]["seconds"]["partial"]

        t0 = get("serial", "none", "scalar")
        c0 = get("chain", "none", "scalar")
        r0 = get("serial", binding, "scalar")
        cr = get("chain", binding, "scalar")
        w0 = get("serial", "none", "whole")
        cw = get("chain", "none", "whole")
        rw = get("serial", binding, "whole")
        crw = get("chain", binding, "whole")
        values[phase] = dict(chain=t0-c0, residency=t0-r0, whole=t0-w0,
                             chain_residency=c0+r0-t0-cr, chain_whole=c0+w0-t0-cw,
                             residency_whole=r0+w0-t0-rw,
                             three_way=t0-c0-r0-w0+cr+cw+rw-crw, combined=t0-crw)
    return values


def assess(census, physical, tape, routes, scalar, residency, stream, combined, cpu, locality):
    clocks = observations(physical)
    parts, control = projection_runs(census, clocks, tape, routes, scalar)
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    work = bands(requests, scalar)
    file_call = {r.index: r.file_call for r in rows}
    matched = {file_call[c.index] for phase in parts.values() for c in phase}
    extra_cpu = Counter()
    for i, b in work.items():
        if i not in matched:
            extra_cpu[b.phase] += b.slots//2
    prices, groups = rates(cpu)
    binds = {"none": {}}
    for mib, mode in ((48, "page"), (32, "packed")):
        name = f"{mib}-2-{mode}"
        binds[name] = bindings(rows, work, mib, mode)
        check_residency(rows, binds[name], residency["variants"][name])
    score = {"task": WORK, "evidence": "SIM-UNVALIDATED", "hz": HZ,
             "donor_orders": ORDERS, "cpu_donor_groups": groups, "cpu_count_per_full_band": prices,
             "locality_line_bytes": {k: locality["prefill"][k]["line_bytes_charged"]
                                     for k in ("scalar-1", "spaced-1", "spaced-whole")},
             "grid": {}, "coverage": {}, "effects_s": {}, "two_rdram_no_residency": {}, "metrics": {}}
    for scope in ("floor", "restricted", "shape"):
        grid = {}
        for arm in ("scalar", "whole") if scope != "floor" else ("scalar",):
            adjusted, coverage = with_cpu(parts, rows, work, requests, scope, arm, prices)
            score["coverage"][scope] = coverage
            for transport in ("serial", "chain"):
                for name, binding in binds.items():
                    for us in (25, 100) if name.startswith("32") else (0,):
                        alias = f"{name}-{us}us" if us else name
                        key = f"{transport}/{alias}/{arm}"
                        phase = replay(adjusted, rows, clocks, control, binding, transport == "chain",
                                       round(us*HZ/1e6), extra_cpu)
                        grid[key] = phase
                        if scope == "floor":
                            for p in PHASES:
                                expected = control[p]["wall_by_order"]
                                if transport == "chain" and name == "none" and p in stream["scenarios"]["chain_2"]["phases"]:
                                    saved = stream["scenarios"]["chain_2"]["phases"][p]["orders_count"]
                                    expected = [x-y for x, y in zip(expected, saved)]
                                elif transport == "chain" and name != "none":
                                    ledger = combined["scenarios"][name]["clocks"][f"chain_2_{us or 25}us"]
                                    expected = [r["exposed"] for r in ledger["phases"][p]["orders"]]
                                elif name != "none":
                                    continue
                                if [r["io"] for r in phase[p]["orders"]] != expected:
                                    raise ValueError(f"frozen transport drift: {key} {p}")
                        score["metrics"][f"{scope}_{key.replace('/', '_')}_partial_s"] = phase["all"]["seconds"]["partial"]
        score["grid"][scope] = grid
        for arm in ("scalar", "whole") if scope != "floor" else ("scalar",):
            adjusted, _ = with_cpu(parts, rows, work, requests, scope, arm, prices)
            # Scalar is row-major even when repriced. Whole uses band fences at changed calls.
            prior = parts if arm == "whole" else adjusted
            result = two_landings(adjusted, prior, rows, clocks, work, grid[f"chain/none/{arm}"])
            score["two_rdram_no_residency"][f"{scope}/{arm}"] = result
            for case, phases in result.items():
                score["metrics"][f"{scope}_{arm}_two_rdram_{case}_io_s"] = phases["all"]["seconds"]["io"]
        if scope != "floor":
            score["effects_s"][scope] = {k: effects(grid, k)
                                          for k in ("48-2-page", "32-2-packed-25us", "32-2-packed-100us")}
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "residency",
                 "stream", "combined", "cpu", "locality", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = vars(args).copy()
    output = data.pop("out")
    inputs = {k: p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
              for k, p in data.items()}
    score = assess(**inputs)
    score["inputs"] = {k: str(p) for k, p in data.items()}
    output.write_text(json.dumps(score, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
