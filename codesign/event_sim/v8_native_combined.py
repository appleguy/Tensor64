"""Combine the native b18 chain calendar and exact cold-filled cart residency."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

from .v8_native_buffers import chains, projection_runs
from .v8_native_overlap import ATTENTION, EXPERT, STEPS, bands
from .v8_native_residency import EXPERT_SLOT, MIB, PAGE, Experts, key, pin_map, prompt_admissions, rounded, split_pi
from .v8_sd_answer import SECTOR, model_layout, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, guest_arm, observations


@dataclass(frozen=True)
class Transfer:
    resident: bool = False
    extra_pieces: int = 0


def schedule(calls, transfers, order, *, check=0, poll=0, reserve=0, seam=0):
    """One SD command and two exclusive active leases inside one legal chain."""
    misses = deque(i for i, c in enumerate(calls) if not transfers.get(c.index, Transfer()).resident)
    free = deque(range(2))
    live = {}
    pending = None
    now = 0
    out = Counter()

    def issue():
        nonlocal pending, now
        if pending is None and misses and free:
            i = misses.popleft()
            submit, service, _, _ = calls[i].costs[order]
            now += submit
            join = min(service, reserve)
            pending = i, now + service - join, join
            live[i] = free.popleft()
            out["issued"] += 1
            out["max_live"] = max(out["max_live"], len(live))

    def finish(probe):
        nonlocal pending, now
        _, complete, join = pending
        if probe:
            out["polls"] += 1
            now += poll
            if now < complete:
                out["busy"] += 1
                return
        wait = max(0, complete-now) + join
        out["exposed_wait"] += wait
        now += wait
        pending = None

    issue()
    for i, c in enumerate(calls):
        binding = transfers.get(c.index, Transfer())
        submit, sd, drain, _ = c.costs[order]
        work = c.slots//2
        out["original_io"] += submit + sd + drain
        out["work"] += work
        if binding.resident:
            if i in live:
                raise ValueError("resident incorrectly holds a stream page")
            # Preserve every original cost outside the SD service bracket.
            now += submit
            out["deleted_wait"] += sd
        else:
            if i not in live:
                raise ValueError("demand has no active slot")
            if pending is not None and pending[0] == i:
                finish(False)
        issue()
        if binding.resident and pending is not None:
            out["hits_with_pending"] += 1
        extra = binding.extra_pieces*seam
        out["seam_count"] += extra
        now += drain + extra
        if not binding.resident:
            free.append(live.pop(i))
        issue()
        prev = 0
        if check:
            for row in range(check, c.rows, check):
                if not misses or not free:
                    break
                offset = work*row//c.rows
                now += offset-prev
                prev = offset
                if pending is not None:
                    finish(True)
                issue()
        now += work-prev
    if pending is not None or misses or live:
        raise ValueError("chain ended with a live stream lease")
    out["io"] = now - out["work"]
    out["saved"] = out["original_io"] - out["io"]
    return out


def bindings(rows, work, mib, mode):
    active = 2*PAGE
    end = mib*MIB
    plan = [r for r in rows if r.phase == "prefill" and guest_arm(r) == "fast"
            and r.item in ("head", *ATTENTION)]
    plan.sort(key=lambda r: r.item != "head")
    pins, tail = pin_map(plan, active, end, contained=mode == "page")
    expert_base = rounded(tail, PAGE)
    slots = 0 if mode == "page" else (end-expert_base)//EXPERT_SLOT
    pool = Experts(expert_base, slots)
    selected = prompt_admissions(work, slots, len(model_layout()[2])) if mode == "prompt" else None
    ready = set()
    transfers = {}
    for r in rows:
        if guest_arm(r) != "fast":
            continue
        address = pins.get(key(r)) if r.item in ("head", *ATTENTION) else None
        hit = False
        if address is not None:
            hit = key(r) in ready
            ready.add(key(r))
        elif r.item in EXPERT:
            band = work[r.file_call]
            if selected is None or (band.layer, band.expert) in selected:
                address, hit = pool.request(r, band)
        if address is not None:
            pieces = split_pi(address, r.sectors*SECTOR)
            if address < active or address + sum(pieces) > end:
                raise ValueError("resident lease outside exclusive region")
            transfers[r.index] = Transfer(hit, len(pieces)-1)
    return transfers


def check_residency(rows, transfers, frozen):
    totals = defaultdict(Counter)
    for r in rows:
        binding = transfers.get(r.index, Transfer())
        counts = dict(sd_B=0 if binding.resident else r.sectors*SECTOR,
                      pi_B=r.sectors*SECTOR, resident_hit=int(binding.resident),
                      extra_pi_calls=binding.extra_pieces,
                      sd_calls=0 if binding.resident else
                      (1 if guest_arm(r) == "fast" else (r.sectors+15)//16))
        totals[r.phase].update(counts)
        totals["all"].update(counts)
    for phase, tally in totals.items():
        if any(value != frozen["phases"][phase].get(k, 0) for k, value in tally.items()):
            raise ValueError(f".348 residency drift {phase}")
    return totals


def price(parts, serial, transfers, options, fees):
    out = {}
    for phase, reference in serial.items():
        order_rows = []
        for order in range(len(ORDERS)):
            totals = Counter()
            for chunk in chains(parts.get(phase, ()), "chain"):
                totals.update(schedule(chunk, transfers, order, seam=fees, **options))
            order_rows.append(dict(totals, exposed=reference["wall_by_order"][order]-totals["saved"]))
        out[phase] = dict(orders=order_rows,
                          exposed_s=mean(x["exposed"] for x in order_rows)/HZ,
                          saved_s=mean(x.get("saved", 0) for x in order_rows)/HZ)
    return out


def assess(census, physical, tape, routes, scalar, residency, stream):
    donor = observations(physical)
    parts, serial = projection_runs(census, donor, tape, routes, scalar)
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    work = bands(requests, scalar)
    controls = {}
    for control in ("chain_2", "chain_poll2"):
        ref = stream["scenarios"][control]
        result = price(parts, serial, {}, ref["policy"], 0)
        for phase in STEPS:
            if [x["saved"] for x in result[phase]["orders"]] != ref["phases"][phase]["orders_count"]:
                raise ValueError(f".349 control drift {control} {phase}")
        if abs(sum(x["exposed_s"] for x in result.values())-ref["exposed_s"]) > 1e-8:
            raise ValueError(f".349 endpoint drift {control}")
        controls[control] = result

    scenarios, metrics = {}, {}
    for mib in (32, 48, 56):
        for mode in ("page", "packed", "prompt"):
            name = f"{mib}-2-{mode}"
            transfers = bindings(rows, work, mib, mode)
            volume = check_residency(rows, transfers, residency["variants"][name])
            bound = {c.index for phase in parts.values() for c in phase}
            if set(transfers) - bound:
                raise ValueError("resident read has no chain entry")
            arms = {}
            for kind, ref in controls.items():
                for us in (25, 100):
                    fee = round(us * HZ/1e6)
                    scenarios_by_phase = price(parts, serial, transfers, stream["scenarios"][kind]["policy"], fee)
                    key_name = f"{kind}_{us}us"
                    for phase, row in scenarios_by_phase.items():
                        row["incremental_saved_s"] = ref[phase]["exposed_s"]-row["exposed_s"]
                    saved = sum(r["incremental_saved_s"] for r in scenarios_by_phase.values())
                    elapsed = sum(r["exposed_s"] for r in scenarios_by_phase.values())
                    arms[key_name] = dict(exposed_s=elapsed, incremental_saved_s=saved, phases=scenarios_by_phase)
                    metrics[f"{name}_{key_name}_saved_s"] = saved
                    metrics[f"{name}_{key_name}_exposed_s"] = elapsed
            scenarios[name] = dict(volume=volume, clocks=arms)
    return dict(controls=controls, scenarios=scenarios, metrics=metrics,
                task="trial-dlq.12.45.24.353", evidence="SIM-UNVALIDATED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "residency", "stream", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    def load(path):
        return json.loads(path.read_text())

    score = assess(load(args.census), load(args.physical), args.tape.read_text(),
                   args.routes.read_text(), load(args.scalar), load(args.residency), load(args.stream))
    args.out.write_text(json.dumps(score, indent=2)+"\n")


if __name__ == "__main__":
    main()
