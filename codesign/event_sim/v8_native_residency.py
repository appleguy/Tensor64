"""Cold-first cart residency of exact native b18 file callbacks."""

import argparse
from collections import Counter, OrderedDict, defaultdict
import json
from pathlib import Path
from statistics import mean

from .v8_native_overlap import ATTENTION, EXPERT, bands, transitions
from .v8_sd_answer import SECTOR, model_layout, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, guest_arm, observations, verify_census

PAGE = 128 * 1024
MIB = 1024 * 1024
EXPERT_SLOT = 6 * PAGE
CAPACITIES = (24, 32, 48, 56)


def rounded(value, unit):
    return (value + unit - 1) // unit * unit


def key(row):
    return row.file_sector, row.sectors


def split_pi(address, size):
    if address % SECTOR or size % SECTOR or size <= 0:
        raise ValueError("PI source must be an integral sector extent")
    result = []
    while size:
        piece = min(size, PAGE - address % PAGE)
        result.append(piece)
        address += piece
        size -= piece
    return tuple(result)


def pin_map(plan, start, end, contained=False):
    """Head priority followed by dense, with optional page-contained placement."""
    addresses = {}
    holes = []
    cursor = start
    for row in plan:
        size = row.sectors * SECTOR
        if contained:
            hole = next((i for i, (_, length) in enumerate(holes) if size <= length), None)
            if hole is not None:
                address, length = holes[hole]
                holes[hole] = address + size, length - size
                addresses[key(row)] = address
                continue
            address = rounded(cursor, PAGE) if len(split_pi(cursor, size)) > 1 else cursor
        else:
            address = cursor
        if address + size > end:
            continue
        if address > cursor:
            holes.append((cursor, address - cursor))
        addresses[key(row)] = address
        cursor = address + size
    return addresses, cursor


class Experts:
    """Fixed slots and on-demand LRU; spans live through the complete expert."""

    def __init__(self, first, count):
        self.free = [first + i*EXPERT_SLOT for i in range(count-1, -1, -1)]
        self.live = OrderedDict()
        self.active = None
        self.evictions = 0

    def request(self, row, band):
        tag = band.layer, band.expert
        if band.item == "gate" and band.number == 0:
            self.active = tag
            if tag in self.live:
                self.live.move_to_end(tag)
            elif self.free or self.live:
                if self.free:
                    base = self.free.pop()
                else:
                    _, (base, _) = self.live.popitem(last=False)
                    self.evictions += 1
                self.live[tag] = base, {}
        if self.active != tag:
            raise ValueError("expert invocation started without its gate")
        if tag not in self.live:
            return None, False
        base, pieces = self.live[tag]
        wanted = key(row)
        if wanted in pieces:
            return pieces[wanted], True
        address = base + sum(n*SECTOR for _, n in pieces)
        if address + row.sectors*SECTOR > base + EXPERT_SLOT:
            raise ValueError("expert sector-rounded reads exceed slot")
        pieces[wanted] = address
        return address, False


def prompt_admissions(work, slots, layers):
    """Fixed quota per layer; choose only after that layer's prompt router."""
    visits = defaultdict(dict)
    for band in work.values():
        if band.phase == "prefill" and band.item == "gate" and band.number == 0:
            visits[band.layer][band.expert] = band.jobs
    floor, extra = divmod(slots, layers)
    return {
        (layer, expert)
        for layer, counts in visits.items()
        for expert in sorted(counts, key=lambda e: (-counts[e], e))[:floor + (layer < extra)]
    }


def simulate(rows, work, donor, within, capacity, slots, mode):
    budget = capacity*MIB
    active_end = slots*PAGE
    pins = [r for r in rows if r.phase == "prefill" and guest_arm(r) == "fast"
            and r.item in ("head", *ATTENTION)]
    pins.sort(key=lambda r: r.item != "head")
    mapping, end = pin_map(pins, active_end, budget, contained=mode == "page")
    if mode == "control":
        mapping, end = {}, active_end
    pin_sizes = {group: sum(r.sectors*SECTOR for r in pins if key(r) in mapping
                           and (r.item == "head") == (group == "head"))
                 for group in ("head", "dense")}
    expert_base = rounded(end, PAGE)
    n_expert = (budget-expert_base)//EXPERT_SLOT if mode in ("packed", "prompt") else 0
    pool = Experts(expert_base, n_expert)
    selected = prompt_admissions(work, n_expert, len(model_layout()[2])) if mode == "prompt" else None
    ready = set()
    summary = defaultdict(Counter)
    by_item = defaultdict(Counter)
    for r in rows:
        arm = guest_arm(r)
        counters = Counter(calls=1, pi_B=r.sectors*SECTOR, useful_B=r.used)
        address = mapping.get(key(r)) if arm == "fast" and r.item in ("head", *ATTENTION) else None
        hit = False
        if address is not None:
            hit = key(r) in ready
            # The next callback executes only after this consumer retires.
            ready.add(key(r))
        elif arm == "fast" and r.item in EXPERT:
            band = work[r.file_call]
            if selected is None or (band.layer, band.expert) in selected:
                address, hit = pool.request(r, band)
        if address is not None:
            counters["resident_hit" if hit else "resident_fill"] += 1
        counters["sd_B"] = 0 if hit else r.sectors*SECTOR
        counters["sd_calls"] = 0 if hit else 1 if arm == "fast" else (r.sectors+15)//16
        if arm == "fast":
            counters["pi_calls"] = len(split_pi(address if address is not None else 0, r.sectors*SECTOR))
            counters["extra_pi_calls"] = counters["pi_calls"]-1
        else:
            counters["pi_calls"] = (r.sectors+15)//16
        for rep in range(len(ORDERS)):
            clock = donor[r.sectors][rep]
            sd = clock["charges"][arm].get("sd_wait", 0)
            hiding = min(sd, within.get(r.index, 0))
            counters[f"serial_{rep}"] = clock["wall"][arm] - (sd if hit else 0)
            counters[f"within_{rep}"] = counters[f"serial_{rep}"] - (0 if hit else hiding)
        for phase in ("all", r.phase):
            summary[phase].update(counters)
        by_item[r.item].update(counters)

    for row in summary.values():
        for field in ("serial", "within"):
            row[field+"_s"] = mean(row[f"{field}_{rep}"] for rep in range(len(ORDERS)))/HZ
            for fee in (25, 100):
                row[f"{field}_{fee}us_s"] = row[field+"_s"] + row["extra_pi_calls"]*fee/1e6
    live_end = expert_base + n_expert*EXPERT_SLOT if n_expert else end
    return dict(capacity_B=budget, mode=mode, slots=slots, active_B=active_end,
                pins=pin_sizes, pin_holes_B=end-active_end-sum(pin_sizes.values()),
                expert_slots=n_expert, expert_slot_B=EXPERT_SLOT, expert_base_B=expert_base,
                expert_evictions=pool.evictions,
                expert_prompt_pins=sorted(selected) if selected is not None else None, used_B=live_end, free_B=budget-live_end,
                phases=summary, by_item=by_item)


def assess(census, physical, tape, routes, scalar, overlap):
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    verify_census(census, rows)
    work = bands(requests, scalar)
    donor = observations(physical)
    cuts = list(transitions(rows, work, donor))
    if cuts != overlap["transitions"] and json.loads(json.dumps(cuts)) != overlap["transitions"]:
        raise ValueError("different .342 read or work geometry")
    within = {x["idx"]: x["issue_slots"]//2 for x in cuts if x["kind"] == "within"}
    variants = {"control": simulate(rows, work, donor, within, 24, 1, "control")}
    for mode in ("packed", "page", "prompt"):
        for mib in CAPACITIES:
            for slots in (1, 2):
                variants[f"{mib}-{slots}-{mode}"] = simulate(rows, work, donor, within, mib, slots, mode)
    baseline = variants["control"]["phases"]["all"]
    if (abs(baseline["serial_s"]-overlap["serial"]["seconds"]) > 1e-9
            or abs(baseline["within_s"]-overlap["scenarios"]["within"]["exposed_s"]) > 1e-9):
        raise ValueError("different control clocks or overlap")
    metrics = {}
    for name, arm in variants.items():
        for k, v in arm["phases"]["all"].items():
            if k.endswith(("_s", "_B")) or k in ("resident_hit", "extra_pi_calls", "sd_calls"):
                metrics[f"{name}_{k}"] = v
        arm["saved_B"] = baseline["sd_B"] - arm["phases"]["all"]["sd_B"]
        arm["within_saved_25us_s"] = baseline["within_s"] - arm["phases"]["all"]["within_25us_s"]
    return dict(variants=variants, metrics=metrics, task="trial-dlq.12.45.24.348",
                scope="Native b18 model-data callbacks, exclusive prospective cart budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "overlap", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    def load(path):
        return json.loads(path.read_text())
    score = assess(load(args.census), load(args.physical), args.tape.read_text(),
                   args.routes.read_text(), load(args.scalar), load(args.overlap))
    args.out.write_text(json.dumps(score, indent=2)+"\n")


if __name__ == "__main__":
    main()
