"""Bound SD lookahead on the native b18 path using the linked loop and FAST donors.

This is a replay of an existing answer. All dispatch rules use the current
projection's geometry and the current layer's already completed routing.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

from .v8_sd_answer import SECTOR, VOCAB, model_layout, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, group, guest_arm, observations, verify_census

WORK = "trial-dlq.12.45.24.342"
STEPS = ("prefill", "decode1", "decode2", "decode3")
ATTENTION = ("q", "k", "v", "o")
EXPERT = ("gate", "up", "down")
PROJECTIONS = (*ATTENTION, *EXPERT, "head")


@dataclass(frozen=True)
class Band:
    phase: str
    item: str
    layer: int
    expert: int
    number: int
    jobs: int
    slots: int
    retained: int

    @property
    def owner(self):
        return (self.phase, self.layer, self.expert, self.item)


def geometry(scalar, phase):
    """Build the ordered native project_as invocations after route selection."""
    _, table, layout = model_layout()
    layers = scalar["phases"][phase]["layers"]
    if len(layers) != len(layout):
        raise ValueError("incomplete scalar layer census")
    for i, (down, t) in enumerate(layout):
        row = layers[i]
        if row["layer"] != i or (down == 288) != (row["down_format"] == "q4_affine"):
            raise ValueError("different down projection")
        for key in ATTENTION:
            kv = key in ("k", "v")
            jobs = row["k_v_rows" if kv else "q_o_ffn_rows"]
            yield (i, -1, key, t[key], jobs, 256 if kv else 768,
                   816 if key == "v" else 432, "q8_float" if key == "v" else "q4_float")
        for e, jobs in sorted((int(e), n) for e, n in row["expert_rows"].items()):
            for key in EXPERT:
                n, stride, family = ((768, down, row["down_format"]) if key == "down"
                                     else (512, 432, "q4_affine"))
                yield i, e, key, t[key] + e*n*stride, jobs, n, stride, family
    yield -1, -1, "head", table, 1, VOCAB, 630, "q6_float"


def bands(requests, scalar):
    """Match logical row spans to file reads, including the retained sector."""
    if scalar["cpu_hz"] != 2*HZ:
        raise ValueError("Count to instruction conversion changed")
    out = {}
    for phase in STEPS:
        audit = scalar["phases"][phase]
        request_iter = iter((i, req, span) for i, (req, span) in enumerate(requests)
                            if req.stage == phase and req.item in PROJECTIONS)
        totals = defaultdict(Counter)
        for layer, expert, item, pos, jobs, n, stride, family in geometry(scalar, phase):
            name = "down_" + family if item == "down" else item
            stats = totals[name]
            stats["projection_calls"] += 1
            loop = scalar["loop_audit"][family]
            number = 0
            while n:
                i, req, (lo, hi) = next(request_iter, (None, None, (0, 0)))
                rows, remainder = divmod(hi-lo, stride)
                if (not req or req.item != item or pos != lo or remainder or
                        not 0 < rows <= n or jobs < 1 or req.offset % SECTOR):
                    raise ValueError(f"projection inputs disagree at {phase} {layer} {item}")
                retained = SECTOR if number and lo % SECTOR else 0
                if req.offset != lo - lo % SECTOR + retained or not 0 <= req.offset+req.size-hi < SECTOR:
                    raise ValueError("retained boundary invalid")
                terms = rows * jobs * (512 if item == "down" else 768)
                groups, remainder = divmod(terms, loop["dot_terms"])
                if remainder:
                    raise ValueError("partial counted loop")
                slots = groups * loop["slots"]
                out[i] = Band(phase, item, layer, expert, number, jobs, slots, retained)
                stats.update(dict(dot_terms=terms, output_dots=rows*jobs, issue_slots=slots,
                                  weight_payload=hi-lo))
                n -= rows
                pos = hi
                number += 1
        if next(request_iter, None) or set(totals) != set(audit["projections"]):
            raise ValueError("unmatched scalar projection")
        for name, counts in totals.items():
            if any(value != audit["projections"][name][k] for k, value in counts.items()):
                raise ValueError(f"scalar ledger mismatch at {phase} {name}")
    if sum(b.slots for b in out.values()) != scalar["issue_slots"]:
        raise ValueError("unreconciled issue slots")
    return out


def edge(before, after):
    """One slot. Never cross another file read, a layer, a router or a decision."""
    if not before or not after or (before.phase, before.layer) != (after.phase, after.layer):
        return None
    if before.owner == after.owner:
        if after.number != before.number + 1:
            raise ValueError("band order changed")
        return "within"
    if after.number or after.retained:
        raise ValueError("cross-invocation retained boundary")
    if before.expert == after.expert:
        if (before.item, after.item) in (("q", "k"), ("k", "v"), ("v", "o"),
                                         ("gate", "up"), ("up", "down")):
            return "between"
    if (before.item, after.item) == ("down", "gate") and 0 <= before.expert < after.expert:
        return "routed"
    return None


def transitions(rows, work, clocks):
    """Use a single full direct callback for the destination, after any carry."""
    per_file = Counter(r.file_call for r in rows)
    for r in rows:
        src, dst = work.get(r.file_call-1), work.get(r.file_call)
        kind = edge(src, dst)
        if kind is None or guest_arm(r) != "fast" or per_file[r.file_call] != 1:
            continue
        if r.used != r.sectors * SECTOR or r.phase != dst.phase or r.item != dst.item:
            raise ValueError("callback is not the complete aligned destination")
        wait = tuple(row["charges"]["fast"]["sd_wait"] for row in clocks[r.sectors])
        yield dict(idx=r.index, file_call=r.file_call, phase=r.phase, layer=dst.layer,
                   expert=dst.expert, band=dst.number, item=dst.item, prev=src.item,
                   prev_expert=src.expert, prev_jobs=src.jobs, kind=kind,
                   sector=r.file_sector, sectors=r.sectors, retained=dst.retained,
                   issue_slots=src.slots, sd_wait=wait)


def savings(cuts, speed=1, reserve=0, fee=0):
    """Reserve ticks within measured SD wait for the join. Fee is extra work."""
    if speed <= 0 or min(reserve, fee) < 0:
        raise ValueError("invalid cost")
    net, full, slack = [], [], []
    for rep in range(len(ORDERS)):
        ticks, hits = 0, 0
        smallest = None
        for cut in cuts:
            window = cut["issue_slots"] // (2*speed)
            available = max(0, cut["sd_wait"][rep]-reserve)
            ticks += min(window, available)-fee
            hits += window >= available
            if smallest is None or window-available < smallest[0]:
                smallest = (window-available, cut["idx"])
        net.append(ticks)
        full.append(hits)
        slack.append(smallest)
    return dict(calls=len(cuts), sectors=sum(c["sectors"] for c in cuts),
                speed=speed, reserve=reserve, fee=fee, covered_by_order=full,
                min_slack_count_and_index=slack,
                net_count=net, saved_s=mean(net)/HZ,
                saved_by_order_s=[v/HZ for v in net],
                mean_ticks_per_call=mean(net)/len(cuts) if cuts else None)

def assess(cuts, control):
    detail = savings(cuts)
    detail["exposed_s"] = control["seconds"]-detail["saved_s"]
    detail["exposed_by_order_s"] = [(t-u)/HZ for t,u in
                                    zip(control["wall_by_order"], detail["net_count"])]
    detail["retained_sector_count"] = sum(bool(c["retained"]) for c in cuts)
    return detail


def paired_slots(band):
    """Apply the .341 68-for-102 inner loop only where two inputs exist."""
    if band.item not in ("q", "k", "o"):
        return band.slots
    pairs, odd = divmod(band.jobs, 2)
    groups, remainder = divmod(band.slots, band.jobs*51)
    if remainder:
        raise ValueError("unsupported scalar Q4 loop")
    return groups*(pairs*68+odd*51)


def price(census, physical, tape, routes, scalar, pair):
    requests = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(requests))
    clocks = observations(physical)
    phases = verify_census(census, rows)
    work = bands(requests, scalar)
    _, table, _ = model_layout()
    for phase in STEPS:
        ids = [(req.offset-table)//630 for req, _ in requests
               if req.stage == phase and req.item == "embedding"]
        if ids != scalar["phases"][phase]["input_ids"]:
            raise ValueError("different prompt or prior decision")
    control = group(rows, clocks)["policy"]["guest_316"]
    cuts = list(transitions(rows, work, clocks))
    within = [c for c in cuts if c["kind"] == "within"]
    paired = [dict(c, issue_slots=paired_slots(work[c["file_call"]-1])) for c in cuts]
    slots_saved = sum(b.slots-paired_slots(b) for b in work.values())
    if (slots_saved != pair["b18"]["linked_saved_issue_slots"] or
            any(pair["loops"][name+"_"+side]["words"] != width
                for name, width in (("scalar", 51), ("pair", 68)) for side in ("low", "high"))):
        raise ValueError("paired loop ledger changed")
    scenarios = {}
    for name, now in (("within", within), ("adjacent", cuts)):
        summary = assess(now, control)
        summary["by_phase"] = {
            phase: assess([c for c in now if c["phase"] == phase],
                          group(part, clocks)["policy"]["guest_316"])
            for phase, part in phases.items()}
        summary["by_item"] = {item: savings([c for c in now if c["item"] == item])
                              for item in PROJECTIONS}
        summary["speeds"] = [savings(now, speed=s) for s in (2,4,8,16)]
        summary["extra_cost"] = [savings(now, reserve=v, fee=v)
                                  for v in (256, 1024, 4096)]
        summary["pair"] = savings([c for c in paired if name == "adjacent" or c["kind"] == name])
        scenarios[name] = summary
    bins = {kind: savings([c for c in cuts if c["kind"] == kind])
            for kind in ("within", "between", "routed")}
    metrics = dict(calls=len(rows), sectors=sum(r.sectors for r in rows),
                   projection_bands=len(work), projections=sum(b.number == 0 for b in work.values()),
                   serialized_s=control["seconds"],
                   scalar_slots=scalar["issue_slots"],
                   paired_slots_removed=slots_saved, paired_issue_s=slots_saved/(2*HZ),
                   sd_wait_s=control["component_mean_count"]["sd_wait"]/HZ)
    for name, result in scenarios.items():
        metrics.update({name+"_"+k: result[k] for k in
                        ("calls", "saved_s", "exposed_s", "retained_sector_count")})
        for phase in STEPS:
            metrics[f"{name}_{phase}_saved_s"] = result["by_phase"][phase]["saved_s"]
        metrics[name+"_pair_sd_saved_s"] = result["pair"]["saved_s"]
        metrics[name+"_1024_each_saved_s"] = result["extra_cost"][1]["saved_s"]
    from .v8_native_search import discover
    return dict(work=WORK, evidence="SIM-UNVALIDATED", prompt="b18",
                discovery=discover(census, physical, tape, routes, scalar),
                scope="Model callbacks only on the recorded trajectory. One pending SD command. "
                      "Only its wait may overlap current CPU issue. No new timed guest.",
                orders=ORDERS, hz=HZ, metrics=metrics, serial=control,
                scenarios=scenarios, incremental=bins, transitions=cuts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("census", "physical", "tape", "routes", "scalar", "pair"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score = price(json.loads(args.census.read_text()), json.loads(args.physical.read_text()),
                  args.tape.read_text(), args.routes.read_text(), json.loads(args.scalar.read_text()),
                  json.loads(args.pair.read_text()))
    print(json.dumps(score, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.342
