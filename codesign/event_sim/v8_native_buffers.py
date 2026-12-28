"""Native b18 cart buffering: alternate live pages and actively fill unused slots.

Only the SD command runs without the foreground. All calls that touch the cart
or PI run in program order. The following PI may consume only a confirmed page.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

from .v8_native_overlap import STEPS, bands, edge
from .v8_sd_answer import SECTOR, model_layout, stages
from .v8_sd_profile import HZ, ORDERS, callbacks, group, guest_arm, observations, verify_census

PAGE = 256  # sectors, 128 KiB
MODES = {"within": {"within"}, "chain": {"within", "between"},
         "routed": {"within", "between", "routed"}}


@dataclass(frozen=True)
class Call:
    index: int
    sector: int
    sectors: int
    rows: int
    slots: int
    boundary: str
    costs: tuple


def projection_runs(census, clocks, tape, routes, scalar):
    reqs = list(stages(tape, routes, "b18", census["vocabulary"]))
    rows = list(callbacks(reqs))
    phases = verify_census(census, rows)
    work = bands(reqs, scalar)
    per_file = Counter(r.file_call for r in rows)
    per_phase = defaultdict(list)
    _, _, layout = model_layout()
    for r in rows:
        b = work.get(r.file_call)
        if not b or per_file[r.file_call] != 1 or guest_arm(r) != "fast":
            continue
        step = per_phase[b.phase]
        kind = edge(work.get(r.file_call-1), b) if step and step[-1].index+1 == r.index else None
        lo, hi = reqs[r.file_call][1]
        stride = {"v": 816, "head": 630, "down": layout[b.layer][0]}.get(b.item, 432)
        n, rem = divmod(hi-lo, stride)
        if rem or not n or r.used != r.sectors*SECTOR:
            raise ValueError("incomplete native row")
        costs = []
        for rep in clocks[r.sectors]:
            p = rep["charges"]["fast"]
            submit = p["tag_setup"]+p["sector_set"]+p["sd_issue"]
            drain = rep["wall"]["fast"]-submit-p["sd_wait"]
            costs.append((submit, p["sd_wait"], drain, p["pi_wait"]))
        step.append(Call(r.index, r.file_sector, r.sectors, n, b.slots, kind, tuple(costs)))
    return per_phase, {p: group(part, clocks)["policy"]["guest_316"] for p, part in phases.items()}


def chains(calls, scope):
    chunk = []
    for c in calls:
        if c.boundary not in MODES[scope] and chunk:
            yield chunk
            chunk = []
        chunk.append(c)
    if chunk:
        yield chunk


def simulate(calls, rep, depth, *, speed=1, check=0, poll=0, reserve=0,
             wire_blocked=False, trace=None):
    """A ring of pages, one outstanding stock SD command and one shared RDRAM band.

    check is a foreground service interval in output rows. Zero uses just the
    ordinary callbacks. A poll may issue one successor after a confirmed join.
    The first read is cold and the last page is fully retired at the endpoint.
    """
    if depth < 1 or speed < 1 or min(check, poll, reserve) < 0:
        raise ValueError("invalid schedule")
    if not calls:
        return Counter()
    now = start = retire = 0
    release = [0]*depth
    pending = None
    out = Counter()

    def record(name, i):
        if trace is not None:
            trace.append([name, calls[i].index, i % depth, now])

    def issue():
        nonlocal now, start, pending
        if start >= len(calls) or start-retire >= depth or pending is not None:
            return
        i = start
        if release[i % depth] > now or not 0 < calls[i].sectors <= PAGE:
            raise ValueError("page lease or capacity")
        submit, sd, _, _ = calls[i].costs[rep]
        join = min(reserve, sd)
        out["commands"] += 1
        record("set", i)
        now += submit
        record("issued", i)
        pending = (i, now + sd - join, join)
        start += 1
        out["max_live"] = max(out["max_live"], start-retire)

    def finish(probe):
        nonlocal now, pending
        i, complete, join = pending
        if probe:
            out["polls"] += 1
            now += poll
            if now < complete:
                out["busy"] += 1
                record("busy", i)
                return
            out["early_join"] += 1
        stalled = max(0, complete-now)
        now += stalled + join
        out["exposed_wait"] += stalled + join
        record("confirmed", i)
        pending = None

    issue()
    for i, c in enumerate(calls):
        submit, sd, drain, wire = c.costs[rep]
        work = c.slots // (2*speed)
        out["serial"] += submit + sd + drain + work
        out["cpu"] += work
        out["sd_wait"] += sd
        if pending is not None and pending[0] == i:
            finish(False)
        if i != retire or i >= start or pending is not None and pending[0] <= i:
            raise AssertionError("PI attempted before confirmed publication")
        # A second slot permits SD production to start before this PI read.
        issue()
        record("begin_drain", i)
        if pending is not None:
            out["pending_at_drain"] += 1
            # Sensitivity: suppress progress for the entire payload PI wait.
            # Profile overhead, CPU and cache work can still overlap SD.
            if wire_blocked and pending[1] > now:
                pending = (pending[0], pending[1]+wire, pending[2])
        now += drain
        record("released", i)
        release[i % depth] = now
        retire += 1
        issue()
        record("math", i)
        prev = 0
        if check:
            for row in range(check, c.rows, check):
                if start == len(calls) or start-retire >= depth:
                    break
                t = work*row//c.rows
                now += t-prev
                prev = t
                if pending is not None:
                    finish(True)
                issue()
        now += work-prev
        record("consumed", i)
    if pending or retire != start or start != len(calls):
        raise AssertionError("unreleased slot")
    out["elapsed"] = now
    out["hidden"] = out["sd_wait"]-out["exposed_wait"]
    out["saved"] = out["serial"]-out["elapsed"]
    if out["saved"] != out["hidden"]-poll*out["polls"]:
        raise AssertionError("overlap counted twice")
    return out


def calendar(parts, controls, scope, depth, **options):
    phases = {}
    total = Counter()
    peak = 0
    for phase in STEPS:
        orders = []
        for rep in range(len(ORDERS)):
            p = Counter()
            for chunk in chains(parts[phase], scope):
                q = simulate(chunk, rep, depth, **options)
                peak = max(peak, q.pop("max_live"))
                p.update(q)
            total.update(p)
            orders.append(p["saved"])
        phases[phase] = dict(saved_s=mean(orders)/HZ, orders_count=orders)
    saved = total["saved"] / (len(ORDERS)*HZ)
    serial = sum(x["seconds"] for x in controls.values())
    return dict(scope=scope, slots=depth, bytes=depth*PAGE*SECTOR, peak_slots=peak,
                saved_s=saved, exposed_s=serial-saved, phases=phases,
                policy=options, mean={key: val/len(ORDERS) for key, val in total.items()})


def shape(calls, pages):
    """Wider SD commands within a contiguous projection. Preserve every PI boundary."""
    counts = Counter()
    for chain in chains(calls, "within"):
        at = 0
        for c in chain:
            if at and c.sector != end:
                raise ValueError("noncontiguous projection read")
            if at + c.sectors > pages * PAGE:
                at = 0
            if not at:
                counts["sd_commands"] += 1
            counts["sectors"] += c.sectors
            counts["pi_pieces"] += 1 + ((at % PAGE) + c.sectors - 1)//PAGE
            counts["callbacks"] += 1
            at += c.sectors
            end = c.sector + c.sectors
            counts["max_command_sectors"] = max(counts["max_command_sectors"], at)
    return dict(counts)

def price(census, physical, tape, routes, scalar, reference):
    clocks = observations(physical)
    parts, controls = projection_runs(census, clocks, tape, routes, scalar)
    wide = {k: shape([c for phase in STEPS for c in parts[phase]], k)
            for k in (1, 2, 4, 8, 16)}
    plans = {}
    for scope in MODES:
        for depth in (1, 2):
            plans[f"{scope}_{depth}"] = calendar(parts, controls, scope, depth)
        if scope != "chain":
            original = reference["scenarios"]["adjacent" if scope == "routed" else "within"]
            if abs(plans[f"{scope}_1"]["saved_s"] - original["saved_s"]) > 1e-9:
                raise ValueError("one-slot control did not match native replay")
        plans[f"{scope}_blocked"] = calendar(parts, controls, scope, 2, wire_blocked=True)
        for depth in (2, 3, 4, 8):
            plans[f"{scope}_poll{depth}"] = calendar(parts, controls, scope, depth,
                                                    check=32, poll=256, reserve=256)
    for speed in (2, 4, 8, 16):
        for depth in (1, 2):
            plans[f"chain_{speed}x_{depth}"] = calendar(parts, controls, "chain", depth, speed=speed)
        for depth in (2, 3, 4, 8):
            plans[f"chain_{speed}x_poll{depth}"] = calendar(parts, controls, "chain", depth,
                                                           speed=speed, check=32, poll=256, reserve=256)
    plans["chain_poll2_blocked"] = calendar(parts, controls, "chain", 2, check=32, poll=256,
                                          reserve=256, wire_blocked=True)
    for check in (8, 16, 64):
        plans[f"chain_check{check}"] = calendar(parts, controls, "chain", 2,
                                               check=check, poll=256, reserve=256)
    for fee in (0, 128, 512, 1024):
        plans[f"chain_fee{fee}"] = calendar(parts, controls, "chain", 2,
                                            check=32, poll=fee, reserve=fee)
    first = next(ch for ch in chains(parts["decode1"], "chain") if len(ch) >= 10)
    witness = {}
    for depth in (1, 2):
        trace = []
        result = simulate(first, 0, depth, trace=trace)
        witness[depth] = dict(cost=result, events=trace)
    metrics = dict(serialized_s=reference["metrics"]["serialized_s"],
                   primary_slot_bytes=PAGE*SECTOR, primary_slots=2,
                   primary_total_bytes=PAGE*SECTOR*2,
                   largest_callback_sectors=max(c.sectors for part in parts.values() for c in part))
    for k, p in plans.items():
        metrics[f"{k}_exposed_s"] = p["exposed_s"]
    for scope in MODES:
        metrics[scope+"_slot2_gain_s"] = plans[scope+"_1"]["exposed_s"]-plans[scope+"_2"]["exposed_s"]
    from .v8_native_search import discover
    return dict(work="trial-dlq.12.45.24.349", evidence="SIM-UNVALIDATED",
                discovery=discover(census, physical, tape, routes, scalar),
                hz=HZ, orders=ORDERS, prompt="b18", metrics=metrics, wider=wide,
                primary="chain_2", scenarios=plans, decode1_qkvo=witness,
                scope="One stock SD command, distinct cart pages, one RDRAM landing. "
                      "The terminal join and CPU checkpoints in sensitivity runs have illustrative fees. "
                      "Wide counts exclude nonprojection requests, with no SD rate assigned.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("census", "physical", "tape", "routes", "scalar", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = price(json.loads(args.census.read_text()), json.loads(args.physical.read_text()),
                   args.tape.read_text(), args.routes.read_text(),
                   json.loads(args.scalar.read_text()), json.loads(args.reference.read_text()))
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.349
