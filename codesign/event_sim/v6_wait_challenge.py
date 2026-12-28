"""Counterfactuals for one archived warm V6 token, with the original solver.

All action choices use current depths, previously joined data and observed
HEAD. Raw endpoints and the wait sidecar are used only to score the replay.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
import json
from pathlib import Path

from . import v6_event_trial as trial
from .cart_leases import Claim, compile_fences
from .v6_packed_experts import Publication, Releases
from .v6_pi_lookahead import PackedTransfers, geometry
from .v6_prefix_depth import SCRATCH, SLOTS
from .v6_rank_bridge import COSTS
from .v6_schedule import BANDS, BUNDLE, IDLE_COUNT, K144, MS, PAGE, PI_PAGE_BYTES, SECTOR, TOP
from .v6_token_timeline import _wait_polls


LOOKUP = 256
LANDING = SLOTS[69]
CUT = sum(K144[:6])


@dataclass(frozen=True)
class Change:
    quick: bool = False
    defer: bool = False
    land: bool = False
    bridge: str = ""
    warm_only: bool = False
    incoming_order: str = "saved"
    patch: int = 256


class Host:
    """One new host per layer. No DAT clock or unpublished HEAD input."""
    def __init__(self, clock, change, landing):
        self.clock = clock
        self.quick = change.quick
        self.pending = change.defer
        self.lookup_bucket = None
        self.patch = change.patch if landing else 0

    def __getattr__(self, field):
        return getattr(self.clock, field)

    def gap(self, previous, event):
        ticks = self.clock.gap(previous, event)
        if self.pending and previous == "post":
            # Mask affects only PI piece order. Rank A's first list needs
            # just the depths. Charge lookup before any PI or idle read.
            self.pending = False
            self.lookup_bucket = "idle_wait" if event == "idle" else "host_gap"
            ticks += LOOKUP
        if self.quick and event == "idle" and previous != "idle":
            # Only shorten the programmed delay of the first missed
            # dispatch. Keep measured control overhead and all retries.
            ticks -= IDLE_COUNT - IDLE_COUNT//4
        return ticks

    def post(self, index, jobs):
        return self.clock.post(index, jobs) + (self.patch if index == 5 else 0)


def landed(layout):
    """Only D with no prefix. Move its first six jobs into spent early slots.

    Both D starts are aligned to the original 128 KiB page phase. At the
    interior seam split the PI piece, never issue a read across the hole.
    Retain every original predecessor HEAD guard. Recompile all ACK fences
    including any still-live initial owners. No new memory or reordering.
    """
    if layout.depths[-1] or len(layout.releases) != 7:
        raise ValueError("requires a cold fourth rank")
    seen = [Claim(SCRATCH+slot*PI_PAGE_BYTES, PI_PAGE_BYTES, r, j*PI_PAGE_BYTES)
            for r, row in enumerate(layout.hot) for j, slot in enumerate(row)]
    groups = []
    for i, p in enumerate(layout.releases):
        c = p.claim
        addr = LANDING if i == 5 else SCRATCH+c.address*SECTOR
        groups.append((Claim(addr, c.size*SECTOR, p.rank, c.offset*SECTOR),))
    if groups[5][0] != Claim(LANDING, CUT*SECTOR, 3, 0):
        raise ValueError("unexpected prefix boundary")
    fences = compile_fences(groups, initial=seen,
                            regions=((SCRATCH, SLOTS[0]), (LANDING, SLOTS[-1]+PI_PAGE_BYTES)))
    releases = tuple(Publication(p.rank, p.first, p.jobs, p.head, f, g)
                     for p,f,g in zip(layout.releases, fences, groups, strict=True))
    starts, bands = geometry(layout.depths, None)
    rows = []
    for i, (need, pieces) in enumerate(bands):
        r, out = i//BANDS, []
        for _, size, dest, off in pieces:
            end = off+size//SECTOR
            cuts = (off, CUT, end) if r == 3 and off < CUT < end else (off, end)
            for a, b in pairwise(cuts):
                cart = LANDING+a*SECTOR if r == 3 and a < CUT else layout.address(r, a)
                out.append((cart, (b-a)*SECTOR, dest+(a-off)*SECTOR, a*SECTOR))
        rows.append((need, tuple(out)))
    return Releases(layout.depths, releases), PackedTransfers(starts, tuple(rows), BUNDLE*SECTOR, 52224)


def placements(run):
    """Read actual addresses from the archived pre-router placements."""
    by_layer = [[] for _ in run["layers"]]
    for e in run["events"]:
        if e["kind"] in ("pin_lease", "sd_job_envelope"):
            by_layer[e["layer"]].append(e)
    for layer, locations in zip(run["layers"], by_layer, strict=True):
        keys, depths = layer["keys"], tuple(layer["depths"])
        hot = [{} for _ in keys]
        for e in locations:
            if e["key"] in keys:
                slot, residual = divmod(e["cart"]-SCRATCH, PI_PAGE_BYTES)
                if residual:
                    raise ValueError("unaligned slot")
                hot[keys.index(e["key"])][e["page"]] = slot
        slots = tuple(tuple(row[i] for i in range(d)) for row,d in zip(hot,depths,strict=True))
        yield trial.place(depths, depths, 10, guard="range", hot=slots)


def replay(layer, layout, clock, service, change):
    depths = layout.depths
    split = trial.idle.phase_cuts(depths)[layer["first_demand"]%64]
    # Only the three incoming ranks get a new entry clock under a bridge.
    # Keep A unchanged. The mask can be pre-encoded in the existing table.
    mask = layer["mask"]
    if change.incoming_order == "long":
        mask |= 14
    elif change.incoming_order == "logical":
        mask &= 1
    elif change.incoming_order != "saved":
        raise ValueError("unknown split order")
    spec = trial.task(depths, mask, "range", split)
    move = change.land and depths[-1] == 0
    if move:
        spec["placement"], spec["packed"] = landed(layout)
    else:
        spec["placement"] = layout
    if change.bridge:
        price = COSTS[change.bridge]
        if change.warm_only:
            price = replace(price, mask=sum(int(d > 0) << i for i,d in enumerate(depths[1:])))
        spec["bridge"] = price
    host = Host(clock, change, move)
    run = trial.simulate(service, timing=host, detail=True, fast_idle=False, **spec)
    if (host.pending or trial.partition(run["timeline"])["total"] != run["ticks"]
            or run["jobs"] != layer["tail"]-layer["first_demand"]
            or sum(x["size"] for x in run["pi"]) != TOP*BUNDLE*SECTOR):
        raise ValueError("layer does not close")
    run["terms"] = {k:run["stats"].get(k, 0) for k in trial.FEATURES}
    if host.lookup_bucket:
        run["terms"][host.lookup_bucket] -= LOOKUP
    run["terms"]["lookup"] = LOOKUP
    run["landed"], run["lookup_bucket"] = move, host.lookup_bucket
    return run


def wait_rows(layer, run, base):
    """Every charged retry interval and its actual midpoint observation."""
    first = layer["first_demand"]
    now, ready, tail = base, first, first
    waits = _wait_polls(run, layer["keys"], first, base)
    reads = iter(run["reads"])
    for kind, key, gap, cost in run["timeline"]:
        if kind == "idle":
            row = next(waits)
            if row["poll_end"] != now+gap+cost or ready >= row["head_required"]:
                raise ValueError("bad wait origin")
            lookup = LOOKUP if run["lookup_bucket"] == "idle_wait" and now == base+run["posts"][0][-1] else 0
            yield dict(layer=layer["layer"], start=now+lookup, end=now+gap,
                       head_before=ready, tail=tail, **row)
        if kind == "post":
            tail += key[1]
        if kind == "idle" or kind.startswith("read_"):
            ready = first+next(reads)[2]
        now += gap+cost
    if now-base != run["ticks"] or next(waits, None) or ready != tail:
        raise ValueError("incomplete release")


def check_control(frozen, results, recovered):
    """Match archived PI ownership, all clocks and the independently saved waits."""
    expected = (e for e in frozen["events"] if e["kind"] == "pi" and e.get("model") == "range_host")
    observed = []
    for layer, run in zip(frozen["layers"], results, strict=True):
        base, first = layer["demand_start"], layer["first_demand"]
        if (run["terms"] != dict(layer["terms"], lookup=LOOKUP)
                or run["ticks"] != layer["demand_count"]):
            raise ValueError("clock mismatch against frozen control")
        observed.extend(wait_rows(layer, run, base))
        for p in run["pi"]:
            ref = next(expected)
            if ((ref["layer"], ref["band"], ref["part"], ref["slot"], ref["cart"], ref["bytes"],
                 ref["start"], ref["wire_end"], ref["end"], ref["head"], ref["head_required"],
                 ref["ack_sectors"], ref["overlap"]) !=
                    (layer["layer"], p["band"], p["part"], p["slot"], p["cart"], p["size"],
                     base+p["issue"], base+p["finish"], base+p["joined"], first+p["head"],
                     first+p["need"], p["ack"], p["overlap"])):
                raise ValueError("PI reservation differs from frozen control")
    if next(expected, None) or observed != recovered:
        raise ValueError("incomplete transfer or wait mismatch")


def occupancy(rows):
    """Clip each state to the actual wait. Reads themselves are in read_cost."""
    counts = Counter()
    blocked = Counter()
    for e in rows:
        start, end = e["start"], e["end"]
        a = min(end, max(start, e["raw_end"]))
        b = min(end, max(start, e["visible_by"]))
        if not start <= a <= b <= end:
            raise ValueError("invalid wait partition")
        blocked[e["layer"],e["band"]] += end-start
        counts.update(pre_endpoint=a-start, propagation=b-a, already_visible=end-b,
                      polls=1, releases=int(e["released"]), wait=end-start)
    return counts, blocked


def describe(frozen, results):
    rows = []
    components, amounts = Counter(), Counter()
    shift = 0
    per_layer = []
    for layer, run in zip(frozen["layers"], results, strict=True):
        terms = run["terms"]
        elapsed = sum(terms.values())
        # All layers enter and leave with an empty demand queue. Preserve
        # every inter-layer cost and propagate only elapsed-time changes.
        origin = layer["demand_start"] - shift - (LOOKUP+run["ticks"]-elapsed)
        rows.extend(wait_rows(layer, run, origin))
        gain = layer["demand_count"]+LOOKUP-elapsed
        per_layer.append(gain)
        shift += gain
        components.update(terms)
        amounts.update(requests=len(run["pi"]), pi_bytes=sum(p["size"] for p in run["pi"]),
                       carried=sum(p["overlap"] != "sync" for p in run["pi"]),
                       rank_carries=run["stats"].get("rank", 0), sd_jobs=run["jobs"],
                       heads=len(run["reads"]))
    waits, blocked = occupancy(rows)
    if waits["wait"] != components["idle_wait"]:
        raise ValueError("wait accounting missed host work")
    count = frozen["wall"]-shift
    return dict(token_count=count, token_ms=count*MS, saved_count=shift, saved_ms=shift*MS,
                saved_by_layer=per_layer, counts=dict(amounts), terms=dict(components),
                waits=dict(waits)), blocked


def compare(base, current, before, after):
    """Positive differences are savings, including negative offsets."""
    report, changed = current
    reference, original = base
    diff = {k:v-report["terms"][k] for k,v in reference["terms"].items()}
    if sum(diff.values()) != report["saved_count"]:
        raise ValueError("unassigned savings")
    removed, added = original-changed, changed-original
    report.update(saved_terms=diff, reduced_wait=sum(removed.values()),
                  extra_wait=sum(added.values()), new_blockers=len(changed.keys()-original.keys()),
                  removed_blockers=len(original.keys()-changed.keys()))
    if report["reduced_wait"]-report["extra_wait"] != diff["idle_wait"]:
        raise ValueError("incomplete wait attribution")
    def strongest(delta):
        if delta:
            layer, band = max(delta, key=delta.get)
            return dict(layer=layer, band=band, rank=band//BANDS, local_band=band%BANDS,
                        before=original[layer,band], after=changed[layer,band])
    report.update(largest_relief=strongest(removed), largest_new_cost=strongest(added))
    def ordinary(runs):
        return {(i,p["band"]):p["part"] for i,run in enumerate(runs) for p in run["pi"]
                if p["overlap"] not in ("sync", "rank")}
    old, new = ordinary(before), ordinary(after)
    report.update(ordinary_carries_lost=len(old.keys()-new.keys()),
                  ordinary_carries_won=len(new.keys()-old.keys()),
                  switched_parts=sum(old[k] != new[k] for k in old.keys()&new.keys()))
    landings = []
    for i,(a,b) in enumerate(zip(before, after, strict=True)):
        if not b["landed"]:
            continue
        prefix = b["placement"]["releases"][5]
        start = b["posts"][5][1]
        landings.append(dict(layer=i, fences_bytes=prefix["fence"],
                             published_earlier=a["posts"][5][-1]-b["posts"][5][-1],
                             first_endpoint_earlier=a["raw"][start]-b["raw"][start],
                             last_endpoint_earlier=a["raw"][-1]-b["raw"][-1]))
    if landings:
        report["landings"] = landings
    return report


MENU = dict(first_probe=Change(quick=True), deferred_lookup=Change(defer=True),
            earlier_list=Change(land=True), warm_bridge=Change(bridge="central", warm_only=True),
            bridge=Change(bridge="central"), bridge_low=Change(bridge="low"),
            bridge_high=Change(bridge="high"), bridge_probe=Change(bridge="central",quick=True),
            bridge_long=Change(bridge="central",incoming_order="long"),
            bridge_logical=Change(bridge="central",incoming_order="logical"),
            bridge_long_probe=Change(bridge="central",incoming_order="long",quick=True),
            bridge_list=Change(bridge="central",land=True))


def score(root, sidecar):
    data = trial.inputs(root)
    service, _ = trial.idle.prices(data["donors"][0], "phase")
    clock = trial.fit(data["ledger"]["range"], continuous=True)
    archive = json.loads((root/"console-cycle-20261227/token/sim/timeline.json").read_bytes())
    waits = json.loads(sidecar.read_bytes())
    if (archive["capture"] != waits["capture"] or archive["clock_hz"] != waits["clock_hz"]
            or archive["range_count_per_byte"] != clock.count_per_byte):
        raise ValueError("wrong capture or contention clock")
    results = {}
    for name, frozen in archive["runs"].items():
        layouts = list(placements(frozen))
        def evaluate(policy):
            return [replay(layer, layout, clock, service, policy)
                    for layer, layout in zip(frozen["layers"], layouts, strict=True)]
        original = evaluate(Change())
        check_control(frozen, original, waits["runs"][name])
        baseline = describe(frozen, original)
        result = dict(control=baseline[0])
        for arm, policy in MENU.items():
            candidate = evaluate(policy)
            result[arm] = compare(baseline, describe(frozen,candidate), original, candidate)
        results[name] = result
    return dict(schema=1, evidence="SIM-CONDITIONAL", capture=archive["capture"],
                clock_hz=archive["clock_hz"], demand_service=service.name,
                host="range continuous", contention_count_per_byte=clock.count_per_byte,
                programmed_delay=IDLE_COUNT, first_probe_delay=IDLE_COUNT//4,
                retries=clock.gap("idle","idle"), idle_read=clock.read["idle"],
                policies={k:asdict(v) for k,v in MENU.items()},
                bridge_prices={k:asdict(v) for k,v in COSTS.items()},
                runs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Image C specialist folder")
    parser.add_argument("head_waits", type=Path, help="checked historical HEAD sidecar")
    args = parser.parse_args()
    print(json.dumps(score(args.evidence, args.head_waits), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.34
