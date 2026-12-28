"""Physical-layout sensitivity for the v6 c128 attention and SD handoff."""
from dataclasses import replace
from functools import lru_cache
from math import ceil
from statistics import linear_regression, median

from .pi_cuts import pi_cuts
from .resource_dag import Task, schedule_tasks
from .tinybrain_v6 import CAP, CONSOLE_CONTEXT, W8_MMAC_S, body_plan, dense_cart_placement
from .v6_prefetch import STRESS
from .v6_prefetch_table import blockers, intervals
from .v6_schedule import (BUNDLE, IDLE_COUNT, LAYERS, MS, PAGE, PI_PAGE_BYTES,
                          RING_SLOTS, SECTOR, replay)

DEPTH = RING_SLOTS + 1
BAND = 64 * 768 * 34 // 32
ATTENTION, END = dense_cart_placement(bounded_usb=False)["attention"]
TICKS = ("nominal", "slip_2ms_sd10", "slip_4ms_sd20")


def calibrate(case, service):
    """Synchronous bytes give slope only. Nested brackets give CPU issue and join."""
    reads = [p for p in case["transfers"] if p["kind"] == "expert" and "nested_band" not in p]
    fit = linear_regression([p["bytes"] for p in reads], [p["end"]-p["start"] for p in reads])
    nested = [p for p in case["transfers"] if "nested_band" in p]
    if any(p["status"] & 7 for p in nested):
        raise ValueError("nested join contains a busy status")
    # The measured launch continues briefly past the length write.
    overlap = round(median(p["launch_hi"] - p["start"] for p in nested))
    return dict(slope=fit.slope, sync_intercept=fit.intercept, launch=service.launch,
                after_length=overlap, join=service.join)


def fragments(layer, *, tile_rows=64):
    """Partition both contiguous matrices before applying physical PI cuts."""
    if not 0 <= layer < LAYERS:
        raise ValueError("invalid attention layer")
    if tile_rows not in (32, 64, 128):
        raise ValueError("unsupported body band size")
    pos = ATTENTION + layer * 32 * BAND
    size = BAND * tile_rows // 64
    for matrix, rows in (("qkv", 1280), ("out", 768)):
        for i in range(0, rows, tile_rows):
            yield f"{matrix}.{i}.pi", list(pi_cuts(pos, size, PI_PAGE_BYTES, cap=65536))
            pos += size
    if pos > END:
        raise ValueError("attention overflow")


def attention_program(layer, pi, *, host_qk=False, placement=None,
                      slots=2, tile_rows=64, pinned=(), longer_first=False,
                      physical_cuts=None):
    """Expose the actual transfer and activation dependencies for repricing.

    Pinned transfers retain dependency milestones, because replacing a cart
    read with a resident pointer must not reorder the numerical consumers.
    """
    source = body_plan(CONSOLE_CONTEXT, "image_c", W8_MMAC_S, slots=slots, tile_rows=tile_rows)
    cuts = dict(fragments(layer, tile_rows=tile_rows))
    if physical_cuts is not None:
        if placement is not None or cuts.keys() != physical_cuts.keys():
            raise ValueError("a custom source needs every band and its own placement")
        for pieces in physical_cuts.values():
            if not pieces or any(a < 0 or a % 2 or n % 2 or not 0 < n <= 65536
                                 or a//PI_PAGE_BYTES != (a+n-1)//PI_PAGE_BYTES
                                 for a,n in pieces):
                raise ValueError("invalid custom PI request")
        cuts = physical_cuts
    pinned = frozenset(pinned)
    if not pinned <= cuts.keys():
        raise ValueError("unknown attention pin")
    if placement is not None and (slots != 2 or tile_rows != 64):
        raise ValueError("the physical placement clock fixes two 64-row slots")
    stages, actors, manifest = [], [], []
    wire_jobs = {}
    if placement is not None and pi.get("wire_rates"):
        raise ValueError("choose either VI placement or static wire rates")
    for span in source.spans:
        if span.name not in cuts:
            resources = span.resources
            if host_qk and span.name in ("qk", "av"):
                resources = (*resources, "cpu")
            actors.append(Task(span.name, span.end-span.start, resources, span.dependencies))
            continue
        deps = span.dependencies
        if span.name in pinned:
            stages.append(Task(span.name, 0, (), deps))
            continue
        pieces = cuts[span.name]
        order = sorted(range(len(pieces)), key=lambda j: -pieces[j][1]) if longer_first else range(len(pieces))
        for i, j in enumerate(order):
            address, size = pieces[j]
            name = f"{span.name}.{j}"
            end = span.name if i+1 == len(pieces) else name+".join"
            slope = pi.get("wire_rates", {}).get(address, pi["slope"])
            wire = ceil(slope*size)-pi["after_length"]
            stages.extend((Task(name+".start", pi["launch"], ("cpu", "pi"), deps),
                           Task(name+".wire", wire, ("pi",), (name+".start",)),
                           Task(end, pi["join"], ("cpu", "pi"), (name+".wire",))))
            deps = (end,)
            row = dict(name=name, address=address, size=size, join=end)
            if placement is not None:
                band, offset = divmod(address-ATTENTION, BAND)
                row.update(slot=band%2, ram=placement.slots[band%2]+offset)
                wire_jobs[name+".wire"] = row
            manifest.append(row)
    return stages+actors, manifest, wire_jobs


def attention(layer, pi, *, host_qk=False, placement=None, phase_count=0,
              slots=2, tile_rows=64, pinned=(), longer_first=False):
    """Replay PI and activation dependencies with explicit staging geometry."""
    tasks, manifest, wire_jobs = attention_program(
        layer, pi, host_qk=host_qk, placement=placement, slots=slots,
        tile_rows=tile_rows, pinned=pinned, longer_first=longer_first)
    # PI setup precedes norm at t=0. A join blocked by CPU work cannot
    # release its buffer, and the next PI is chained to the preceding join.
    def issue_ticks(task, start):
        row = wire_jobs.get(task.name)
        if row is None:
            return task.ticks
        # The LEN write precedes release of the launch CPU bracket.
        at = phase_count + start - pi["after_length"]
        extra = placement.surcharge(at, row["ram"], row["size"])
        ticks = ceil(pi["slope"]*row["size"]+extra) - pi["after_length"]
        row.update(phase_count=at, extra=ticks-task.ticks)
        return ticks

    plan = schedule_tasks(tasks, CAP, issue_ticks=issue_ticks if wire_jobs else None)
    by_name = {s.name: s for s in plan.spans}
    for row in manifest:
        start, wire, end = (by_name[row["name"]+".start"], by_name[row["name"]+".wire"],
                            by_name[row["join"]])
        row.update(lo=start.start, wire=wire.start, done=wire.end, join_lo=end.start, hi=end.end)
    return dict(count=plan.makespan_ticks, transfers=manifest,
                actors={s.name: [s.start, s.end] for s in plan.spans if s.name in
                        ("qk", "softmax", "av", "router", "residual_norm", "norm", "rope_and_kv")},
                busy={k: intervals(plan, k) for k in ("pi", "cpu", "rsp")})


def window(service, plan, n, stress, *, endpoints=None, early=False):
    """End points are cumulative raw Count relative to completed publication."""
    if not 0 <= n <= 8:
        raise ValueError("unsupported list size")
    limit = plan["count"]
    if not n:
        return dict(count=limit, blocked=0, late=0, drain=0, polls=0, post=0,
                    first=limit, ready=0, pressure=0, jobs=[], early=False)
    slip_ms, delay, pressure = STRESS[stress]
    slip = ceil(slip_ms/MS)
    busy = {k: plan["busy"][k] for k in ("pi", "cpu")}
    if endpoints is not None and (len(endpoints) != n or
            any(type(b) is not int or b <= a for a, b in zip((0, *endpoints), endpoints))):
        raise ValueError("need strictly increasing raw completion counts")
    raw, jobs = slip, []
    for j in range(1, n+1):
        if endpoints is None:
            raw += ceil(service.dat[j]*(1+delay)) + service.gaps[j]
        else:
            raw = slip+ceil(endpoints[j-1]*(1+delay))
        visible = raw+service.visibility
        free, blocked = blockers(busy, visible, service.poll)
        jobs.append(dict(raw=raw, visible=visible, free=free, blockers=blocked))
    # Optional fixed checkpoint, chosen without consulting SD. No probe can
    # preempt PI or softmax. A failed probe leaves the ordinary read intact.
    slot = plan["transfers"][-1]["hi"] if plan["transfers"] else 0
    attempt, _ = blockers(busy, slot, service.poll)
    attempt_ok = early and attempt+service.poll <= limit
    complete = attempt_ok and attempt+service.poll//2 >= jobs[-1]["visible"]
    first = attempt if attempt_ok else limit
    ready = sum(j["visible"] <= limit+service.poll//2 for j in jobs)
    drain = ceil(max(0, jobs[-1]["visible"]-limit-service.poll//2)/(service.poll+IDLE_COUNT))
    polls = int(attempt_ok) + (0 if complete else 1 + drain)
    tail = 0 if complete else service.poll + drain*(service.poll+IDLE_COUNT)
    shared = sum(max(0, min(b, raw)-max(a, slip)) for a,b in busy["pi"])
    contention = ceil(shared*pressure)
    return dict(count=limit+service.post[0]+tail+contention, first=first, polls=polls,
                early=bool(complete), post=service.post[0], pressure=contention, ready=ready,
                late=n-ready, drain=drain*(service.poll+IDLE_COUNT), jobs=jobs,
                blocked=jobs[-1]["free"]-jobs[-1]["visible"], slack=limit-jobs[-1]["visible"])


def ring_cuts(first, jobs):
    """One empty slot distinguishes full from empty. Split DMA, ring one doorbell."""
    index = first % DEPTH
    lo = min(jobs, DEPTH-index)
    return [(index, lo)] + ([(0, jobs-lo)] if jobs > lo else [])


def demand_model(service, gate="band", wrap_cost=350, *, redispatch=False):
    """Cache by rank pattern and split publication, not by prior ring phase."""
    if gate not in ("band", "fragment"):
        raise ValueError("invalid PI readiness gate")

    @lru_cache(None)
    def run(code, wrapped):
        lengths = tuple((code//(3**r)) % 3 for r in range(4))
        post = tuple(v + (wrap_cost if i == wrapped else 0) for i, v in enumerate(service.post))
        sources = [(p*PAGE, (12+2*r)*PI_PAGE_BYTES) for r,p in enumerate(lengths)]
        plan = replay(replace(service, post=post), sources, 0, partial=gate=="fragment",
                      detail=True, redispatch=redispatch)
        sent = head = peak = 0
        publications = []
        for e in plan["events"]:
            if e["kind"] == "post":
                if (e["first"], e["head"]) != (sent, head):
                    raise ValueError("wrong absolute demand publication")
                publications.append((sent, e["jobs"], head, e["previous_ack"], e["band"]))
                sent += e["jobs"]
                peak = max(peak, sent-head)
            if e["kind"] == "head":
                if not head <= e["after"] <= sent:
                    raise ValueError("invalid demand HEAD")
                head = e["after"]
        if head != sent or peak > RING_SLOTS:
            raise ValueError("demand list did not drain")
        return dict(ticks=plan["count"]["wall"], posts=publications, jobs=sent, peak=peak)

    def price(code, first=0):
        base = run(code, -1)
        for j, (index, n, *_) in enumerate(base["posts"]):
            if (first+index)%DEPTH+n > DEPTH:
                return run(code, j), 1
        return base, 0
    return price
