"""Replay linked, ordered references and attach RDRAM service to their owners."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

from prices import number

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from event_sim.cache_sim import BufferSpan, DirectMappedCache


RAM_BYTES = 0x800000
ROW_BYTES = 2048
BANK_SHIFT = 20
CONTENTIONS = {"solo", "pi", "sp", "both", "unknown"}
KINDS = {
    "fetch", "read", "write", "i_invalidate", "i_index_invalidate",
    "d_invalidate", "d_writeback", "d_writeback_invalidate",
    "d_index_writeback_invalidate", "uncached_read", "uncached_write",
    "pi_write", "sp_read", "sp_write",
}
DMA_LANES = {"pi_write": ("PI",), "sp_read": ("SP", "RSP"), "sp_write": ("SP", "RSP")}


def physical(address):
    if 0x80000000 <= address < 0xc0000000:
        address &= 0x1fffffff
    if not 0 <= address < RAM_BYTES:
        raise ValueError(f"layout address outside direct-mapped RDRAM: {address:#x}")
    return address


def locations(layout):
    """Read named RDRAM allocations and optional exact linked symbol subranges."""
    if layout.get("schema") != "ground.layout.v1":
        raise ValueError("memory service needs ground.layout.v1")
    rows = [row for group in ("fixed", "homes", "leases")
            for row in layout.get(group, ()) if row["space"] == "ram"
            and row.get("address") is not None]
    rows.extend(layout.get("symbols", ()))
    landing = layout.get("landing")
    if landing:
        rows.extend(dict(name=f"landing.{index}", address=address, bytes=landing["fit"])
                    for index, address in enumerate(landing["blocks"]))
    result = {}
    for row in rows:
        name = row.get("object") or row["name"]
        start, size = physical(row["address"]), row["bytes"]
        if type(size) is not int or size <= 0 or start + size > RAM_BYTES:
            raise ValueError(f"invalid linked RDRAM range for {name}")
        previous = result.setdefault(name, (start, size))
        if previous != (start, size):
            raise ValueError(f"{name}: give each linked copy or lease a distinct ID")
    return result


class Memory:
    def __init__(self, layout):
        self.locations = locations(layout)
        self.i = DirectMappedCache(16 * 1024, 32)
        self.d = DirectMappedCache(8 * 1024, 16)
        self.tags = {self.i: {}, self.d: {}}
        self.rows = {}

    def reset_rows(self):
        self.rows.clear()

    def reference(self, ref, events, conflicts):
        kind = ref["kind"]
        if kind not in KINDS:
            raise ValueError(f"unknown linked access kind {kind!r}")
        condition = ref.get("condition", "unknown")
        mode = ref.get("mode", "service")
        if condition not in CONTENTIONS or mode not in {"service", "retry", "notice"}:
            raise ValueError(f"invalid linked access condition or mode for {ref['job']}")
        try:
            start, size = self.locations[ref["object"]]
        except KeyError as exc:
            raise ValueError(f"no linked RDRAM address for {ref['object']}") from exc
        offset, length = ref.get("offset", 0), ref["bytes"]
        if (type(offset) is not int or type(length) is not int
                or offset < 0 or length <= 0 or offset + length > size):
            raise ValueError(f"linked access outside {ref['object']}")
        address = start + offset
        if kind.startswith(("uncached_", "pi_", "sp_")):
            self._requests(kind, address, length, condition, mode, events)
        elif kind in {"fetch", "read", "write"}:
            cache = self.i if kind == "fetch" else self.d
            refill = "i_refill" if kind == "fetch" else "d_refill"
            for line in BufferSpan(address, length).line_addresses(cache.line_bytes):
                index = cache.index(line)
                victim = self.tags[cache].get(index)
                outcome = cache.access(line, write=kind == "write")
                if not outcome.line_fills:
                    continue
                if victim is not None:
                    conflicts[(mode, refill, ref["object"], victim)] += 1
                if outcome.dirty_evictions:
                    self._requests("d_writeback", outcome.dirty_victim_address,
                                   cache.line_bytes, condition, mode, events)
                self.tags[cache][index] = ref["object"]
                self._requests(refill, line, cache.line_bytes, condition, mode, events)
        else:
            cache = self.i if kind.startswith("i_") else self.d
            for line in BufferSpan(address, length).line_addresses(cache.line_bytes):
                index = cache.index(line)
                resident = cache.occupant(index)
                if resident is None:
                    continue
                tag, dirty = resident
                if "_index_" not in kind and tag != line:
                    continue
                if kind.startswith("d_") and "writeback" in kind and dirty:
                    self._requests("d_writeback", tag, cache.line_bytes, condition, mode, events)
                    cache.writeback(tag, cache.line_bytes)
                if kind.endswith("invalidate"):
                    cache.invalidate(tag, cache.line_bytes)
                    self.tags[cache].pop(index)

    def _requests(self, kind, address, length, condition, mode, events):
        if kind.startswith("uncached_"):
            kind = f"{kind}_{length}b"
        events[(mode, kind, condition)] += 1
        for page in BufferSpan(address, length).line_addresses(ROW_BYTES):
            bank = page >> BANK_SHIFT
            previous = self.rows.get(bank)
            if previous is None:
                event = "row_open"
            elif previous[0] != page:
                event = "row_switch"
            else:
                event = "row_hit"
            qualifier = condition
            if previous is None or previous[1:] != (kind, condition):
                qualifier = "unknown"
            events[(mode, f"{kind}.{event}", qualifier)] += 1
            self.rows[bank] = page, kind, condition


class Prices:
    def __init__(self, machine, comparison):
        self.table = machine.get("layout_prices", {})
        self.assumptions = comparison.get("include_non_console_prices", False)

    def price(self, event, condition):
        key = f"{event}.{condition}"
        row = self.table.get(key)
        if row is None:
            return None
        evidence = row.get("evidence")
        if evidence not in {"console", "emulator", "assumed"} or not row.get("source"):
            raise ValueError(f"incomplete layout price evidence for {key}")
        if evidence != "console" and not self.assumptions:
            return None
        lo, value, hi = [number(row, name) for name in ("lo_ns", "ns", "hi_ns")]
        if not lo <= value <= hi:
            raise ValueError(f"layout price outside its bounds: {key}")
        return lo, value, hi, evidence, row["source"]


def _service(new, old, prices):
    totals = [0., 0., 0.]
    terms, unpriced = {}, {}
    for mode, event, condition in sorted(new.keys() | old.keys()):
        delta = new[mode, event, condition] - old[mode, event, condition]
        if mode == "retry" or not delta or event.endswith(".row_hit"):
            continue
        # Refill and writeback prices include their baseline row mix. A separate
        # row charge on those requests needs a measured incremental price.
        key = f"{mode}:{event}.{condition}"
        price = prices.price(event, condition)
        if price is None:
            unpriced[key] = delta
            continue
        lo, point, hi, evidence, source = price
        low, high = sorted((delta * lo, delta * hi))
        totals[0] += low / 1000
        totals[1] += delta * point / 1000
        totals[2] += high / 1000
        terms[key] = dict(count=delta, ns=point, range_ns=[lo, hi],
                          evidence=evidence, source=source)
    return totals, terms, unpriced


def _flat(events):
    return {":".join(key): count for key, count in sorted(events.items())}


def prefix_layout_trace(workload, later_count):
    """Keep the linked references belonging to a prefix of a recorded reply."""
    comparison = workload.get("layout_memory")
    if not comparison or not comparison.get("traces"):
        return
    traces = {}
    for name, trace in comparison["traces"].items():
        prefix, _, tail = name.partition(".")
        position, _, stage = tail.partition(".")
        if prefix == "token" and position.isdecimal() and stage and int(position) >= later_count:
            continue
        traces[name] = trace
    workload["layout_memory"] = dict(comparison, traces=traces)


def attach_layout_service(description, machine):
    """Price an optional ordered trace relative to a base with known accounting."""
    comparison = description["layout_memory"]
    if not comparison.get("source"):
        raise ValueError("layout memory references need a trace source")
    reference_layout = comparison.get("reference")
    absolute = comparison.get("base_excludes_memory", False)
    if absolute == (reference_layout is not None):
        raise ValueError("declare either a reference layout or memory-free base work")
    target = Memory(comparison["layout"])
    reference = Memory(reference_layout) if reference_layout is not None else None
    traces = comparison.get("traces", {})
    unknown = traces.keys() - {stage["op"] for stage in description["stages"]}
    if unknown:
        raise ValueError(f"memory trace has unknown stages: {sorted(unknown)}")
    for ref in comparison.get("warmup", ()):
        target.reference(ref, Counter(), Counter())
        if reference is not None:
            reference.reference(ref, Counter(), Counter())
    price = Prices(machine, comparison)
    stages, reports = [], []
    for stage in description["stages"]:
        accesses = traces.get(stage["op"], stage.get("memory_trace", ()))
        if not accesses:
            stages.append(stage)
            continue
        if "program" not in stage:
            raise ValueError(f"{stage['op']}: memory trace requires an ordered program")
        jobs = {job["id"]: job for job in stage["program"]}
        candidate, baseline = defaultdict(Counter), defaultdict(Counter)
        conflicts, old_conflicts = defaultdict(Counter), defaultdict(Counter)
        # Banks can be reopened by untraced requesters in a stage gap. Cache
        # state persists across covered stages in the described execution.
        target.reset_rows()
        if reference:
            reference.reset_rows()
        notice = {}
        for ref in accesses:
            name = ref["job"]
            if name not in jobs:
                raise ValueError(f"{stage['op']}: no program job {name}")
            lane = jobs[name]["resource"]
            expected_lanes = DMA_LANES.get(ref["kind"], ("CPU",))
            if lane not in expected_lanes:
                raise ValueError(f"{name}: {ref['kind']} needs {' or '.join(expected_lanes)} owner")
            if ref.get("mode") == "notice":
                completion = ref["completion"]
                if lane != "CPU" or jobs[completion]["resource"] not in {"PI", "RSP", "SP", "SD", "fence"}:
                    raise ValueError(f"{name}: notice requires a device completion")
                if all(completion not in jobs[name].get(key, ())
                       for key in ("after", "after_delay", "post_after")):
                    raise ValueError(f"{name}: notice must depend on its completion")
                prior = notice.setdefault(completion, name)
                if prior != name:
                    raise ValueError(f"multiple notice passes for {completion}")
            target.reference(ref, candidate[name], conflicts[name])
            if reference:
                reference.reference(ref, baseline[name], old_conflicts[name])
        program = []
        for job in stage["program"]:
            name = job["id"]
            if name not in candidate:
                program.append(job)
                continue
            current, previous = candidate[name], baseline[name]
            bounds, terms, unpriced = _service(current, previous, price)
            reports.append(dict(stage=stage["op"], job=name, bounds_us=bounds,
                                events=_flat(current), reference_events=_flat(previous),
                                conflicts=_flat(conflicts[name]),
                                reference_conflicts=_flat(old_conflicts[name]),
                                terms=terms, unpriced=unpriced))
            if bounds[1] < -job.get("work_us", 0) and job["resource"] != "PI":
                raise ValueError(f"{name}: layout credit exceeds base work")
            program.append(dict(job, layout_service_us=bounds[1]))
        stages.append(dict(stage, program=program))
    return dict(description, stages=stages, layout_memory_report=reports)
