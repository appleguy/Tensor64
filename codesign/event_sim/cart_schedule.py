"""PI and SD placement for one warm decode. All bandwidths are service proxies."""
from bisect import bisect_left
from dataclasses import dataclass, replace
from math import ceil, isfinite

from .projection_tick import CAPACITIES, PI_MB_S, PI_SETUP_US, TICK_HZ, Stage
from .resource_dag import Poll, Task

RAM = 8 << 20
CART = 64 << 20
SD_MODES = {"isolated_serial": 22.17, "concurrent": 10.3}
RESOURCES = {**CAPACITIES, "sd": 1, "cart": 1}


class InsufficientCartCapacity(ValueError):
    """Too few streamable weight bytes to make the placement fit."""


def place_state(graph, calls, memory, ring):
    """Swap whole layers via a single scratch slot, if local state overflows.

    The graph serializes the layers. KV reads only the old prefix and writes
    one new position. Matrix updates read and write the whole state. Both
    assume writable cart SDRAM and symmetric PI service, still unverified.
    """
    before = memory["rdram_bytes"] + ring
    count = read = write = slot = 0
    stages = dict(calls)
    if before > RAM:
        matrix = "matrix_count" in memory
        op = "GDN2RecurrentStep" if matrix else "KVAppend"
        layers = [n for n in calls if graph.nodes[n]["op"] == op]
        slot = (memory["matrix_bytes_each"] if matrix
                else memory["kv_bytes"] // memory["kv_layers"])
        count = 1 + ceil((before - RAM) / slot)
        if count > len(layers):
            raise ValueError("insufficient swappable state")
        write = slot if matrix else slot // graph.graph["context"]
        read = slot if matrix else slot - write

        def dma(direction, size):
            return Stage("spill_" + direction, "pi", ceil(size / 65536) * PI_SETUP_US + size / PI_MB_S)

        for n in layers[:count]:
            stages[n] = [dma("read", read), *calls[n], dma("write", write)]
    return stages, dict(local_only_bytes=before, ring_bytes=ring,
                        rdram_bytes=before - max(count - 1, 0) * slot,
                        spill_layers=count, spill_scratch_bytes=slot, spill_cart_bytes=count * slot,
                        spill_pi_read_bytes=count * read, spill_pi_write_bytes=count * write)


def _clusters(transfers, bank, stream_head):
    """Consecutive static slabs, optionally including the tied output scan."""
    group, used = [], 0
    for name, tr in transfers.items():
        if tr["weight"] == "vocab" and not stream_head:
            continue
        if tr["address_ready"] is not None:
            raise ValueError("route-dependent loads must use a routed placement")
        if tr["size"] > bank:
            raise ValueError("SD slot smaller than projection slab")
        if used + tr["size"] > bank:
            yield group, used
            group, used = [], 0
        group.append(name)
        used += tr["size"]
    if group:
        yield group, used


def refills(transfers, image, bank, *, stream_head=False, slots=2, cart_limit=CART):
    """Spread cold clusters across the body in proportion to consumed bytes."""
    if image <= cart_limit:
        return {}, {}, dict(cart_bytes=image, cold_bytes=0, sd_weight_bytes=0,
                            sd_refills=0, sd_bank_bytes=0)
    if bank <= 0 or bank % 512:
        raise ValueError("need whole sector SD slots")
    if slots < 1:
        raise ValueError("need at least one SD slot")
    required = image + slots * bank - cart_limit
    groups = list(_clusters(transfers, bank, stream_head))
    total = sum(size for _, size in groups)
    if required > total:
        raise InsufficientCartCapacity("insufficient static projection bytes to stream")
    by_first, cold_pi, readers = {}, {}, []
    seen = cold = sector_bytes = 0
    for group, size in groups:
        seen += size
        if cold * total >= required * seen:
            continue
        cold += size
        padded = ceil(size / 512) * 512
        serial = len(readers)
        name = f"refill.{serial}"
        # Wait for the last *PI* reader of the previous refill in this slot.
        # of that bank. The RSP subsequently reads from the RDRAM ring.
        deps = [f"refill.{serial - 1}"] if serial else []
        if serial >= slots:
            deps.append(readers[serial - slots])
        by_first[group[0]] = (name, padded, tuple(deps))
        offset = 0
        for pi in group:
            cold_pi[pi] = name
            transfers[pi].update(sd_offset=sector_bytes + offset, sd_bank=serial % slots,
                                 sd_bank_offset=offset, refill=name)
            offset += transfers[pi]["size"]
        sector_bytes += padded
        readers.append(group[-1])
    assert cold >= required
    return by_first, cold_pi, dict(cart_bytes=image - cold + slots * bank, cold_bytes=cold,
                                   sd_weight_bytes=sector_bytes, sd_refills=len(readers),
                                   sd_bank_bytes=bank)


def issue(tasks, placement, mode):
    """Bind every cold PI to a completed refill. In serial mode PI and SD exclude one another."""
    first, cold, _ = placement
    rate = SD_MODES[mode]
    lock = ("cart",) if mode == "isolated_serial" else ()
    for task in tasks:
        if task.name in first:
            name, size, deps = first[task.name]
            yield Task(name, ceil((204 + size / rate) * TICK_HZ / 1e6), ("sd",) + lock, deps)
        if "pi" in task.resources or "sd" in task.resources:
            after = (cold[task.name],) if task.name in cold else ()
            task = replace(task, resources=task.resources + lock, depends_on=task.depends_on + after)
        yield task


@dataclass(frozen=True)
class StagedRead:
    """Ordered refill of one cart slot. Reader pairs carry prefix ends in bytes."""

    name: str
    size: int
    readers: tuple[tuple[str, int], ...]
    address_after: tuple[str, ...] = ()
    job_ends: tuple[int, ...] = ()


@dataclass(frozen=True)
class EarlySD:
    slots: int
    slot_bytes: int
    job_bytes: int = 128 << 10
    prefix: bool = True
    rate: float = SD_MODES["concurrent"]
    command_us: float = 204
    publish_us: float = 0
    observe_us: float = 0
    visibility_us: float = 0
    overlap: bool = True
    retry_us: float = 0
    gap_us: float = 0


def early_issue(tasks, refills, policy):
    """Bind PI consumers to observed SD prefixes, returning tasks and leases.

    The caller supplies refill order and PI requests wholly inside the slot.
    One ordered list per refill, one SD engine, and PI-idle publication and
    observation. Observations are scheduled on demand after media completion
    plus the supplied visibility lag. This is a host scheduling sensitivity
    with ideal knowledge of when to request a useful observation unless
    retry_us is positive. Then poll from first PI demand at a fixed cadence.
    """
    p = policy
    if (p.slots < 1 or p.slot_bytes < 512 or p.slot_bytes % 512
            or not 512 <= p.job_bytes <= 128 << 10 or p.job_bytes % 512
            or p.slots * ceil(p.slot_bytes / p.job_bytes) > 63):
        raise ValueError("invalid staging geometry or more than 63 ring entries")
    times = (p.command_us, p.publish_us, p.observe_us, p.visibility_us, p.retry_us, p.gap_us)
    if not isfinite(p.rate) or p.rate <= 0 or any(not isfinite(t) or t < 0 for t in times):
        raise ValueError("invalid SD service parameters")

    def ticks(us):
        return ceil(us * TICK_HZ / 1e6)

    control, leases, ready = [], [], {}
    task_by_name = {task.name: task for task in tasks}
    last_job = None
    for index, batch in enumerate(refills):
        if (batch.size <= 0 or batch.size % 512 or batch.size > p.slot_bytes
                or not batch.readers):
            raise ValueError("invalid staging refill")
        ends = batch.job_ends or (*range(p.job_bytes, batch.size, p.job_bytes), batch.size)
        if (ends[-1] != batch.size or p.slots * len(ends) > 63
                or any(type(end) is not int or end % 512 or not 0 < end - start <= p.job_bytes
                       for start, end in zip((0, *ends[:-1]), ends))):
            raise ValueError("invalid descriptor cuts or ring capacity")
        last_job_start = ends[-2] if len(ends) > 1 else 0
        if max(end for _, end in batch.readers) <= last_job_start:
            raise ValueError("staging refill has an unread final descriptor")
        names = tuple(name for name, _ in batch.readers)
        old = leases[index - p.slots] if index >= p.slots else None
        publish = batch.name + ".post"
        previous_post = (leases[-1]["publish"],) if leases else ()
        wait = batch.address_after + previous_post + (old["readers"] if old else ())
        control.append(Task(publish, ticks(p.publish_us), ("cpu", "pi"), tuple(dict.fromkeys(wait))))
        jobs = {}
        for offset, end in zip((0, *ends[:-1]), ends):
            job = f"{batch.name}.sd.{end}"
            if last_job and p.gap_us:
                gap = job + ".gap"
                control.append(Task(gap, ticks(p.gap_us), (), (last_job,)))
                last_job = gap
            wait = (publish,) + ((last_job,) if last_job else ())
            resources = ("sd",) if p.overlap else ("sd", "cart")
            control.append(Task(job, ticks(p.command_us + (end - offset) / p.rate), resources, wait))
            jobs[end] = job
            last_job = job
        observations = {}
        for reader, needed in batch.readers:
            if (reader in ready or reader not in task_by_name or "pi" not in task_by_name[reader].resources
                    or not 0 < needed <= batch.size):
                raise ValueError(f"invalid staging reader {reader}")
            end = ends[bisect_left(ends, needed)] if p.prefix else batch.size
            if end not in observations:
                visible = f"{batch.name}.visible.{end}"
                observed = f"{batch.name}.head.{end}"
                control.append(Task(visible, ticks(p.visibility_us), (), (jobs[end],)))
                if p.retry_us:
                    demand = task_by_name[reader]
                    dependencies = tuple(dict.fromkeys((*demand.depends_on, publish, visible)))
                    control.append(Poll(observed, ticks(p.observe_us), ("cpu", "pi"),
                                        dependencies, demand.ready_tick, ticks(p.retry_us)))
                else:
                    control.append(Task(observed, ticks(p.observe_us), ("cpu", "pi"), (visible,)))
                observations[end] = observed
            ready[reader] = observations[end]
        leases.append(dict(slot=index % p.slots, publish=publish, readers=names))
    # Control can claim an idle PI between ordinary requests. It never
    # interrupts an in-flight request.
    adjusted = [replace(task, depends_on=task.depends_on + (ready[task.name],))
                if task.name in ready else task for task in tasks]
    program = control + adjusted
    if not p.overlap:
        program = [replace(task, resources=task.resources + ("cart",))
                   if "pi" in task.resources or ("sd" in task.resources and "cart" not in task.resources)
                   else task for task in program]
    return program, leases, ready


def staging_metrics(base, schedule, leases, ready):
    """Measure leases and dependency-exposed delay on the fixed PI chain."""
    spans = {span.name: span for span in schedule.spans}
    last_release = {}
    for lease in leases:
        slot, post = lease["slot"], spans[lease["publish"]]
        if post.start < last_release.get(slot, 0):
            raise ValueError("refill overlaps a live cart slot")
        last_release[slot] = max(spans[reader].end for reader in lease["readers"])
    release_wait = 0
    for task in base:
        if task.name in ready:
            otherwise = max([task.ready_tick, *(spans[dep].end for dep in task.depends_on)])
            release_wait += max(0, spans[ready[task.name]].end - otherwise)
    return dict(pi_release_wait_ticks=release_wait, checked_leases=len(leases))
