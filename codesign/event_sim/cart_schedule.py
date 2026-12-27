"""PI and SD placement for one warm decode. All bandwidths are service proxies."""
from dataclasses import replace
from math import ceil

from .projection_tick import CAPACITIES, PI_MB_S, PI_SETUP_US, TICK_HZ, Stage
from .resource_dag import Task

RAM = 8 << 20
CART = 64 << 20
SD_MODES = {"isolated_serial": 22.17, "concurrent": 10.3}
RESOURCES = {**CAPACITIES, "sd": 1, "cart": 1}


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


def refills(transfers, image, bank, *, stream_head=False):
    """Spread cold clusters across the body in proportion to consumed bytes."""
    if image <= CART:
        return {}, {}, dict(cart_bytes=image, cold_bytes=0, sd_weight_bytes=0,
                            sd_refills=0, sd_bank_bytes=0)
    if bank <= 0 or bank % 512:
        raise ValueError("need whole sector SD slots")
    required = image + 2 * bank - CART
    groups = list(_clusters(transfers, bank, stream_head))
    total = sum(size for _, size in groups)
    if required > total:
        raise ValueError("insufficient static projection bytes to stream")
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
        # Same bank as two requests ago. Wait for the last *PI* reader
        # of that bank. The RSP subsequently reads from the RDRAM ring.
        deps = ([f"refill.{serial - 1}"] if serial else []) + readers[-2:-1]
        by_first[group[0]] = (name, padded, tuple(deps))
        offset = 0
        for pi in group:
            cold_pi[pi] = name
            transfers[pi].update(sd_offset=sector_bytes + offset, sd_bank=serial % 2,
                                 sd_bank_offset=offset, refill=name)
            offset += transfers[pi]["size"]
        sector_bytes += padded
        readers.append(group[-1])
    assert cold >= required
    return by_first, cold_pi, dict(cart_bytes=image - cold + 2 * bank, cold_bytes=cold,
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
