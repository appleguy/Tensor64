"""Lower one exact-address expert-call capture and price a separate check arm."""
from collections import Counter, defaultdict, deque
import gzip
import json
from pathlib import Path

from window import CPU_PS, PS_PER_US

MASTER_TICKS_PER_US = 187.5
MASTER_PS = PS_PER_US / MASTER_TICKS_PER_US


def compact_edges(path, begin, end, base=0):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            if line.startswith(('["G"', '["A"', '["S"', '["Y"', '["y"', '["status"')):
                tag, tick, pc, *args = json.loads(line)
                if tick > end:
                    break
                if tick >= begin:
                    yield tag, tick - base, pc, *args


def link_dmas(stream):
    """Retain FIFO identity even when an SP start stamp leads its CPU owner."""
    pending = defaultdict(deque)
    starts, completions = {}, {}
    for i, row in enumerate(stream):
        kind, _, _, pa, size, flags, owner, _ = row
        if owner != 2 or kind not in "SA":
            continue
        key = pa, size, flags
        if kind == "S":
            pending[key].append(i)
            starts[i] = row
        elif pending[key]:
            completions[pending[key].popleft()] = i
    if pending and any(pending.values()):
        raise ValueError("packet ends with outstanding SP DMA")
    return starts, completions


def reference_profile(rows, launch_pc, shape, launches):
    """Independent Ares DMA issue/service intervals for equal kernel shapes.

    Remove time after the previous DMA completed only when launch order
    demonstrates it was exposed. Back-to-back queued DMAs depend on prior
    issue rather than service. Kernel exit has no portable architectural
    halt stamp in this capture; the last result DMA is the observed fence.
    """
    blocks, block = [], None

    def append():
        if block is not None and [tuple(r[4:]) for r in block[1] if r[0]=="S"] == shape:
            blocks.append(block)

    for row in rows:
        if row[0] == "G":
            append()
            block = (row[1], []) if row[2] == launch_pc else None
        elif block and row[0] in ("S", "A"):
            block[1].append(row)
        if len(blocks) == launches:
            break
    if len(blocks) != launches:
        raise ValueError("independent capture does not contain equal kernel shapes")
    profiles = []
    for begin, events in blocks:
        issued = [r for r in events if r[0] == "S"]
        pending = defaultdict(deque)
        ends = {}
        index = 0
        for row in events:
            key = tuple(row[3:])
            if row[0] == "S":
                pending[key].append(index)
                index += 1
            elif pending[key]:
                ends[pending[key].popleft()] = row[1]
        if len(ends) != len(issued):
            raise ValueError("independent launch contains incomplete DMA edges")
        intervals = []
        for i, (_, at, *_rest) in enumerate(issued):
            if not i:
                intervals.append((False, max(0, at-begin)))
            else:
                exposed = at >= ends[i - 1]
                previous = ends[i - 1] if exposed else issued[i - 1][1]
                intervals.append((exposed, max(0, at-previous)))
        profiles.append(intervals)
    return profiles


def build(window, binary_stream, rows, symbols, cachepart, donors, matching,
          pi_price, i_fill_ps, d_fill_ps, wb_ps):
    """Evaluate one linked CPU instruction trace with explicit SP and PI jobs.

    IRQ handler body runs at the recorded instruction boundary, gated by the
    modeled PI completion. Poll retries use an event flag. The captured
    instruction path and cache sequence are fixed outside those retries.
    """
    records = list(rows(binary_stream))
    origin = records[0][-1]
    begin_time = lambda row: ((row[-1] - origin + 2**31) % 2**32) - 2**31
    dma, complete = link_dmas(records)
    shape = []
    launch_at = [i for i, r in enumerate(records) if r[0] == "W" and r[3] == 0x04040010]
    launch_pc = records[launch_at[0]][1]
    for i, r in dma.items():
        if launch_at[0] < i < launch_at[1]:
            shape.append((r[4], r[5]))
    profile = reference_profile(donors, launch_pc, shape, len(launch_at))
    pi_prefix = max((r for r in matching if r[0] == "Y" and r[1] < 0), key=lambda r: r[1])
    pi_next = next(r for r in matching if r[0] == "Y" and r[1] >= 0)
    first_pi_end = next(r[1] for r in matching if r[0] == "y" and r[1] > 0)
    # The completed packet capture logs 128-byte PI commits at issue. Their
    # sum supplies the next command and its equal-length incoming packet.
    pi_bytes = sum(r[4] for r in records if r[0] == "A" and r[-2] == 1)
    if not pi_bytes or pi_prefix[-1] or pi_next[-1]:
        raise ValueError("missing queued cartridge-to-RDRAM command")
    offset = -pi_prefix[1]
    ps = lambda tick: round(MASTER_PS * tick)
    us = lambda tick: tick / MASTER_TICKS_PER_US
    incoming = window.pi("incoming-pi", pi_prefix[-2], pi_bytes, [],
                         pi_price, "machine.json v6_console PI class")
    window.ordered("call-entry", "cpu", at=ps(offset), remember=True)
    source = "cold expert call: linked VR4300 instruction count, one nominal issue cycle"
    dma_price = "filled Ares ordered equal-shape expert launch; inter-DMA private/exposed intervals"
    observed = {"call": (0., us(begin_time(records[-1]))),
                "incoming-pi": (us(pi_prefix[1]), us(first_pi_end)),
                "next-pi": (us(pi_next[1]), None)}
    refs = Counter()
    instr_pending = 0
    n = -1
    pos = 0
    engine_from = None
    pi_issued = False
    active_py = cachepart(symbols)
    latest = None
    finished = []
    entered_irq = 0
    markers = {}
    dma_clock = None

    # Detect runs of repeated SP status reads in the same linked branch.
    # Retain one terminal read. A read separated by useful memory/CPU work
    # still runs once as part of the observed instruction path.
    status = [(i, r[1]) for i, r in enumerate(records)
              if r[0] == "R" and r[3] == 0x04040010]
    groups = []
    for i, pc in status:
        if groups and pc == groups[-1][-1][1] and i - groups[-1][-1][0] <= 28:
            groups[-1].append((i, pc))
        else:
            groups.append([(i, pc)])
    dropping, terminal = set(), {}
    for group in groups:
        if len(group) < 2:
            continue
        first, last = group[0][0], group[-1][0]
        progress = [idx for idx, done in complete.items() if first <= done <= last]
        if not progress:
            continue
        target = max(progress, key=complete.get)
        if not all(r[0] in "FRAS" and
                   (r[0] != "R" or r[3] == 0x04040010 or r[5] == 1)
                   for r in records[first:last]):
            continue
        dropping.update(range(first, last))
        terminal[last] = target

    def flush(i):
        nonlocal instr_pending
        if instr_pending:
            window.ordered(f"cpu/{i}/issue", "cpu", ps=instr_pending*CPU_PS, source=source)
            instr_pending = 0

    def compute_end():
        if engine_from is not None:
            name = f"launch{n}/result"
            # The last output DMA fence is observable in both captures.
            window.add(name, after=finished)
            window.edges[f"launch{n}"] = engine_from, name
            begin, _ = observed[f"launch{n}"]
            observed[f"launch{n}"] = begin, max(observed[key][1] for key in finished
                                                  if observed[key][1] is not None)

    for i, row in enumerate(records):
        kind, pc, _, pa, amount, flags, owner, stamp = row
        if kind == "P":
            continue
        requests = active_py.offer(row)
        for req in requests:
            refs[req.price_id] += 1
            flush(i)
            gross = {"cpu.cache.i.refill": i_fill_ps, "cpu.cache.d.refill": d_fill_ps,
                     "cpu.cache.d.writeback": wb_ps}.get(req.price_id)
            if gross is None:
                window.unpriced.add(req.price_id)
                continue
            window.cache(req.id, req.price_id, req.address, req.bytes, req.direction, gross,
                         "r8 VI-off solo I refill / November VI-off D refill and write-back")
        if i in dropping and kind in "FR":
            continue
        if kind == "F":
            if pc == 0x80000180:
                flush(i)
                irq = f"interrupt{entered_irq}"
                deps = [incoming] if entered_irq == 1 else ()
                window.ordered(irq, "cpu", deps, remember=True)
                observed[irq] = (us(begin_time(row)), None)
                entered_irq += 1
            instr_pending += 1
        elif i in launch_at:
            flush(i)
            compute_end()
            prior = f"launch{n}/result" if n >= 0 else dma_clock
            n += 1
            pos = 0
            name = f"launch{n}"
            engine_from = window.ordered(name+"/issue", "cpu", [prior], remember=True)
            observed[name] = (us(begin_time(row)), None)
            latest, finished = None, []
        elif kind == "S" and owner == 2:
            key = f"sp{i}"
            size, direction = amount, "write" if flags else "read"
            if n < 0:
                flush(i)
                mark = window.add(key+"/issue", "rsp", [window.lanes["cpu"], dma_clock])
                deps = [mark]
            else:
                last_done, work = profile[n][pos]
                predecessor = (latest[1 if last_done else 0] if latest else engine_from)
                mark = window.add(key+"/issue", "rsp", [predecessor], ps=ps(work), source=dma_price)
                # The SP DMA FIFO can queue, but the actual data path drains in order.
                deps = [mark, dma_clock]
                pos += 1
            dma_clock = window.sp(key, pa, size, direction, deps)
            latest = mark, dma_clock
            finished.append(dma_clock)
            markers[i] = dma_clock
            window.edges[key] = mark, dma_clock
            done_tick = begin_time(records[complete[i]])
            start_tick = begin_time(row)
            observed[key] = us(start_tick), us(done_tick) if done_tick >= start_tick else None
        elif kind == "R" and pa in (0x04040010, 0x04600010):
            flush(i)
            if i in terminal and terminal[i] in markers:
                window.poll(f"poll{i}", markers[terminal[i]], pa)
            else:
                price = "mmio_sp_status" if pa == 0x04040010 else "mmio_pi_status"
                window.ordered(f"status{i}", "cpu", price=price, io_address=pa)
        elif kind == "W" and pa == 0x0460000c:
            flush(i)
            window.pi("next-pi", pi_next[-2], pi_bytes, [window.lanes["cpu"]],
                      pi_price, "machine.json v6_console PI class")
            pi_issued = True
        elif kind in "RW" and pa >= 0x00800000:
            window.unpriced.add(f"MMIO {'read' if kind == 'R' else 'write'} {pa:#x}")
    flush(len(records))
    compute_end()
    if not pi_issued or entered_irq != 2:
        raise ValueError("unexpected exception/PI sequence in packet")
    ret = window.ordered("call-return", "cpu", ["launch1/result"])
    window.edges["call"] = "call-entry", ret
    window.unpriced.add("Unmeasured autonomous VI phase and guest IRQ preemption")
    window.unpriced.add("No SD request in the call capture; incoming cartridge fill state is supplied at the cut")
    window.unpriced.add("I refill and dirty-victim requests use blocking issue")
    window.unpriced.add("RSP halt internal edge absent; final result DMA reported separately")
    if len(terminal) == 0:
        raise ValueError("expert packet did not expose an SP poll")
    count = dict(refs, fetches=sum(r[0]=="F" for r in records), sp_commands=len(dma),
                 sp_bytes=sum(r[4] for r in dma.values()), pi_bytes=pi_bytes,
                 observed_irqs=entered_irq, retry_loops=len(terminal))
    keep = ["call", "launch0", "launch1", "interrupt0", "interrupt1", "incoming-pi", "next-pi",
            *(f"sp{i}" for i in dma)]
    return window.input(keep), observed, count
