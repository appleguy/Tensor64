"""VR4300 D-cache maintenance for verified CPU and DMA ownership boundaries."""
from dataclasses import dataclass, replace
from enum import IntEnum

from codesign.event_sim.cache_sim import BufferSpan, DCACHE_LINE_BYTES, DirectMappedCache

LINE = DCACHE_LINE_BYTES
RDRAM = (0x80000000, 0x80800000)


class Conflict(ValueError):
    """The proposed execution cannot use the supplied ownership contract."""


class Op(IntEnum):
    WB = 1
    INV = 2
    WBINV = 3


class Phase(IntEnum):
    BEFORE_READ = 1
    BEFORE_WRITE = 2
    AFTER_READ = 3
    AFTER_WRITE = 4


def bounds(address, size):
    if not RDRAM[0] <= address < address + size <= RDRAM[1]:
        raise Conflict("requires a cached KSEG0 RDRAM range")
    lines = BufferSpan(address, size).line_addresses()
    return lines.start, lines.stop


@dataclass(frozen=True)
class Lease:
    key: str
    start: int
    end: int

    def __post_init__(self):
        if not self.key or bounds(self.start, self.end - self.start) != (self.start, self.end):
            raise Conflict("a lease must exclusively own whole cache lines")


@dataclass(frozen=True)
class Touch:
    lease: str
    address: int
    size: int
    kind: str
    pc: int | None = None


def cpu_touches(instructions, owner):
    """Preserve PC, width and order from a bound CPUInstruction stream."""
    for inst in instructions:
        if inst.kind not in {"load", "store", "cache_wb", "cache_inv"}:
            continue
        if not inst.cached:
            raise Conflict("uncached CPU records require an explicit alias contract")
        yield Touch(owner(inst.address, inst.size), inst.address, inst.size, inst.kind, inst.pc)


@dataclass(frozen=True)
class Dma:
    ticket: int
    lease: str
    address: int
    size: int
    writes_ram: bool = True


@dataclass(frozen=True)
class Action:
    op: Op
    address: int
    size: int


@dataclass(frozen=True)
class Boundary:
    ticket: int
    phase: Phase
    address: int
    size: int
    grant: tuple[int, int]
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class Access:
    touch: Touch
    address: int
    index: int
    prior_known: bool
    hit: bool
    dirty_victim: int | None


@dataclass(frozen=True)
class Plan:
    boundaries: tuple[Boundary, ...]
    accesses: tuple[Access, ...]
    # Entries are (set, occupant), where occupant is None or (address, dirty).
    known_sets: tuple[tuple[int, tuple[int, bool] | None], ...]


class Replay:
    """Replay one witness order. Specialization requires complete CPU coverage.

    The cache starts with unknown contents. A modeled access establishes its
    set. On a conservative run the emitted pre-actions ignore simulated hits.
    """

    def __init__(self, *, complete_cpu=False):
        self.cache = DirectMappedCache()
        self.complete_cpu = complete_cpu
        self.known = set()
        self.leases = {}
        self.active = {}
        self.tickets = set()
        self.accesses = []
        self.boundaries = []

    def acquire(self, lease):
        if lease.key in self.leases or any(
            lease.start < other.end and other.start < lease.end for other in self.leases.values()
        ):
            raise Conflict(f"overlapping live lease {lease.key}")
        self.leases[lease.key] = lease

    def release(self, key):
        if key not in self.leases or any(dma.lease == key for dma in self.active.values()):
            raise Conflict(f"release without exclusive custody {key}")
        del self.leases[key]

    def _owned(self, key, address, size):
        lease = self.leases.get(key)
        start, end = bounds(address, size)
        if lease is None or not lease.start <= start < end <= lease.end:
            raise Conflict(f"rounded range outside live lease {key}: {start:#x}..{end:#x}")
        if any(start < hi and lo < end for lo, hi in (
            bounds(dma.address, dma.size) for dma in self.active.values()
        )):
            raise Conflict(f"access while DMA owns the line at {start:#x}")
        return lease, start, end

    def touch(self, touch):
        _, start, end = self._owned(touch.lease, touch.address, touch.size)
        if touch.kind not in {"load", "store", "cache_wb", "cache_inv"}:
            raise Conflict(f"unsupported CPU access {touch.kind}")
        for address in range(start, end, LINE):
            if touch.kind == "cache_wb":
                self.cache.writeback(address, LINE)
            elif touch.kind == "cache_inv":
                self.cache.invalidate(address, LINE)
            else:
                index = self.cache.index(address)
                access = self.cache.access(address, touch.kind == "store")
                self.accesses.append(Access(touch, address, index, index in self.known,
                                            access.hit, access.dirty_victim_address))
                self.known.add(index)

    def _record(self, dma, lease, phase, lines):
        actions = []
        for address, op in lines:
            if op is None:
                continue
            if op in (Op.WB, Op.WBINV):
                self.cache.writeback(address, LINE)
            if op in (Op.INV, Op.WBINV):
                self.cache.invalidate(address, LINE)
            previous = actions[-1] if actions else None
            if previous and previous.op == op and previous.address + previous.size == address:
                actions[-1] = Action(op, previous.address, previous.size + LINE)
            else:
                actions.append(Action(op, address, LINE))
        self.boundaries.append(Boundary(dma.ticket, phase, dma.address, dma.size,
                                        (lease.start, lease.end), tuple(actions)))

    def begin(self, dma):
        if not 0 < dma.ticket <= 0xffffffff or dma.ticket in self.tickets:
            raise Conflict("DMA ticket must be unique and nonzero")
        lease, start, end = self._owned(dma.lease, dma.address, dma.size)
        lines = []
        for address in range(start, end, LINE):
            index = self.cache.index(address)
            if not self.complete_cpu or index not in self.known:
                op = Op.WBINV if dma.writes_ram else Op.WB
            else:
                resident = self.cache.occupant(index)
                op = None
                if resident is not None and resident[0] == address:
                    if dma.writes_ram:
                        op = Op.WBINV if resident[1] else Op.INV
                    elif resident[1]:
                        op = Op.WB
            lines.append((address, op))
        self._record(dma, lease, Phase.BEFORE_WRITE if dma.writes_ram else Phase.BEFORE_READ,
                     lines)
        self.active[dma.ticket] = dma
        self.tickets.add(dma.ticket)

    def join(self, ticket):
        if ticket not in self.active:
            raise Conflict("DMA completion has no matching live ticket")
        dma = self.active.pop(ticket)
        lease = self.leases[dma.lease]
        start, end = bounds(dma.address, dma.size)
        lines = ((address, Op.INV) for address in range(start, end, LINE)) if dma.writes_ram else ()
        self._record(dma, lease, Phase.AFTER_WRITE if dma.writes_ram else Phase.AFTER_READ, lines)

    def finish(self):
        if self.active:
            raise Conflict("DMA is still live")
        return Plan(tuple(self.boundaries), tuple(self.accesses),
                    tuple((i, self.cache.occupant(i)) for i in sorted(self.known)))


@dataclass(frozen=True)
class WaveCache:
    """Fixed leases at wave entry and steps keyed by verified base graph events.

    Transfer consumers require explicit entries. Other graph events may be
    included when their CPU/DMA work is part of the footprint. A step is a Touch, a nested Dma begin, or an integer nested DMA completion.
    The landing lease key is the corresponding Transfer.ram. An empty tuple
    states that this consumer has no modeled steps.
    """
    leases: tuple[Lease, ...]
    consumers: dict[str, tuple]
    complete_cpu: bool = False


def bind_wave(wave, verified, rows):
    """Attach cache actions to the exact lowered PI / consumer / release order."""
    scope = wave.cache
    transfers = verified.transfers
    consumers = {name for t in transfers for name in t.consumers}
    events = {event.id for event in wave.model.graph.events}
    if not consumers <= scope.consumers.keys() <= events:
        raise Conflict("supply a footprint for each transfer consumer, keyed by graph event")
    replay = Replay(complete_cpu=scope.complete_cpu)
    for lease in scope.leases:
        replay.acquire(lease)
    placed = {r.id: r for r in verified.reservations}
    # Several assembly fragments can share a graph consumer. Replay that
    # consumer once, at its own verified event, after all its required joins.
    timeline = []
    for index, op, _, _ in rows:
        t = transfers[index]
        if op == "PI_ISSUE":
            event = t.events["pi_issue"] if t.mode == "fill" or wave.assembly else t.id + ".post"
            priority = 3
        elif op == "PI_JOIN_RESTORE":
            event, priority = t.events["pi_join"], 2
        elif op == "RELEASE":
            event, priority = t.events["ram_release"], 0
        else:
            continue
        timeline.append((verified.witness[event].start, priority, index, op))
    work = [verified.witness[name] for name, steps in scope.consumers.items() if steps]
    for timing, _, _, _ in timeline:
        if any(span.start < timing < span.end for span in work):
            raise Conflict("DMA or release interleaves an opaque CPU footprint")
    work = sorted(work, key=lambda span: span.start)
    if any(left.end > right.start for left, right in zip(work, work[1:])):
        raise Conflict("overlapping graph CPU footprints need finer event boundaries")
    for name, steps in scope.consumers.items():
        if steps:
            timeline.append((verified.witness[name].start, 4, -1, name))
    grant = wave.grants["rdram"]
    by_id = {t.id: t for t in transfers}
    loads = wave.assembly.loads if wave.assembly else tuple((t.id,) for t in transfers)
    ownership = {}
    remaining = {}
    for load in loads:
        fragments = [placed[by_id[key].ram] for key in load]
        first, last = fragments[0], fragments[-1]
        # N1 graphs use RAM offsets. Check permissions in the grant's space
        # and hand cache pointers to C in canonical KSEG0.
        base = RDRAM[0] if 0 <= first.address < RDRAM[1] - RDRAM[0] else 0
        if any(a.range[1] != b.range[0] for a, b in zip(fragments, fragments[1:])):
            raise Conflict("assembly does not own contiguous bytes")
        start, end = first.range[0] + base, last.range[1] + base
        if bounds(start, end - start) != (start, end) or not grant.permits(start-base, end-start):
            raise Conflict("rounded PI cache range outside verified load/grant")
        lease = Lease(first.id, start, end)
        remaining[lease.key] = len(fragments)
        for fragment in fragments:
            ownership[fragment.id] = lease, fragment.address + base, fragment.size

    ready = set()

    def owner(step):
        if step.lease not in ownership:
            return step.lease
        lease, start, size = ownership[step.lease]
        if (step.lease not in ready or
                not start <= step.address < step.address + step.size <= start + size):
            raise Conflict(f"CPU or nested DMA outside ready fragment {step.lease}")
        return lease.key

    for _, priority, index, op in sorted(timeline):
        if priority == 4:
            for step in scope.consumers[op]:
                if isinstance(step, Touch):
                    replay.touch(replace(step, lease=owner(step)))
                elif isinstance(step, Dma):
                    if step.ticket <= len(transfers):
                        raise Conflict("nested DMA ticket collides with PI namespace")
                    replay.begin(replace(step, lease=owner(step)))
                elif type(step) is int:
                    if step <= len(transfers):
                        raise Conflict("nested DMA join collides with PI namespace")
                    replay.join(step)
                else:
                    raise Conflict("unknown CPU footprint step")
            continue
        t = transfers[index]
        lease, address, size = ownership[t.ram]
        ticket = index + 1
        if op == "PI_ISSUE":
            if t.ram == lease.key:
                replay.acquire(lease)
            if size != t.band.pi_bytes:
                raise Conflict("PI transfer does not match reservation")
            replay.begin(Dma(ticket, lease.key, address, size))
        elif op == "PI_JOIN_RESTORE":
            replay.join(ticket)
            ready.add(t.ram)
        elif op == "RELEASE":
            ready.remove(t.ram)
            remaining[lease.key] -= 1
            if not remaining[lease.key]:
                replay.release(lease.key)
    return replay.finish()


def c_array(name, plan):
    """C99 initializers for joint_cache_actions.h, including empty boundaries."""
    if not name.isascii() or not name.isidentifier():
        raise ValueError("use a C identifier")
    action_rows, boundary_rows = [], []
    for boundary in plan.boundaries:
        offset = len(action_rows)
        action_rows.extend(
            f"    {{0x{a.address:08x}u, {a.size}u, JC_{a.op.name}}},"
            for a in boundary.actions
        )
        begin, end = boundary.grant
        boundary_rows.append(
            f"    {{{boundary.ticket}u, JC_{boundary.phase.name}, "
            f"0x{boundary.address:08x}u, {boundary.size}u, "
            f"0x{begin:08x}u, 0x{end:08x}u, {offset}u, {len(boundary.actions)}u}},"
        )
    return "\n".join([
        f"static const struct jc_action {name}_actions[] = {{",
        *(action_rows or ["    {0},"]), "};",
        f"static const struct jc_boundary {name}_boundaries[] = {{",
        *(boundary_rows or ["    {0},"]), "};",
        f"static const struct jc_plan {name} = {{",
        f"    {name}_boundaries, {len(boundary_rows)}u, {name}_actions, {len(action_rows)}u",
        "};", "",
    ])
