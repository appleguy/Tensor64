"""Bind checked, stage-local CPU contacts to a linked precision witness."""
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from codesign.tick_e2e.hot_memory import UnknownAccess
from codesign.tick_e2e.joint_precision import Access, candidate_metrics, choose


def choose_linked_prefix(spec, candidates, *, cut, end):
    """Rank bound link candidates within a captured interval.

    Each candidate supplies its opaque link input and contacts on the same
    clock. Contacts before cut seed state without charging historical work.
    The returned choice is a contact sensitivity for this interval.
    """
    if not 0 <= cut < end:
        raise ValueError("invalid linked replay interval")
    rows = []
    for link_input, contacts in candidates:
        prefix, suffix = [], []
        for contact in contacts:
            if 0 <= contact.begin < contact.end <= cut:
                prefix.append(contact)
            elif cut <= contact.begin < contact.end <= end:
                suffix.append(contact)
            else:
                raise UnknownAccess("contact crosses the linked replay boundary")
        if not suffix:
            raise UnknownAccess("linked replay interval has no contacts")
        metrics = candidate_metrics(replace(spec, entry_contacts=tuple(prefix)), suffix)
        rows.append(dict(link_input=link_input, wall=end-cut, metrics=metrics,
                         windows=(), early=False))
    selected, status = choose(rows, spec.prices, spec.seconds)
    return rows[selected]["link_input"], rows, status


@dataclass(frozen=True)
class Region:
    base: str | int  # Link symbol or checked runtime base, such as captured SP.
    size: int


@dataclass(frozen=True)
class Contact:
    tick: int
    op: str
    region: str
    offset: int
    size: int


@dataclass(frozen=True)
class Interval:
    anchor: str  # entry, pi_issue, or before_use
    packet: int
    contacts: tuple[Contact, ...]


@dataclass(frozen=True)
class StageContacts:
    index: int
    packets: tuple[tuple[str, int], ...]  # Ordered (band.id, pi_bytes).
    intervals: tuple[Interval, ...]


def _overlap(a, b):
    return a.address < b.address+b.size and b.address < a.address+a.size


def _bind(stage, spec, regions):
    packets = tuple((r.band.id, r.band.pi_bytes) for r in stage.wave.requests)
    if not spec.packets or packets != spec.packets or not spec.intervals:
        raise UnknownAccess(f"contact packet geometry drift at stage {spec.index}")
    groups = []
    for interval in spec.intervals:
        if (interval.anchor not in ("entry", "pi_issue", "before_use")
                or not 0 <= interval.packet < len(packets) or not interval.contacts):
            raise UnknownAccess("missing or unsupported contact anchor")
        accesses = []
        last = None
        for contact in interval.contacts:
            base, size = regions.get(contact.region, (0, 0))
            if (not 0 <= contact.offset < contact.offset+contact.size <= size
                    or last is not None and contact.tick < last):
                raise UnknownAccess("contact outside region or out of order")
            last = contact.tick
            accesses.append(Access(last, last+1, contact.op, base+contact.offset, contact.size))
        groups.append((interval, accesses))

    trace = stage.precision.trace

    def hot(wave, plan, detail):
        base = tuple(trace(wave, plan, detail))
        intervals = []
        for interval, accesses in groups:
            try:
                transfer = plan.transfers[interval.packet]
                band = transfer.band
                if (band.id, band.pi_bytes) != packets[interval.packet]:
                    raise UnknownAccess("contact transfer order drift")
                if interval.anchor == "before_use":
                    boundary = plan.witness[transfer.consumers[0]].start
                    origin, lower, upper = boundary, 0, boundary
                else:
                    issue = plan.witness[transfer.events["pi_issue"]]
                    if interval.anchor == "entry":
                        origin, lower, upper = 0, 0, issue.start
                    else:
                        origin, lower, upper = issue.start, issue.start, issue.end
            except (IndexError, KeyError) as error:
                raise UnknownAccess("missing checked contact witness") from error

            placed = [replace(a, begin=origin+a.begin, end=origin+a.end) for a in accesses]
            if any(not lower <= a.begin < a.end <= upper for a in placed):
                raise UnknownAccess("contacts escape their witness interval")
            if any(a.address < hi and lo < a.address+a.size for a in placed
                   for lo, hi in wave.grants["rdram"].windows):
                raise UnknownAccess("CPU region overlaps a candidate landing")
            start, stop = placed[0].begin, placed[-1].end
            allowed = ("flush", "PI", "SP") if interval.anchor == "pi_issue" else ("flush",)
            if any(a.begin < stop and start < a.end and
                   (a.op not in allowed or any(_overlap(a, b) for b in placed)) for a in base):
                raise UnknownAccess("contact order unresolved against base trace")
            if any(start < hi and lo < stop for lo, hi in intervals):
                raise UnknownAccess("overlapping contact intervals")
            intervals.append((start, stop))
            yield from placed

    return replace(stage, precision=stage.precision.with_hot(hot))


@dataclass(frozen=True)
class LinkedContacts:
    link_id: str  # zhash of the exact checked symbol map.
    regions: tuple[tuple[str, Region], ...]
    stages: tuple[StageContacts, ...]

    @classmethod
    def from_document(cls, document):
        """Decode a JSON export of this binding, independent of the model adapter."""
        def interval(row):
            return Interval(row["anchor"], row["packet"],
                            tuple(Contact(**item) for item in row["contacts"]))
        def stage(row):
            return StageContacts(row["index"], tuple((key, size) for key, size in row["packets"]),
                                 tuple(interval(group) for group in row["intervals"]))
        return cls(document["link_id"],
                   tuple((key, Region(**value)) for key, value in document["regions"]),
                   tuple(stage(row) for row in document["stages"]))

    def bind(self, stages, link):
        """Producer hook over the complete tuple before shared placement selection."""
        try:
            observed = subprocess.check_output(["zhash", str(link)], text=True).split()[0]
        except (OSError, IndexError, subprocess.CalledProcessError) as error:
            raise UnknownAccess("cannot attest contact link") from error
        if not self.link_id or observed != self.link_id or not self.stages:
            raise UnknownAccess("contact link identity drift")
        symbols = {}
        for row in Path(link).read_text().splitlines():
            fields = row.split()
            if len(fields) == 4:
                address, size, _, name = fields
                if name in symbols:
                    symbols[name] = None
                else:
                    symbols[name] = (int(address, 16), int(size, 16))

        regions = {}
        for name, region in self.regions:
            if name in regions or region.size <= 0:
                raise UnknownAccess("duplicate or empty contact region")
            if isinstance(region.base, str):
                symbol = symbols.get(region.base)
                if symbol is None or region.size > symbol[1]:
                    raise UnknownAccess("missing, ambiguous or shortened contact symbol")
                address = symbol[0]
            else:
                address = region.base
            regions[name] = address, region.size

        result = list(stages)
        seen = set()
        for spec in self.stages:
            if spec.index in seen or not 0 <= spec.index < len(result):
                raise UnknownAccess("duplicate or missing contact stage")
            seen.add(spec.index)
            result[spec.index] = _bind(result[spec.index], spec, regions)
        return tuple(result)

    def bind_entry(self, stage, link):
        """Existing one-stage callback. A multi-stage description must use bind."""
        return self.bind((stage,), link)[0]
