"""Select an ordinary SDK BSS slot from matched whole-run observations."""
from dataclasses import asdict, dataclass
import json

from whole_run_link import data_slot, verify_data_slot


@dataclass(frozen=True)
class Comparison:
    workload: str
    timing_boundary: str
    execution_path: str
    other_layout: str
    firmware: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value for value in asdict(self).values()):
            raise ValueError("whole-run comparison needs all matching identities")


@dataclass(frozen=True)
class Observation:
    comparison: Comparison
    wall_ticks: int
    source: str
    rom: str
    slot_address: int | None = None

    def __post_init__(self):
        if (not isinstance(self.comparison, Comparison) or type(self.wall_ticks) is not int
                or self.wall_ticks <= 0 or not self.source or not self.rom):
            raise ValueError("expected matched whole-run timing and its source")


@dataclass(frozen=True)
class Offer:
    nm: str
    observation: Observation | None = None
    contacts: tuple = ()  # Bound to this link by the caller.
    headroom: int = 0  # Available bytes from caller's placement calculation.
    rom: str | None = None  # Identity of the image linked with nm.


@dataclass(frozen=True)
class ContactReplay:
    precision: object
    cut: int
    end: int
    source: str


def _coverage(contacts, address, size):
    return tuple((a.begin, a.end, a.op, a.size,
                  ("slot", a.address-address) if address <= a.address < a.address+a.size <= address+size
                  else ("fixed", a.address)) for a in contacts)


def select(slot, offers, *, baseline=None, replay=None, explore=False):
    """Return measured deployment argv, or explicitly explore a matched partial trace."""
    offsets = data_slot(slot)["legal_offsets"]
    if offers.keys() - set(offsets):
        raise ValueError("offer outside legal BSS portfolio")
    if baseline and baseline.slot_address is not None:
        raise ValueError("baseline must identify the ordinary no-extra-argv image")
    rows = []
    winner = None
    best = (baseline.wall_ticks, 0) if baseline else None
    tapes = []
    coverage = set()
    for offset in sorted(offsets):
        spec = dict(slot, offset=offset)
        offer = offers.get(offset)
        observation = offer.observation if offer else None
        address = spec["row_base"]+offset
        if observation is not None and (observation.rom != offer.rom or observation.slot_address != address):
            raise ValueError("observation does not identify the linked BSS offer")
        matched = observation is not None and baseline is not None and observation.comparison == baseline.comparison
        row = dict(offset=offset, address=address, linked=offer is not None, rom=offer.rom if offer else None,
                   observation=asdict(observation) if observation else None,
                   wall_delta_ticks=observation.wall_ticks-baseline.wall_ticks if matched else None,
                   headroom=offer.headroom if offer else None, contacts=None)
        if offer is not None:
            verify_data_slot(offer.nm, spec)
            if type(offer.headroom) is not int or offer.headroom < 0:
                raise ValueError("invalid placement headroom")
            if offer.contacts and replay is not None:
                tapes.append((offset, offer.contacts))
                coverage.add(_coverage(offer.contacts, row["address"], spec["capacity"]))
        if matched and row["wall_delta_ticks"] < 0:
            rank = observation.wall_ticks, -offer.headroom
            if rank < best:
                winner, best = spec, rank
        rows.append(row)

    diagnostic = None if replay is None else dict(
        source=replay.source, cut=replay.cut, end=replay.end,
        coverage="supplied contacts only; preceding and unobserved history unknown")
    if diagnostic is not None and len(tapes) != len(offsets):
        diagnostic["status"] = "incomplete_portfolio_coverage"
    elif diagnostic is not None and len(coverage) != 1:
        diagnostic["status"] = "unequal_contact_coverage"
    elif diagnostic is not None:
        from codesign.tick_e2e.linked_contacts import choose_linked_prefix

        tapes.sort(key=lambda tape: (-offers[tape[0]].headroom, tape[0]))
        try:
            preferred, costs, status = choose_linked_prefix(replay.precision, tapes, cut=replay.cut, end=replay.end)
        except ValueError as error:
            diagnostic.update(status="invalid_contact_replay", error=str(error))
        else:
            by_offset = {item["link_input"]: item for item in costs}
            for row in rows:
                item = by_offset[row["offset"]]
                row["contacts"] = {"metrics": item["metrics"], "relative_cost": item["delta"]}
            diagnostic.update(status=status, preferred_offset=preferred, relative_to_offset=tapes[0][0])
    reason = "measured_improvement" if winner else "ordinary_baseline"
    if explore:
        winner = None
        reason = "no_comparable_contact_replay"
        if diagnostic and diagnostic["status"] == "OPTIMAL":
            winner = dict(slot, offset=diagnostic["preferred_offset"])
            reason = "modeled_contact_exploration"
    return dict(selected=winner, sdk_extra_argv=["--data-slot", json.dumps(winner)] if winner else [],
                reason=reason, baseline=asdict(baseline) if baseline else None,
                offers=rows, contact_replay=diagnostic)
