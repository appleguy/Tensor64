"""Bind a BSS portfolio to existing ordinary SDK results for checked reuse."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess

from bss_portfolio import Observation, Offer, select
from plan_measurements import _identity
from whole_run_link import data_slot, verify_data_slot


@dataclass(frozen=True)
class LinkedRow:
    """Existing offer with the caller's attested build workload and action."""
    offer: str
    workload: str
    action: str
    symbols: Path
    sdk: Path
    observation: Observation | None = None
    contacts: tuple = ()
    headroom: int = 0


def bind(slot, rows, *, workload, bundle, action, section_slot=None,
         baseline=None, replay=None, explore=False, rom_digest=None):
    """Reuse linked outputs with an externally supplied workload and action.

    `action` seals the ordinary bundle JSON. Legacy SDK receipts record
    its path, so the caller must supply the build-time association with this
    action and workload. Use `rom_digest(path)` to check the SDK's original
    ROM on a different host.
    """
    bundle = Path(bundle).resolve()
    bundle_doc = json.loads(bundle.read_text())
    if not workload or _identity(bundle_doc) != action:
        raise ValueError("stale BSS portfolio action or missing workload")
    if baseline is not None and baseline.comparison.workload != workload:
        raise ValueError("baseline observation is for a different workload")
    offers, identities = {}, {}
    names = set()
    for offset, row in rows.items():
        if (not row.offer or row.offer in names
                or (row.workload, row.action) != (workload, action)):
            raise ValueError("BSS row identity differs from the current workload or action")
        names.add(row.offer)
        if row.observation is not None and row.observation.comparison.workload != workload:
            raise ValueError("offer observation is for a different workload")
        sdk = row.sdk.resolve()
        symbols = row.symbols.resolve()
        status = json.loads(sdk.read_text())
        built = status["built"]
        nm = symbols.read_text()
        spec = dict(slot, offset=offset)
        if (status.get("fallback") is not False or Path(built["bundle"]).resolve() != bundle
                or status["data_slot"] != spec or status.get("section_slot") != section_slot
                or (section_slot is not None and built.get("offset") != section_slot["offset"])
                or status.get("route_cpu") != (bundle_doc.get("route_cpu") or "stock")
                or built["symbols"] != status["final_symbols"] or _identity(nm) != built["symbols"]
                or built["rom"] != status["linked_rom"]):
            raise ValueError("SDK result differs from the linked BSS offer")
        if Path(built["file"]).name != built["file"]:
            raise ValueError("invalid SDK ROM filename")
        rom = Path(status["output"]) / built["file"]
        actual = (rom_digest(rom) if rom_digest is not None else
                  subprocess.check_output(["zhash", str(rom)], text=True).split()[0])
        if actual != built["rom"]:
            raise ValueError("SDK image differs from the built ROM")
        offers[offset] = Offer(nm, row.observation, row.contacts, row.headroom, actual)
        identities[offset] = dict(offer=row.offer, workload=workload, action=action, bundle=str(bundle),
                                  sdk=str(sdk), symbols=str(symbols), symbol_pin=built["symbols"],
                                  rom=str(rom), rom_pin=actual, slot=spec,
                                  symbol=spec["symbol"], address=spec["row_base"]+offset)
    result = select(slot, offers, baseline=baseline, replay=replay, explore=explore)
    result["linked_rows"] = list(identities.values())
    choice = result["selected"]
    result["destination"] = identities[choice["offset"]] if choice else None
    return result


def propose(slot, contacts, *, reference_address, slot_contacts, replay, reference_bss_end=None):
    """Compare legal pre-link offsets on one bound, partially observed tape.

    The caller supplies an exclusively available linker row and names the
    contact indices owned by this object. Replay measures contact sensitivity.
    Keep the linked allocation on a modeled tie. Report the reservation high
    water separately from timing and verify it on any fresh link.
    """
    from codesign.tick_e2e.linked_contacts import choose_linked_prefix

    data_slot(slot)
    contacts, owned = tuple(contacts), frozenset(slot_contacts)
    size = slot["capacity"]
    if not owned or any(type(i) is not int or not 0 <= i < len(contacts) for i in owned):
        raise ValueError("missing or invalid slot contact indices")
    start = slot["row_base"]
    stop = start+2048
    for i, row in enumerate(contacts):
        end = row.address + row.size
        if i in owned:
            if row.op not in ("R", "W") or not reference_address <= row.address < end <= reference_address+size:
                raise ValueError("slot contact escapes its reference allocation")
        elif row.size:
            if row.address < reference_address+size and reference_address < end:
                raise ValueError("unbound access intersects the reference slot")
            if row.address < stop and start < end:
                raise ValueError("unbound access intersects the reserved row")
    if reference_bss_end is not None and (type(reference_bss_end) is not int
            or reference_bss_end < reference_address+size):
        raise ValueError("invalid linked BSS end")
    tapes = [(None, contacts)]
    for offset in sorted(slot["legal_offsets"]):
        address = slot["row_base"] + offset
        delta = address-reference_address
        tapes.append((offset, tuple(replace(a, address=a.address+delta) if i in owned else a
                                    for i, a in enumerate(contacts))))
    preferred, costs, status = choose_linked_prefix(replay.precision, tapes, cut=replay.cut, end=replay.end)
    selected = dict(slot, offset=preferred) if status == "OPTIMAL" and preferred is not None else None
    growth = None if reference_bss_end is None else max(0, stop-reference_bss_end)
    for row in costs:
        row["reservation_high_water_growth_bytes"] = 0 if row["link_input"] is None else growth
    return dict(selected=selected,
                sdk_extra_argv=["--data-slot", json.dumps(selected)] if selected else [],
                reference_address=reference_address, reference_bss_end=reference_bss_end,
                costs=costs, status=status, source=replay.source, cut=replay.cut, end=replay.end)


def confirm_proposal(proposal, final_nm):
    """Verify a modeled selection against the newly linked SDK symbol map."""
    selected = proposal["selected"]
    return verify_data_slot(final_nm, selected) if selected is not None else None
