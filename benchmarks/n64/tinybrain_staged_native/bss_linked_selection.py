"""Bind a BSS portfolio to existing ordinary SDK results for checked reuse."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from bss_portfolio import Observation, Offer, select
from plan_measurements import _identity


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
