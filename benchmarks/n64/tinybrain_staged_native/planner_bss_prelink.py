"""Explicit unpriced JV placement experiment bound to an ordinary linked offer."""
import json
from pathlib import Path

from plan_measurements import _identity
from whole_run_link import data_slot


def prepare(root, request, *, read, workload):
    root = Path(root).resolve()
    base = root / "ordinary/solve/bundle.json"
    manifest = root / "offers/measured.json"
    if Path(request["base"]).resolve() != base or Path(request["manifest"]).resolve() != manifest:
        raise ValueError("experiment is not bound to this ordinary plan")
    bundle = Path(request["bundle"]).resolve()
    section = request["section_slot"]
    if not any((manifest.parent / row["bundle"]).resolve() == bundle
               and row.get("text_placement") == section for row in read(manifest)["programs"]):
        raise ValueError("experiment bundle and section are not an existing offer")
    original = workload(base)
    if workload(bundle) != original or _identity(dict(name=original.name, prompt=list(original.prompt),
                                                       cap=original.cap)) != request["workload_identity"]:
        raise ValueError("experiment workload differs from the full ordinary workload")
    if _identity(read(bundle)) != request["action"]:
        raise ValueError("experiment action differs from the ordinary offer")
    receipt = read(root / "sdk.json")
    built = receipt["built"]
    reference_map = Path(request["reference_map"]).resolve()
    if (reference_map != root / "final.nm" or not receipt.get("reproduced")
            or receipt.get("measurement_status") != "matched"
            or receipt.get("linked_rom") != request["reference_rom"]
            or receipt.get("section_slot") != section
            or Path(receipt["selected"]["bundle"]).resolve() != bundle
            or receipt["selected"].get("rom") != request["reference_rom"]
            or receipt["selected"].get("symbols") != receipt["final_symbols"]
            or receipt["selected"].get("offset") != section["offset"]
            or Path(built["bundle"]).resolve() != bundle or built.get("rom") != request["reference_rom"]
            or built.get("symbols") != receipt["final_symbols"] or built.get("offset") != section["offset"]
            or receipt.get("fallback") is not False
            or _identity(reference_map.read_text()) != receipt["final_symbols"]):
        raise ValueError("experiment reference receipt differs from the linked offer")
    proposal = request["proposal"]
    slot = proposal["selected"]
    if slot is None or slot.get("symbol") != "jv":
        raise ValueError("experiment has no selected JV placement")
    data_slot(slot)
    if proposal["sdk_extra_argv"] != ["--data-slot", json.dumps(slot)]:
        raise ValueError("experiment selected slot differs from its argv")
    scenarios = proposal.get("scenarios", [])
    if not scenarios or any(s.get("status") != "OPTIMAL" or s.get("selected") != slot for s in scenarios):
        raise ValueError("experiment has no consistent modeled selection")
    # The reserved row must not intersect any sized symbol in the reference link.
    low, high = slot["row_base"], slot["row_base"] + 2048
    found_jv = found_end = False
    for line in reference_map.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[-1] == "__bss_end":
            found_end = (int(fields[0], 16) & 0xffffffff) <= low
        if len(fields) != 4:
            continue
        try:
            address, size = int(fields[0], 16) & 0xffffffff, int(fields[1], 16)
        except ValueError:
            continue
        if fields[-1] == "jv":
            found_jv = size == slot["capacity"]
        if size and address < high and low < address + size:
            raise ValueError("experiment row overlaps a reference linked symbol")
    if not found_jv or not found_end:
        raise ValueError("experiment row or JV capacity differs from reference link")
    return bundle, section, proposal
