"""Optional modeled BSS exploration over already linked ordinary offers."""
import json
from pathlib import Path

from plan_measurements import _identity


def explore(manifest, base, request, *, read, workload, bind=None):
    """Bind supplied evidence to this finish's workload and actual offer bundle."""
    if manifest is None:
        raise ValueError("BSS exploration requires the current offer manifest")
    manifest, base = Path(manifest).resolve(), Path(base).resolve()
    bundle = Path(request["bundle"]).resolve()
    doc = read(manifest)
    if not any((manifest.parent / row["bundle"]).resolve() == bundle
               and row.get("text_placement") == request.get("section_slot")
               for row in doc["programs"]):
        raise ValueError("BSS bundle and section placement are not a current linked offer")
    original, selected = workload(base), workload(bundle)
    if original != selected:
        raise ValueError("BSS offer differs from the full ordinary workload")
    seal = _identity(dict(name=original.name, prompt=list(original.prompt), cap=original.cap))
    if request["workload_identity"] != seal:
        raise ValueError("BSS workload identity differs from current workload")
    action = _identity(read(bundle))
    if request["action"] != action:
        raise ValueError("BSS action identity differs from current offer")
    if bind is None:
        from bss_linked_selection import bind
    options = dict(workload=request["workload"], bundle=bundle, action=action,
                   section_slot=request.get("section_slot"), baseline=request.get("baseline"),
                   replay=request.get("replay"), explore=True)
    if request.get("rom_digest") is not None:
        options["rom_digest"] = request["rom_digest"]
    result = bind(request["slot"], request["rows"], **options)
    selected, destination, argv = result["selected"], result["destination"], result["sdk_extra_argv"]
    if selected is None:
        if destination is not None or argv:
            raise ValueError("BSS selection has an inconsistent empty destination")
    elif (not destination or destination["slot"] != selected
          or destination["address"] != selected["row_base"] + selected["offset"]
          or not destination.get("rom") or not destination.get("rom_pin")
          or len(argv) != 2 or argv[0] != "--data-slot" or json.loads(argv[1]) != selected):
        raise ValueError("BSS selected slot, argv and linked destination disagree")
    return dict(classification="modeled exploration; not a deployment selection", **result)
