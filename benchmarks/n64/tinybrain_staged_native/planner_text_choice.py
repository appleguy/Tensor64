"""Bind an optional text-placement experiment after all schedule transformations."""
from collections import Counter
import json
from pathlib import Path
import sys

from codesign.tick_e2e.issue_choice import choose_kernel_schedule
import plan_measurements as measured
from whole_v6 import save


def _read(path):
    return json.loads(path.read_text())


def _rank(candidates, incumbent):
    """Schedule witnesses are inclusive. Bill their makespans exactly once."""
    pairs = {(str(key), "replay"): dict(kernel_ticks=0, sd_ticks=0, pi_ticks=0,
                                       other_ticks=row["ticks"])
             for key, row in candidates.items()}
    selected, _ = choose_kernel_schedule(pairs, (str(incumbent), "replay"))
    return next(key for key in candidates if str(key) == selected[0])


def _workload(doc, root):
    if "workload" in doc:
        from planner_build import workload_info
        actual = workload_info(root/doc["workload"])
    else:
        from router_choice_v6 import default_workload
        w = default_workload()
        actual = dict(name=w.name, position=len(w.prompt), cap=w.cap,
                      prompt_id=measured._identity(w.prompt))
    if doc.get("workload_info", actual) != actual:
        raise ValueError("text workload differs from reader")
    return actual


def _identity(bundle, files):
    """Compare executable inputs, not search diagnostics or price file locations.

    The captured bundle's *full* identity (including diagnostics) is separately
    verified by whole_token_v6.project. The driver verifies the final ROM and NM.
    """
    from joint_queue_v8 import envelope
    doc = _read(bundle)
    if {k:(bundle.parent/p).resolve() for k,p in doc.pop("inputs").items()} != files:
        raise ValueError("bundle differs from final reader inputs")
    doc["workload_info"] = _workload(doc, bundle.parent)
    doc.pop("reference_rom", None)
    data = {k: p.read_text() if k=="placement-policy" else _read(p)
            for k,p in files.items() if k!="text-placement"}
    mixed = data["mixed-issue-plan"]
    nm = (files["mixed-issue-plan"].parent/mixed.pop("linked")).read_text()
    # These three functions are moved by the exec-down-v1 linker. Preserve
    # sizes, kinds, multiplicity and every other symbol including the grants.
    symbols = Counter(tuple(t[1:] if len(t)==4 and t[3] in
                          ("exec_down","norm","jv_fetch_down") else t)
                      for line in nm.splitlines() if (t:=line.split()))
    data["token-waves"].pop("audit", None)
    for key in ("scope","rebound_from"):
        data["imem-plan"].pop(key, None)
    choices = data["kernel-choices"]
    parent = files["kernel-choices"].parent
    choices["queue_envelope"] = envelope(data["whole-schedule"],
                                         _read(parent/choices["queue_envelope"]))
    choices["router_confidence"] = (parent/choices["router_confidence"]).read_text()
    for key in ("basis","router_prices","v_evidence","v_prices","ap_prices"):
        choices.pop(key, None)
    return doc, data, symbols


def _candidate(config, bundle, offset, expected):
    from joint_kernel_choices import text_placement
    from whole_token_v6 import project
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"tinybrain_packed_kernels"))
    try:
        import swiglu_slot
    finally:
        sys.path.pop(0)
    doc = _read(bundle)
    files = {k:(bundle.parent/p).resolve() for k,p in doc["inputs"].items()}
    if text_placement(files["text-placement"])["offset"] != offset:
        raise ValueError("wrong measured text offset")
    if _identity(bundle, files) != expected:
        raise ValueError("text replay differs from final workload, schedule or layout")
    path = files["mixed-issue-plan"]
    nm = (path.parent/_read(path)["linked"]).read_text()
    swiglu_slot.verify(nm, offset=offset)
    token = project(config, bundle)
    return dict(rom=doc["reference_rom"], symbols=measured._identity(nm),
                ticks=token.verify(token.witness))


def _replay(path, offsets, expected):
    table = _read(path)
    if table["schema"] != "exec-down-replay-v1":
        raise ValueError("unsupported text replay table")
    config = path.parent/table["replay_input"]
    spec = _read(config)
    service = _read(config.parent/spec["activation_services"])
    if service["workload"] != expected[0]["workload_info"]:
        raise ValueError("text activation workload mismatch")
    offers = {}
    for item in table["candidates"]:
        offset = item["offset"]
        if type(offset) is not int or offset in offers:
            raise ValueError("invalid or duplicate text candidate")
        offers[offset] = path.parent/item["bundle"]
    if set(offers) != set(offsets):
        raise ValueError("incomplete or mismatched text comparison")
    rows = {n:_candidate(config, offers[n], n, expected) for n in offsets}
    if {r["rom"] for r in rows.values()} != {service["reference_rom"],service["candidate_rom"]}:
        raise ValueError("text pair differs from measured ROMs")
    return rows


def bind_text_placement(*, files, options, out, audit, bundle):
    """Late priced-bundle hook. Never replace forced controls or implicit defaults."""
    offer = options.get("text_placement")
    if not offer or not offer.get("prices") or len(offer["allowed_offsets"])==1:
        return
    from joint_kernel_choices import text_placement
    offsets = offer["allowed_offsets"]
    incumbent = offer.get("incumbent_offset",0)
    initial = text_placement(files["text-placement"])
    if initial["offset"] != incumbent or initial["priced"] or incumbent not in offsets:
        raise ValueError("missing legal unpriced text incumbent")
    try:
        expected = _identity(bundle, {k:p.resolve() for k,p in files.items()})
        rows = _replay(Path(offer["prices"]), offsets, expected)
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        rows = {}
        selected = dict(initial, reason=f"unpriced text replay ({exc}), retained incumbent")
    else:
        choice = _rank(rows, incumbent)
        reason = ("lower verified makespan" if choice!=incumbent else
                  "incumbent wins or ties verified replay")
        selected = dict(initial, **rows[choice], offset=choice, incumbent_offset=incumbent,
                        priced=True, reason=reason)
    target = out/"bound-text-placement.json"
    save(target, selected)
    files["text-placement"] = target
    audit["text_placement"] = dict(selected, allowed_offsets=offsets, incumbent_offset=incumbent,
                                   rows=rows, basis="fixed whole-token replay, matched OP6 aggregate "
                                   "prorated over activation cuts" if rows else None)
