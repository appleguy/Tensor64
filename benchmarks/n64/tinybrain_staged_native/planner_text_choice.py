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


def _rank_section(slot, rows, incumbent, *, price=None, first=0, holes=()):
    """Compare disjoint exposed Count for an admitted section × dense schedule.

    The pricing adapter owns exact context matching. A whole-phase price is
    inclusive and occupies only other_ticks. Overlap counts are diagnostics.
    """
    from codesign.tick_e2e.section_slot_rank import legal_offsets
    from whole_run_link import section_slot
    offsets = legal_offsets(slot, first=first, holes=holes)
    section_slot(dict(slot, legal_offsets=list(offsets)))
    base = str(slot["offset"]), str(incumbent)
    offers, evidence = {}, {}
    for offset in offsets:
        for i, row in enumerate(rows):
            key = str(offset), str(i)
            offer = (price(offset, row) if price else None) or {}
            if offer.get("basis") == "whole_phase" and any(
                    offer.get(k) for k in ("kernel_ticks", "sd_ticks", "pi_ticks")):
                raise ValueError("inclusive phase price already covers these services")
            offers[key] = offer
            evidence[key] = dict(offset=offset, row=i, basis=offer.get("basis"),
                                 diagnostic=offer.get("diagnostic"))
    selected, costs = choose_kernel_schedule(offers, base)
    if costs[base]["total_ticks"] is None:
        reason = "unpriced incumbent retained"
    elif selected == base:
        reason = "no strictly lower comparable exposed Count"
    else:
        reason = "lower exposed Count on the same admitted workload"
    for key, cost in costs.items():
        if cost["total_ticks"] is None:
            evidence[key]["unpriced"] = offers[key].get("reason", "no matched whole-run price")
    chosen = dict(slot, legal_offsets=list(offsets), offset=int(selected[0]))
    return chosen, int(selected[1]), dict(
        reason=reason, incumbent=dict(offset=int(base[0]), row=incumbent),
        cells=[dict(evidence[k], **v) for k,v in costs.items()])


def _warm_candidate(dense, row, position, description, source, attention):
    """Replay only a landing translation or a serialization of existing issues."""
    import joint_precision_v8 as precision
    import joint_token_v8 as token
    from decision_evidence import verify_selection
    layout = row["windows"]
    if len(layout) != 2 or layout[0] != dense["layout"][0]:
        raise ValueError("section replay cannot move the primary or resize the landing set")
    template = dict(position, candidate=row["label"],
                    homes=dict(position["homes"], hp_second=layout[1]))
    waves, templates = [], {}
    for wave, early in zip(dense["waves"], row["issues"], strict=True):
        actions = wave["actions"]
        if not early:
            actions = sorted(actions, key=lambda a:a[0])
        role = wave["role"]
        key = "actions" if role=="head" else role+"_actions"
        if templates.setdefault(key, actions) != actions:
            raise ValueError("nonuniform actions require a distinct precision template")
        waves.append(dict(wave, actions=actions))
    template.update(templates)
    plan = precision.bind_plan(template, source, attention, image=description["image"])
    candidate = dict(dense, waves=waves, layout=layout)
    token.bind(candidate, description, plan, source, attention)
    verify_selection(layout, row, waves)
    return candidate, template


def _bind_warm(policy, whole, mixed, dense, row):
    """Translate every secondary RAM reference, preserving native and expert order."""
    before, after = mixed["layout"][1][0], dense["layout"][1][0]
    whole["layout"] = mixed["layout"] = dense["layout"]
    selection = policy["selection"]
    old = selection["rows"][selection["index"]]
    issues = list(old["issues"])
    waves = iter(zip(dense["waves"], row["issues"], strict=True))
    for i, group in enumerate(policy["groups"]):
        for request in group["requests"]:
            if request["ram"] == before:
                request["ram"] = after
        if group["kind"] == "dense":
            wave, issues[i] = next(waves)
            group["actions"] = wave["actions"]
            group["ticks"] = None
            # A fixed control has no per-wave timed witness of its own.
            for field in ("start", "end", "after"):
                wave.pop(field, None)
    whole["groups"] = policy["bootstrap"] + [g for g in policy["groups"] if g["kind"]!="dense"]
    fixed = {k:old[k] for k in ("label","packing","slots")}
    fixed.update(early=any(issues), issues=issues, windows=dense["layout"],
                 wall=None, metrics=None, delta=None)
    policy["selection"] = dict(rows=[fixed], index=0, status="REPLAY")
    replay = {k:row[k] for k in ("label","program","windows","issues")}
    replay.update(early=any(row["issues"]), wall=None, metrics=None, delta=None)
    dense["audit"] = dict(rows=[replay], index=0, status="REPLAY")


def _control_docs(paths, candidate, row, *, changed):
    """A different text address invalidates old clocks even with identical PI order."""
    if not changed:
        return {}
    dense, plan = candidate
    policy, whole, mixed = (_read(paths[k]) for k in
                            ("placement","whole-schedule","mixed-issue-plan"))
    _bind_warm(policy, whole, mixed, dense, row)
    return {"placement":policy, "whole-schedule":whole, "mixed-issue-plan":mixed,
            "precision-plan":plan, "token-waves":dense}


def _check_section_inputs(paths, recorded, incumbent, index, offset, changes):
    """Accept the immutable donor or one complete regeneration, never a mixture."""
    if index == incumbent and recorded == paths:
        return
    override = changes(index, offset)
    if not override or set(recorded)!=set(paths):
        raise ValueError("measured program differs from admitted candidate")
    for key, source in paths.items():
        if key in override:
            if recorded[key] == source or _read(recorded[key]) != override[key]:
                raise ValueError("different regenerated section input: "+key)
        elif recorded[key] != source:
            raise ValueError("changed fixed section input: "+key)


def _section_prices(manifest, bundle, slot, rows, paths, changes, incumbent):
    """Join only measured whole-run programs identical to the emitted inputs."""
    import joint_precision_v8 as precision
    from whole_run_link import verify_slot
    table = _read(manifest)
    if table.get("schema") != "whole-run-v1":
        raise ValueError("expected measured whole-run manifest")
    common, _, symbols = measured.linked_bundle_identity(bundle)
    common.pop("schedule")
    if common != table["context"]:
        raise ValueError("different workload")
    root = manifest.parent
    score = _read(root/table["score"])
    _, checked = measured.select_linked_bundle(manifest, objective="answer")
    if not checked["clocks"]:
        raise ValueError(checked["reason"])
    prices = {}
    for item in table["programs"]:
        offset = item["text_placement"]["offset"]
        if item["text_placement"] != dict(slot, offset=offset) or item["symbols"] != symbols:
            raise ValueError("different section recipe or sizing map")
        nm = (root/item["final_map"]).read_text()
        linked = verify_slot(nm, item["text_placement"])
        actual = root/item["bundle"]
        recorded = {k:(actual.parent/v).resolve() for k,v in _read(actual)["inputs"].items()}
        i = item["dense_index"]
        if type(i) != int or not 0 <= i < len(rows):
            raise ValueError("unoffered measured dense row")
        _check_section_inputs(paths, recorded, incumbent, i, offset, changes)
        arm = score["arms"][item["arm"]]
        homes = _read(recorded["precision-plan"])["homes"]
        location = arm["linked"]
        if (location["slot_offset"] != offset or
                location["landing_offset"] != homes[precision.LANDING][0]-homes[precision.ARENA][0]
                or location["early_windows"] != sum(rows[i]["issues"])
                or list(precision.symbols(nm)[precision.LANDING]) != rows[i]["windows"][1]
                or location["symbols"][precision.LANDING] != rows[i]["windows"][1][0]
                or location["symbols"][slot["section"][6:]] != int(linked["linked"][0],16)):
            raise ValueError("different measured section, landing or issue order")
        price = arm["price"]
        parts = [price[k] for k in ("kernel_ticks","sd_ticks","pi_ticks","other_ticks")]
        if any(type(t)!=int or t<0 for t in parts):
            raise ValueError("invalid service interval in measured cell")
        total = sum(parts)
        if (offset,i) in prices or total != checked["clocks"][item["variant"]]["handback_count"]:
            raise ValueError("duplicate cell or services differ from through-handback Count")
        prices[offset,i] = dict(price, basis="physical through-handback partition",
                                diagnostic=dict(rom=item["rom"], variant=item["variant"],
                                                final_symbols=item["final_symbols"]))
    return (lambda offset,row: prices.get((offset,rows.index(row)))), checked


def _measured_replay(manifest, checked, selected, audit):
    """Only the measured entry checks the final ROM and NM and relinks on drift."""
    def identity(offset, row):
        cell, = (c for c in audit["cells"] if c["offset"]==offset and c["row"]==row)
        return cell["diagnostic"] or {}

    original = identity(**audit["incumbent"])
    chosen = identity(selected["offset"],audit["selected"])
    for evidence, recipe in ((original,checked["fallback"]), (chosen,checked)):
        if ((evidence.get("rom"),evidence.get("final_symbols")) !=
                (recipe["measured_reference"],recipe["final_symbols"])):
            raise ValueError("measured driver and Tick disagree on ROM or final symbols")
    if chosen["variant"] != checked["variant"] or selected != checked["text_placement"]:
        raise ValueError("measured driver and Tick disagree on section selection")
    return dict(driver_args=["--measured-bundles",str(manifest.resolve()),"--objective","answer"],
                **chosen)


def _rdram_contacts(geometry, candidates, rows, scout, cells):
    """Count address intersections only. Neither a cache miss nor a delay is implied."""
    from codesign.tick_e2e import joint_precision as jp
    g = jp.Geometry(**geometry)

    def footprint(base, size):
        # Only bank/page indices from split are consumed. No time interval.
        return [(b,p) for *_,b,p in jp.split(g, jp.Access(0,0,"PI",base,size))]

    by_row = []
    for (doc,_), row in zip(candidates,rows,strict=True):
        counts = Counter()
        for wave in doc["waves"]:
            for i,op,_,ram in wave["actions"]:
                if op == "PI_ISSUE":
                    counts.update(footprint(doc["layout"][ram][0],wave["packets"][i]["bytes"]))
        by_row.append(dict(pi_page_contacts=sum(counts.values()), distinct_pages=len(counts),
                           banks=sorted({b for b,p in counts}), service_ticks=None,
                           source_conflicts={k:v for k,v in row["metrics"].items()
                                             if k.endswith("_conflict") or k=="row_change"}))
    base = int(scout["slot"][0],16)
    lo,hi = (int(addr,16) for addr in scout["linked"])
    for cell in cells:
        pages = footprint(base+cell["offset"],hi-lo)
        cell["rdram"] = dict(by_row[cell["row"]],text_bank_pages=pages)


def section_exploration(audit, *, held_out=()):
    """Suggest unmeasured controls from static shared indices, without pricing them.

    held_out contains (dense row index, section offset) pairs. A shared index
    says nothing about dynamic reachability, misses or elapsed time.
    """
    excluded = {(row,offset) for row,offset in held_out}
    fields = ("loop", "call_return", "body")
    suggestions, deferred, controls = [], [], []
    for cell in audit["cells"]:
        row, offset = cell["row"], cell["offset"]
        if cell["total_ticks"] is not None:
            continue
        if (row,offset) in excluded:
            controls.append((row,offset))
            continue
        indices = cell.get("static_indices") or {}
        if any(not isinstance(indices.get(k), (tuple,list)) or
               any(type(n)!=int or n<0 for n in indices[k]) for k in fields):
            deferred.append((row,offset))
            continue
        counts = {k:len(set(indices[k])) for k in fields}
        suggestions.append(dict(row=row,offset=offset,contacts=counts))
    suggestions.sort(key=lambda s: (*(s["contacts"][k] for k in fields),s["offset"],s["row"]))
    return dict(basis="static shared index counts only, no reachability or timing estimate",
                order=[*fields,"offset","row"],suggestions=suggestions,
                held_out=sorted(controls),missing_contacts=sorted(deferred))


def bind_section_slot(bundle, slot, out, *, first=0, holes=(), force_row=None,
                      manifest=None, contacts=None, rdram=None, explore=False, held_out=()):
    """Lower a solved bundle. Return (manifest, None, audit) for priced choices.

    Unpriced controls return (bundle, section_slot, audit). force_row pairs
    the declared slot offset with a control. All arms require a final SDK link.
    """
    from decision_evidence import verify_selection, winner
    import joint_precision_v8 as precision
    from planner_build import options
    from rebind_link import _emit
    from whole_run_link import verify_slot
    options(bundle)
    doc = _read(bundle)
    paths = {k:(bundle.parent/p).resolve() for k,p in doc["inputs"].items()}
    if "text-placement" in paths:
        raise ValueError("existing text placement is incompatible with a section slot")
    dense, position, mixed, description = (
        _read(paths[k]) for k in ("token-waves", "precision-plan", "mixed-issue-plan",
                                   "model-description"))
    rows, incumbent = dense["audit"]["rows"], dense["audit"]["index"]
    verify_selection(dense["layout"], winner(dense["audit"]), dense["waves"])
    nm = (paths["mixed-issue-plan"].parent/mixed["linked"]).read_text()
    source, attention = (Path(__file__).with_name(name).read_text()
                         for name in ("joint_actions.inc", "attention_actions.inc"))
    original = precision.bind_plan(position, source, attention, image=description["image"])
    precision.verify_link(nm, original)
    bounds = {line.split()[-1]:int(line.split()[0],16) for line in nm.splitlines()
              if line.endswith((" __t64_slot_lo"," __t64_section_lo"))}
    scout = bounds["__t64_section_lo"]-bounds["__t64_slot_lo"]
    geometry = verify_slot(nm, dict(slot, offset=scout,
                                    legal_offsets=[scout]))
    candidates = [_warm_candidate(dense, r, position, description, source, attention)
                  for r in rows]
    def changes(i, offset):
        return _control_docs(paths, candidates[i], rows[i], changed=i!=incumbent or offset!=scout)

    price = None
    if manifest is not None:
        if force_row is not None:
            raise ValueError("measured replay cannot force a control")
        try:
            price, checked = _section_prices(manifest, bundle, slot, rows, paths, changes, incumbent)
        except (KeyError, TypeError, ValueError, OSError, IndexError) as exc:
            reason = "incompatible measured replay: " + str(exc)
            price = lambda offset,row: dict(reason=reason)
    selected, index, audit = _rank_section(slot, rows, incumbent, price=price,
                                           first=first, holes=holes)
    if force_row is not None:
        if price or type(force_row)!=int or not 0<=force_row<len(rows):
            raise ValueError("expected an unpriced admitted control index")
        index = force_row
        audit["reason"] = "forced unpriced SDK control"
    out.mkdir(parents=True, exist_ok=True)
    if contacts is not None:
        for cell in audit["cells"]:
            cell["static_indices"] = contacts.get(hex(cell["offset"]))
    if rdram is not None:
        _rdram_contacts(rdram, candidates, rows, geometry, audit["cells"])
        audit["rdram_geometry"] = rdram
        audit["rdram_basis"] = "static text span and PI destinations, source conflicts reference only"
    audit.update(source=str(bundle.resolve()), scout=geometry, selected=index,
                 address=int(geometry["slot"][0],16)+selected["offset"],
                 rows=[dict(label=r["label"], windows=r["windows"], issues=r["issues"])
                       for r in rows], section=selected)
    if explore:
        audit["exploration"] = section_exploration(audit,held_out=held_out)
    if manifest is not None and any(c["total_ticks"] is not None for c in audit["cells"]):
        audit["replay"] = _measured_replay(manifest, checked, selected, audit)
        audit["wave_clocks"] = "immutable reference only"
        save(out/"audit.json",audit)
        return manifest, None, audit
    replay = changes(index, selected["offset"])
    audit["wave_clocks"] = "unpriced" if replay else "input reference only"
    for name, data in replay.items():
        paths[name] = out/(name+".json")
        save(paths[name],data)
    target = _emit(bundle, doc, paths, out)
    save(out/"section-slot.json",selected)
    save(out/"audit.json",audit)
    return target, out/"section-slot.json", audit


def _explore_cli(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Order unmeasured section cells without changing the selected program.")
    parser.add_argument("--explore", required=True, type=Path, metavar="AUDIT")
    parser.add_argument("--hold-offset", action="append", type=lambda n:int(n,0), default=[])
    parser.add_argument("--hold-cell", action="append", type=lambda n:int(n,0), default=[],
                        nargs=2, metavar=("ROW","OFFSET"))
    args = parser.parse_args(argv)
    audit = _read(args.explore)
    exclusions = [(c["row"],c["offset"]) for c in audit["cells"]
                  if c["offset"] in args.hold_offset]
    return section_exploration(audit, held_out=exclusions + args.hold_cell)


if __name__ == "__main__":
    print(json.dumps(_explore_cli(), indent=2))
