"""Use measured comparisons for the same build context. Re-solve on drift."""
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys


def _identity(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return subprocess.check_output(["zhash", "-"], text=True, input=encoded).split()[0]


KERNEL_REFERENCE_FIELDS = ("router_prices", "router_confidence", "ap_prices", "queue_envelope",
                           "v_prices", "v_evidence")
BINDING_TIMED_FIELDS = ("routes", "native", "physical", "service", "attention", "ring", "description")


def _reference_contents(document, fields, root):
    """Bind declared input references by contents, using their reader's base."""
    out = dict(document)
    for key in fields:
        if isinstance(out.get(key), str):
            val = (root / out[key]).read_text()
            value = val if key == "router_confidence" else json.loads(val)
            if key == "router_prices":
                value.pop("source", None)
            out[key] = dict(contents=value)
    return out


def _selected_dense(waves):
    audit = waves["audit"]
    index = audit["index"]
    if type(index) is not int or not 0 <= index < len(audit["rows"]):
        raise ValueError("invalid selected dense row")
    return audit["rows"][index]


def exported_plan(files, *, portable=False, rebind=False, final_nm=None):
    """Include every input. Only the path to a separately bound symbol map is local."""
    data = {}
    for name, path in files.items():
        text = Path(path).read_text()
        if name == "placement-policy":
            data[name] = text
        else:
            data[name] = json.loads(text)
            if name == "mixed-issue-plan":
                data[name].pop("linked", None)
            if rebind and name == "imem-plan":
                # The actual sizing map comes from mixed-issue-plan.linked.
                # Its identity and IMEM backing/visits are checked separately.
                data[name].pop("linked", None)
            if rebind and name == "token-waves":
                selected = _selected_dense(data[name])
                data[name]["audit"] = {k: selected[k] for k in ("windows", "issues", "early", "program")}
            if portable and name == "kernel-choices":
                data[name] = _reference_contents(data[name], KERNEL_REFERENCE_FIELDS, Path(path).parent)
                # The router source label is reported but is not used for pricing or lowering.
                data[name].get("basis", {}).get("router", {}).get("prices", {}).pop("source", None)
    if final_nm is not None:
        _normalize_final_actions(data, final_nm)
    return _identity(data)


def _normalize_final_actions(data, final_nm):
    """Retain emitted actions and independently check final linked placement."""
    data["imem-plan"].pop("scope", None)
    data["imem-plan"].pop("rebound_from", None)
    data["token-waves"].pop("cart_selection", None)
    choices = data.get("kernel-choices")
    if choices is None:
        return
    queue = choices.get("queue_envelope")
    if queue:
        from joint_queue_v8 import envelope
        choices["queue_envelope"] = envelope(data["whole-schedule"], queue["contents"])
    plan = choices.get("ap")
    if plan and plan["applicable"]:
        packed = Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"
        if str(packed) not in sys.path:
            sys.path.insert(0, str(packed))
        from activation_plan import rebind as rebind_ap
        inputs = ("split-schedule", "cold-schedule", "token-waves", "imem-plan", "model-description")
        prices = choices.get("ap_prices")
        checked = rebind_ap(plan, *(data[k] for k in inputs), final_nm,
                            prices["contents"] if prices else None,
                            prompt=plan["prompt"], steps=plan["steps"])
        plan["footprint"] = checked["footprint"]
    # Pricing and proposal evidence has already been lowered into the bound
    # kernels, visits, actions and reservations included in this identity.
    for key in ("ap_prices", "v_prices", "v_evidence"):
        choices.pop(key, None)
    choices.get("basis", {}).pop("value", None)


def select(table, *, context, forced):
    """Compare decode including STOP, then time to the first prediction."""
    if forced or table["context"] != context:
        return None
    rows = table["programs"]
    if not rows:
        return None
    for row in rows:
        validate_timing(row)
        if not re.fullmatch("[0-9a-f]{64}", row["plan"]):
            raise ValueError("invalid measurement identity")
        if row["ring_issue"] not in ("serial", "lookahead") or row["q4s_backing"] not in ("q", "qi"):
            raise ValueError("unsupported measured program")
    if len({row["plan"] for row in rows}) != len(rows):
        raise ValueError("duplicate measured program")
    return min(rows, key=rank)


def rank(row):
    return Fraction(row["decode_ticks"], row["decisions"]), row["first_ticks"], row["total_ticks"]


def variant_proposal(table, context, variants, *, objective="decode"):
    """Rank matched implementations without transferring elapsed time or addresses."""
    if not table or table["context"] != context:
        return None
    rows = table["programs"]
    if (len(rows) != len(variants) or {r["variant"] for r in rows} != set(variants)
            or len({r["rom"] for r in rows}) != len(rows)
            or len({r["decisions"] for r in rows}) != 1):
        raise ValueError("expected one matched reference per implementation")
    for row in rows:
        validate_timing(row)
    if objective == "answer":
        return min(rows, key=lambda row: (row["total_ticks"], rank(row)))["variant"]
    if objective != "decode":
        raise ValueError("expected answer or decode objective")
    return min(rows, key=rank)["variant"]


def validate_timing(row):
    if not re.fullmatch("[0-9a-f]{64}", row["rom"]):
        raise ValueError("invalid measurement identity")
    if any(type(row[k]) is not int or row[k] <= 0 for k in
           ("decode_ticks", "decisions", "first_ticks", "total_ticks")):
        raise ValueError("invalid elapsed time")
    if row["total_ticks"] < row["first_ticks"] + row["decode_ticks"]:
        raise ValueError("overlapping timing brackets")


def choose_link(links, tables, options, *, observed, split_cache):
    """Select a measured starting geometry. Every candidate keeps its own symbol map."""
    ranked = []
    for link in links:
        key = context(link, options, observed, split_cache)
        menu = compatible(tables, key)
        menu["programs"] = [row for row in menu["programs"] if all(
            options.get(k, "auto") in ("auto", row[k]) for k in ("ring_issue", "q4s_backing"))]
        winner = select(menu, context=key, forced=False)
        if winner:
            ranked.append((rank(winner), link))
    return min(ranked, key=lambda item: item[0])[1] if ranked else links[0]


def head_proposal(tables, context, reference):
    """Choose a scout implementation. No address or timing crosses links."""
    expected = dict(context, sd_profile=reference["sd_profile"])
    candidates = [reference]
    for table in tables:
        target = table["context"]
        if target != dict(expected, symbols=target.get("symbols")):
            continue
        for row in table["programs"]:
            if row.get("paired_rom") != reference["rom"]:
                continue
            if any(row[k] != reference[k] for k in ("decisions", "ring_issue", "q4s_backing")):
                continue
            if row.get("head_strip") not in ("stock", "scheduled"):
                raise ValueError("unknown paired head implementation")
            candidates.append(row)
    winner = select(dict(context=context, programs=candidates), context=context, forced=False)
    return winner.get("head_strip", "stock")


def linked_status(expected, actual):
    """Record exact image reproduction separately from a matching plan."""
    return dict(measured_reference=expected, linked_rom=actual, reproduced=actual == expected,
                measurement_status="matched" if actual == expected else "stale",
                timing_applicable=actual == expected,
                timing_scope="reference workload on the measured hardware and gateware only")


def context(link, options, observed, split_cache):
    return dict(symbols=_identity(Path(link).read_text()), position=options["position"],
                observed=observed, split_cache=split_cache,
                sd_profile=options.get("sd_profile", "ordinary"))


def linked_bundle_identity(bundle, *, reference=None, portable=False, binding_roots=None):
    """Return the common context, full plan identity and linked symbol identity."""
    shared, plan, symbols, _ = _linked_bundle_details(bundle, reference=reference,
                                                      portable=portable, binding_roots=binding_roots)
    return shared, plan, symbols


def _linked_bundle_details(bundle, *, reference=None, portable=False, binding_roots=None,
                           rebind=False, final_nm=None):
    document = json.loads(bundle.read_text())
    if reference is not None and document.get("reference_rom", reference) != reference:
        raise ValueError("measured reference ROM differs from the linked bundle")
    files = {key: (bundle.parent / path).resolve() for key, path in document["inputs"].items()}
    model = json.loads(files["model-description"].read_text())
    decision = json.loads(files["mixed-issue-plan"].read_text())
    link = (files["mixed-issue-plan"].parent / decision["linked"]).resolve()
    from joint_imem_v8 import load, verify_symbols
    binding = load(files["imem-plan"], model)
    backings = verify_symbols(link.read_text(), binding.strip_backing, binding.q4s_backing)
    if binding.link is None or {key: tuple(span) for key, span in binding.link.items()} != backings:
        raise ValueError("measured bundle requires matching linked IMEM backings")
    session = json.loads(files["session-plan"].read_text())["selected"]
    workload = document.get("workload_info") or {}
    shared = context(link, dict(position=workload.get("position"),
                               sd_profile=session.get("sd_receive", "ordinary")),
                     document.get("observe", False), False)
    symbols = shared.pop("symbols")
    metadata = {key: value for key, value in document.items() if key not in ("inputs", "reference_rom")}
    for key in ("workload", "binding"):
        if key in metadata:
            source = bundle.parent / metadata[key]
            metadata[key] = json.loads(source.read_text())
            if key == "binding" and rebind:
                # Raw producer observation inputs can change representation. Keep
                # physical geometry, grants and every emitted plan below.
                for field in ("routes", "native", "physical", "service", "attention", "ring", "scope"):
                    metadata[key].pop(field, None)
            if key == "binding" and portable:
                roots = binding_roots or {}
                value = _reference_contents(metadata[key], BINDING_TIMED_FIELDS, roots.get("timed", source.parent))
                value = _reference_contents(value, ("placement",), roots.get("lane", source.parent))
                metadata[key] = _reference_contents(value, ("read_only_reservation",), source.parent)
    shared.update(schedule=exported_plan({key: path for key, path in files.items() if key != "imem-plan"},
                                         portable=portable, rebind=rebind),
                  bundle_metadata=_identity(metadata))
    return shared, exported_plan(files, portable=portable, rebind=rebind, final_nm=final_nm), symbols, binding


def select_linked_bundle(table_path, *, objective):
    """Select a measured reference bundle without applying its timing to a build."""
    table = json.loads(table_path.read_text())
    if table.get("schema") == "whole-run-v1":
        if objective != "answer":
            raise ValueError("whole-run-v1 requires --objective answer")
        return _whole_run(table, table_path.parent)
    rows = table["programs"]
    variants = {row["variant"] for row in rows}
    if len(variants) < 2 or len(variants) != len(rows):
        raise ValueError("expected multiple distinct measured bundle variants")
    if len({row["plan"] for row in rows}) != len(rows):
        raise ValueError("expected a distinct measured plan for each variant")
    bundles = {}
    bindings = []
    for row in rows:
        bundle = (table_path.parent / row["bundle"]).resolve()
        shared, plan, symbols, binding = _linked_bundle_details(bundle, reference=row["rom"])
        if shared != table["context"]:
            raise ValueError("measured bundle workload or common schedule changed")
        if (plan, symbols) != (row["plan"], row["symbols"]):
            raise ValueError("measured bundle plan or link changed")
        bundles[row["variant"]] = (bundle, row["rom"])
        bindings.append(binding)
    choice = variant_proposal(table, shared, variants, objective=objective)
    bundle, rom = bundles[choice]
    result = dict(variant=choice, objective=objective, measured_reference=rom,
                  timing_scope="reference only")
    if (shared["observed"] and {binding.pages[7] for binding in bindings} == {"q6", "strip"}
            and all(binding.q4s_backing == "qw" and binding.strip_backing == "scheduled"
                    for binding in bindings)):
        result["guest_mode"] = "q6-down-pair"
    return bundle, result


def _executable(root, row, **identity_options):
    """Keep the producer's sizing map distinct from the final SDK map."""
    from whole_run_link import recipe_flags
    bundle = (root / row["bundle"]).resolve()
    common, plan, symbols, binding = _linked_bundle_details(bundle, reference=row["rom"], **identity_options)
    mode = row["guest_mode"]
    if (not common["observed"] or not re.fullmatch("[a-f0-9]{64}", row["rom"])
            or mode not in (None, "q6-down-pair")
            or (binding.pages[7] == "strip" and mode != "q6-down-pair")):
        raise ValueError("incompatible observed guest mode")
    # Different implementations can move every address. Each exact schedule
    # is already covered by its full plan identity.
    common.pop("schedule")
    final = _identity((root / row["final_map"]).read_text())
    if (plan, symbols, final) != (row["plan"], row["symbols"], row["final_symbols"]):
        raise ValueError("changed plan, sizing symbols or final symbols")
    recipe = dict(bundle=str(bundle), measured_reference=row["rom"], final_symbols=final,
                  guest_mode=mode, text_placement=row["text_placement"])
    recipe_flags(recipe)
    return common, recipe


def _run_clocks(arm, rom, hz):
    """Consume Sim's through-handback score. OP6 is nested, never added."""
    capture, summary = arm["capture"], arm["summary"]
    result = capture["result"]
    ids = result["ids"]
    n = summary["steps"]
    if (capture["rom_zhash"] != rom or result["rom_zhash"] != rom
            or result["physical"] is not True or result["hz"] != hz
            or summary["idle_verified"] is not True or summary["stop"] != 1
            or ids["stop"] != 1 or type(n) is not int or n < 1 or ids["steps"] != n):
        raise ValueError("unmatched ROM, incomplete handback or missing STOP")
    phases = [p for p in arm["phase_counts"] if p["i"] > 0]
    if ([p["i"] for p in phases] != list(range(1, n+2)) or
            any(type(p[k]) is not int or p[k] <= 0 for p in phases for k in ("wall","op6"))
            or any(p["op6"] > p["wall"] for p in phases)):
        raise ValueError("incomplete phase clocks")
    total, prefill, decode = (summary[k] for k in
                             ("handback_count","prefill_count","warm_total_count"))
    if (any(type(t) is not int for t in (total, prefill, decode)) or
            total != ids["total"] or total < prefill+decode
            or prefill != phases[0]["wall"] or decode != sum(p["wall"] for p in phases[1:])):
        raise ValueError("inconsistent whole-run clocks")
    trajectory = [ids["prefill"], *(ids[f"t{i}"] for i in range(1,n+1))]
    return trajectory, dict(handback_count=total, prefill_count=prefill,
        decisions=n, decode_mean_count=decode/n, prefill_op6_count=phases[0]["op6"],
        decode_op6_mean_count=sum(p["op6"] for p in phases[1:])/n)


def _check_parity(parity, *, historical_base=False):
    keys = ("ids", "state", "waves", "media", "phase_traffic", "prefill_routes")
    if any(parity[k] is not True for k in keys):
        raise ValueError("different observed work")
    # Earlier controls did not report warm ranks. A reported mismatch always counts.
    ranks = parity["warm_ranks_and_scores"]
    if ranks is not True and not (historical_base and ranks is None):
        raise ValueError("incompatible warm routes or scores")


PORTABLE_SCORE = "whole-run-score-v1"
PORTABLE_IDENTITY = "contents-v1"
PRICE_FIELDS = ("kernel_ticks", "sd_ticks", "pi_ticks", "other_ticks")


def _recipe_binding(row):
    # The ordinary build regenerates these inputs locally. Pin their contents,
    # while allowing the bundle and final map to live at different paths.
    fields = ("variant", "rom", "plan", "symbols", "final_symbols", "guest_mode",
              "text_placement", "historical")
    return {**{key: row[key] for key in fields}, "dense_index": row.get("dense_index")}


def _price_partition(price, total):
    intervals = [price[k] for k in PRICE_FIELDS]
    if any(type(ticks) is not int or ticks < 0 for ticks in intervals) or sum(intervals) != total:
        raise ValueError("services differ from through-handback Count")


def _compact_price(result):
    """Keep measured exclusive work, exposed SD/PI and the residual disjoint."""
    kernel = sd = pi = 0
    for phase in result["phases"]:
        ops = phase["operators"]
        phase_sd, phase_pi = (phase["rail"][k] for k in ("sd", "pi"))
        for op in ops.values():
            wall, reader, sd_ticks, pi_ticks = (op[k] for k in ("wall", "reader", "sd", "pi"))
            if (any(type(t) is not int or t < 0 for t in (wall, reader, sd_ticks, pi_ticks))
                    or not sd_ticks + pi_ticks <= reader <= wall):
                raise ValueError("inconsistent nested operator clocks")
        outside = sum(op["wall"]-op["reader"] for name, op in ops.items() if name != "rest")
        if (sum(op["wall"] for op in ops.values()) != phase["ticks"]
                or sum(op["sd"] for op in ops.values()) != phase_sd
                or sum(op["pi"] for op in ops.values()) != phase_pi
                or min(outside, phase_sd, phase_pi, phase["ticks"]-outside-phase_sd-phase_pi) < 0):
            raise ValueError("inconsistent phase attribution")
        kernel += outside
        sd += phase_sd
        pi += phase_pi
    total = result["ids"]["total"]
    if sum(phase["ticks"] for phase in result["phases"]) > total:
        raise ValueError("phases exceed through-handback Count")
    price = dict(kernel_ticks=kernel, sd_ticks=sd, pi_ticks=pi,
                 other_ticks=total-kernel-sd-pi, rsp_cycles=None)
    _price_partition(price, total)
    return price


def q6h_price_binding(*, program, description, workload, linked, split, whole, epochs, live):
    """Identity under which an inclusive resident-activation calibration applies."""
    return _identity(dict(program=program, description=description,
                          prompt=workload.prompt, cap=workload.cap, linked=linked,
                          split=split, whole=whole, epochs=epochs, live=live))


def select_q6h(*, offer, program, description, workload, linked, split, whole):
    """Bind a measured complete-epoch offer to the current program and occupancy."""
    if not isinstance(offer, dict) or not {"live"} <= offer.keys() <= {"live", "price"}:
        raise ValueError("expected Q6H live DMEM ranges and optional price")
    live = offer["live"]
    if not isinstance(live, list) or any(
            not isinstance(span, list) or len(span) != 2
            or any(type(endpoint) is not int for endpoint in span)
            or not 0 <= span[0] < span[1] <= 4096 for span in live):
        raise ValueError("invalid Q6H live DMEM range")
    price = offer.get("price")
    if price is None:
        return None, dict(reason="no applicable measured Q6H price")
    fields = {"binding", "epochs", "ordinary_ticks", "resident_ticks", "activation_bytes_saved", "source"}
    if not isinstance(price, dict) or price.keys() != fields:
        raise ValueError("invalid Q6H price fields")
    epochs = price["epochs"]
    if (not isinstance(epochs, list) or not epochs
            or any(type(epoch) is not int or epoch < 0 for epoch in epochs)
            or epochs != sorted(set(epochs))
            or any(type(price[key]) is not int or price[key] < 0 for key in
                   ("ordinary_ticks", "resident_ticks", "activation_bytes_saved"))
            or min(price["ordinary_ticks"], price["resident_ticks"]) == 0
            or not isinstance(price["binding"], str) or not re.fullmatch(r"[0-9a-f]{64}", price["binding"])
            or not isinstance(price["source"], str) or not price["source"]):
        raise ValueError("invalid Q6H calibration")
    binding = q6h_price_binding(program=program, description=description, workload=workload,
                                linked=linked, split=split, whole=whole, epochs=epochs, live=live)
    if binding != price["binding"]:
        return None, dict(reason="Q6H measurement does not match this link, schedule and occupancy")
    if price["resident_ticks"] >= price["ordinary_ticks"]:
        return None, dict(reason="Q6H inclusive measured Count does not improve")
    packed = str(Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels")
    if packed not in sys.path:
        sys.path.insert(0, packed)
    from q6h_control import bind

    plan = bind(program=program, description=description, nm=linked, epochs=epochs, live=live)
    if plan is None:
        return None, dict(reason="Q6H kernel cannot retain activation through these epochs")
    return plan, dict(price, reason="measured inclusive Q6H Count for bound epochs")


def _dense_action(waves):
    dense = _selected_dense(waves)
    return {key: dense[key] for key in ("windows", "issues", "early")}


def _historical_geometry(bundle, document, final_map):
    def read(name):
        return json.loads((bundle.parent / document["inputs"][name]).read_text())

    waves = read("token-waves")
    selection = _dense_action(waves)
    arena = waves["memory"].get("read_only_arena")
    if arena != read("mixed-issue-plan")["memory"].get("read_only_arena"):
        raise ValueError("different measured read-only reservations")
    if arena is None:
        return selection, None
    low, high = arena
    names = {"tb_pk_value_parts", "tb_pk_value_pad"}
    symbols = [line.split() for line in final_map.read_text().splitlines()]
    matches = [(name, int(address, 16), int(size, 16))
               for address, size, kind, name in (row for row in symbols if len(row) == 4)
               if name in names and kind.lower() == "r"]
    if len(matches) != 1 or matches[0][1:] != (low, high-low) or high <= low:
        raise ValueError("measured read-only arena differs from the final SDK map")
    return selection, dict(interval=arena, capacity=high-low, symbol=matches[0][0],
                           source="token-waves and mixed-issue-plan; verified final SDK symbol")


def compact_score(score, manifest, *, root, binding_roots=None, final_actions=False):
    """Derive a path-independent physical calibration from a matched score and manifest."""
    hz = score["hz"]
    if manifest["schema"] != "whole-run-v1" or type(hz) is not int or hz <= 0:
        raise ValueError("expected a whole-run measurement manifest and Count clock")
    parity = score["matched_parity"]
    _check_parity(parity)
    historical = score.get("historical_parity", {})
    arms, recipes, action_bindings = {}, {}, {}
    seen_ids = None
    context, workload = None, None
    for row in manifest["programs"]:
        name = row["arm"]
        if name in arms or row["historical"] is not (name in historical):
            raise ValueError("duplicate arm or changed historical evidence")
        if name in historical:
            _check_parity(historical[name], historical_base=row["variant"] == manifest["incumbent"])
        legacy, _ = _executable(root, row)
        if legacy != manifest["context"]:
            raise ValueError("source bundle differs from the measured workload")
        bundle = root / row["bundle"]
        common, plan, symbols = linked_bundle_identity(bundle, reference=row["rom"], portable=True,
                                                       binding_roots=binding_roots)
        common.pop("schedule")
        if (context is not None and common != context) or symbols != row["symbols"]:
            raise ValueError("different portable workload or sizing map")
        context = common
        document = json.loads(bundle.read_text())
        workload = document.get("workload_info")
        choices = document["inputs"].get("kernel-choices")
        warm_router = json.loads((bundle.parent / choices).read_text()).get("warm_router") if choices else None
        whole_schedule = json.loads((bundle.parent / document["inputs"]["whole-schedule"]).read_text())
        arm = score["arms"][name]
        ids, clocks = _run_clocks(arm, row["rom"], hz)
        if seen_ids is not None and ids != seen_ids:
            raise ValueError("different generated IDs")
        seen_ids = ids
        cap, idle = arm["capture"], arm["idle"]
        result = cap["result"]
        if (cap["status"] != "complete" or idle["status"] != "complete"
                or cap["readback_verified"] is not True or idle["readback_verified"] is not True
                or cap["serial"] != idle["serial"] or cap["rom_zhash"] != idle["start_zhash"]
                or cap["start_zhash"] != idle["rom_zhash"] or idle["result"]["idle"] is not True
                or idle["terminal"] != "SAVE_DMA_COMPLETE,DONE"
                or not cap["sram_before"] == cap["sram_after"] == idle["sram_before"]
                       == idle["sram_after"] == idle["expected_sram"]):
            raise ValueError("unverified independent handback")
        phases = [dict(i=p["i"], wall=p["ticks"], op6=p["operators"]["activation"]["wall"])
                  for p in result["phases"]]
        recorded = {p["i"]: {k:p[k] for k in ("i", "wall", "op6")} for p in arm["phase_counts"]}
        if recorded != {p["i"]: p for p in phases if p["i"] or 0 in recorded}:
            raise ValueError("phase clocks differ from the decoded capture")
        price = _compact_price(result)
        if "price" in arm and price != arm["price"]:
            raise ValueError("service partition differs from the decoded capture")
        fields = ("prefill", "steps", "stop", "total", *(f"t{i}" for i in range(1, clocks["decisions"]+1)))
        arms[name] = dict(capture=dict(rom_zhash=row["rom"], result=dict(
            rom_zhash=row["rom"], physical=True, hz=hz, ids={k:result["ids"][k] for k in fields})),
            summary={k:arm["summary"][k] for k in ("handback_count", "prefill_count", "warm_total_count",
                                                  "steps", "stop", "idle_verified")},
            phase_counts=phases, price=price)
        if "linked" in arm:
            arms[name]["linked"] = arm["linked"]
        dense_action, arena = _historical_geometry(bundle, document, root / row["final_map"])
        recipes[name] = dict(_recipe_binding(dict(row, plan=plan)), warm_router=warm_router,
                             matrix_handoffs_present="matrix_handoffs" in whole_schedule,
                             dense_action=dense_action, read_only_arena=arena)
        final_nm = (root / row["final_map"]).read_text() if final_actions else None
        action_bindings[name] = _action_binding(bundle, row["rom"], binding_roots, final_nm=final_nm)
    return dict(schema=PORTABLE_SCORE, identity=PORTABLE_IDENTITY, hz=hz, context=context, workload=workload,
                incumbent=manifest["incumbent"], arms=arms, recipes=recipes, action_bindings=action_bindings,
                matched_parity=parity, historical_parity={k:historical[k] for k in arms if k in historical})


def _action_binding(bundle, reference, binding_roots, *, final_nm=None):
    common, plan, symbols, _ = _linked_bundle_details(
        bundle, reference=reference, portable=True, binding_roots=binding_roots, rebind=True, final_nm=final_nm)
    if final_nm is not None:
        # The final action hash already includes the complete normalized schedule.
        common["schedule"] = plan
        return dict(context=common, plan=plan, symbols=symbols, final=True)
    return dict(context=common, plan=plan, symbols=symbols)


def rebind_linked_recipe(score, arm, *, bundle, sdk_outcome, guest_mode, text_placement,
                         dense_index=None, binding_roots=None, final_nm=None):
    """Use physical Count only after the producer has verified the final SDK ROM."""
    if (score["schema"] != PORTABLE_SCORE or score["identity"] != PORTABLE_IDENTITY
            or type(score["hz"]) is not int or score["hz"] <= 0):
        raise ValueError("expected a compact physical score")
    expected = score["recipes"][arm]
    built = sdk_outcome["built"]
    if (sdk_outcome["fallback"] is not False or Path(built["bundle"]).resolve() != bundle.resolve()
            or (sdk_outcome["linked_rom"], sdk_outcome["final_symbols"]) != (built["rom"], built["symbols"])):
        raise ValueError("SDK outcome did not verify this bundle")
    if (built["rom"], built["symbols"], guest_mode, text_placement) != (
            expected["rom"], expected["final_symbols"], expected["guest_mode"],
            expected["text_placement"]):
        raise ValueError("SDK recipe differs from physical measurement")
    expected_action = score["action_bindings"][arm]
    if expected_action.get("final"):
        if final_nm is None or _identity(final_nm) != expected["final_symbols"]:
            raise ValueError("final action binding requires the verified SDK symbol map")
    else:
        final_nm = None
    action = _action_binding(bundle, built["rom"], binding_roots, final_nm=final_nm)
    if action != expected_action:
        raise ValueError("normalized actions or physical bindings differ from physical measurement")
    if dense_index != expected.get("dense_index"):
        raise ValueError("measured dense offer identity differs")
    dense_action = None
    if "dense_action" in expected:
        document = json.loads(bundle.read_text())
        waves = json.loads((bundle.parent / document["inputs"]["token-waves"]).read_text())
        dense_action = _dense_action(waves)
        if dense_action != expected["dense_action"]:
            raise ValueError("measured dense windows or issue decisions differ")
    _check_parity(score["matched_parity"])
    if expected["historical"]:
        _check_parity(score["historical_parity"][arm], historical_base=expected["variant"] == score["incumbent"])
    result = score["arms"][arm]
    ids, clocks = _run_clocks(result, built["rom"], score["hz"])
    _price_partition(result["price"], clocks["handback_count"])
    return dict(variant=expected["variant"], ids=ids, clocks=clocks, price=result["price"],
                dense_action=dense_action)


def select_rebound_recipe(score, verified):
    """Choose among complete verified joint assignments using physical Count."""
    base = score["incumbent"]
    fallback = dict(variant=base, clocks={}, reason="unpriced, retained incumbent")
    expected = {recipe["variant"] for recipe in score["recipes"].values()}
    clocks = {row["variant"]: row["clocks"] for row in verified}
    if base not in clocks or len(clocks) != len(verified) or clocks.keys() != expected or any(
            row["ids"] != verified[0]["ids"] for row in verified):
        return fallback
    offers = sorted(verified, key=lambda row: row["variant"])
    rows = []
    for offer in offers:
        action = offer["dense_action"]
        if action is None:
            return fallback
        wall = offer["clocks"]["handback_count"]
        _price_partition(offer["price"], wall)
        rows.append(dict(action, wall=wall, metrics={}))
    if len({(len(row["windows"]), len(row["issues"])) for row in rows}) != 1:
        return fallback
    from codesign.tick_e2e.joint_precision import choose

    variants = [offer["variant"] for offer in offers]
    selected, status = choose(rows, {"wall": 1}, 1.0, incumbent=variants.index(base))
    if status != "OPTIMAL":
        return fallback
    return dict(variant=variants[selected], clocks=clocks,
                reason="verified physical through-handback Count via joint_precision")


def _rebound_executable(root, row):
    from whole_run_link import recipe_flags

    bundle = (root / row["bundle"]).resolve()
    document = json.loads((root / row["sdk_outcome"]).read_text())
    outcome = document.get("sdk_outcome", document)
    final = _identity((root / row["final_map"]).read_text())
    rom = outcome["built"]["rom"]
    if (final != outcome["built"]["symbols"] or not re.fullmatch("[a-f0-9]{64}", rom)
            or outcome["fallback"] is not False or Path(outcome["built"]["bundle"]).resolve() != bundle
            or (outcome["linked_rom"], outcome["final_symbols"]) != (rom, final)):
        raise ValueError("SDK evidence differs from local final map or bundle")
    recipe = dict(bundle=str(bundle), measured_reference=rom, final_symbols=final,
                  guest_mode=row["guest_mode"], text_placement=row["text_placement"])
    recipe_flags(recipe)
    return recipe, outcome


def _whole_run_rebound(table, root):
    base = table["incumbent"]
    programs = {row["variant"]: row for row in table["programs"]}
    if len(programs) != len(table["programs"]):
        raise ValueError("duplicate whole-run variant")
    fallback, _ = _rebound_executable(root, programs[base])
    builds = {base: fallback}
    winner, clocks = base, {}
    try:
        score = json.loads((root / table["score"]).read_text())
        if score["incumbent"] != base:
            raise ValueError("changed measured incumbent")
        roots = {k: root / v for k, v in table.get("binding_roots", {}).items()}
        verified = []
        for variant, row in programs.items():
            if score["recipes"][row["arm"]]["variant"] != variant:
                raise ValueError("changed arm identity")
            builds[variant], outcome = _rebound_executable(root, row)
            verified.append(rebind_linked_recipe(
                score, row["arm"], bundle=Path(builds[variant]["bundle"]), sdk_outcome=outcome,
                guest_mode=row["guest_mode"], text_placement=row["text_placement"],
                dense_index=row.get("dense_index"), binding_roots=roots,
                final_nm=(root / row["final_map"]).read_text()))
        selection = select_rebound_recipe(score, verified)
        winner, clocks, reason = (selection[k] for k in ("variant", "clocks", "reason"))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        reason = f"unpriced, retained incumbent: {exc}"
    chosen = builds[winner]
    return Path(chosen["bundle"]), dict(
        schema="whole-run-v1", variant=winner, incumbent=base, objective="answer", reason=reason,
        timing_scope="reference only", hz=score["hz"] if clocks else None,
        clocks=clocks, fallback=fallback, **chosen)


def _whole_run(table, root):
    """Rank only complete, matched executions. An unpriced set keeps the incumbent."""
    if table.get("identity") == "actions-v1":
        return _whole_run_rebound(table, root)
    base = table["incumbent"]
    programs = {row["variant"]: row for row in table["programs"]}
    if len(programs) != len(table["programs"]):
        raise ValueError("duplicate whole-run variant")
    # An invalid incumbent executable cannot be used as a fallback.
    portable_identity = table.get("identity") == PORTABLE_IDENTITY
    identity_options = (dict(portable=True, binding_roots={k:root/v for k,v in table.get("binding_roots", {}).items()})
                        if portable_identity else {})
    context, fallback = _executable(root, programs[base], **identity_options)
    builds = {base: fallback}
    winner, clocks = base, {}
    try:
        score = json.loads((root / table["score"]).read_text())
        if (context != table["context"] or context["split_cache"] is not False
                or type(score["hz"]) is not int or score["hz"] <= 0):
            raise ValueError("changed workload or clock")
        portable = score.get("schema") == PORTABLE_SCORE
        if portable != portable_identity or (portable and (
                score["identity"] != PORTABLE_IDENTITY or score["context"] != context
                or score["incumbent"] != base)):
            raise ValueError("portable score belongs to a different workload")
        _check_parity(score["matched_parity"])
        trajectory = None
        for name, row in programs.items():
            if name != base:
                common, builds[name] = _executable(root, row, **identity_options)
                if common != context:
                    raise ValueError("different workload")
            if row["historical"] is not (row["arm"] in score.get("historical_parity", {})):
                raise ValueError("missing or changed historical comparison")
            if row["historical"]:
                _check_parity(score["historical_parity"][row["arm"]], historical_base=name == base)
            arm = score["arms"][row["arm"]]
            if portable:
                recipe = _recipe_binding(score["recipes"][row["arm"]])
                if recipe != _recipe_binding(row):
                    raise ValueError("portable score belongs to a different linked recipe")
            ids, clocks[name] = _run_clocks(arm, row["rom"], score["hz"])
            if portable:
                _price_partition(arm["price"], clocks[name]["handback_count"])
            if trajectory is not None and ids != trajectory:
                raise ValueError("different generated IDs")
            trajectory = ids
        best = min(c["handback_count"] for c in clocks.values())
        tied = [k for k,c in clocks.items() if c["handback_count"] == best]
        winner = base if base in tied else min(tied)
        reason = ("tie, retained incumbent" if len(tied) > 1 and winner == base else
                  "incumbent fastest" if winner == base else "lower through-handback count")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        clocks = {}
        reason = f"unpriced, retained incumbent: {exc}"
    chosen = builds[winner]
    return Path(chosen["bundle"]), dict(
        schema="whole-run-v1", variant=winner, incumbent=base, objective="answer", reason=reason,
        timing_scope="reference only", hz=score["hz"] if clocks else None,
        clocks=clocks, fallback=fallback, **chosen)


def compatible(tables, context):
    """Only a target explicitly offering both receive rates can choose between them."""
    offered = context["sd_profile"]
    supported = ("ordinary", "step5r2-phase4") if offered == "auto" else (offered,)
    rows, seeds = [], []
    for table in tables:
        profile = table["context"]["sd_profile"]
        if profile not in supported:
            continue
        # Reuse legal feature choices across relinks of the same workload.
        # Prior timings and address assignments never transfer to a new link.
        source = table["context"]
        if source == dict(context, sd_profile=profile):
            rows.extend(dict(row, sd_profile=profile) for row in table["programs"])
        if source == dict(context, sd_profile=profile, symbols=source.get("symbols"),
                          observed=source.get("observed")):
            best = select(table, context=source, forced=False)
            if best:
                seeds.append(dict(best, sd_profile=profile))
    result = dict(context=context, programs=rows)
    if seeds:
        row = min(seeds, key=rank)
        result["seed"] = {k: row[k] for k in ("ring_issue", "q4s_backing", "sd_profile")}
    return result


def solve(producer, *, table, context, options, out, **kwargs):
    forced = options.get("ring_issue", "auto") != "auto" or "q4s_backing" in options
    selected = select(table, context=context, forced=forced) if table else None
    if options.get("sd_profile") == "auto":
        options = dict(options, sd_profile="ordinary")

    def run(directory, params):
        files, audit = producer(out=directory, options=params, **kwargs)
        return files, audit
    rejected = []
    rows = sorted(table["programs"], key=rank) if selected else []
    for i, candidate in enumerate(rows):
        params = dict(options, ring_issue=candidate["ring_issue"])
        # Reconstruct the measured candidate unchanged. The control may
        # encode its original backing by omission in the input document.
        params.pop("issue_model", None)
        params.pop("issue_incumbent", None)
        if "sd_profile" in candidate:
            params["sd_profile"] = candidate["sd_profile"]
        if candidate["q4s_backing"] != "q":
            params["q4s_backing"] = candidate["q4s_backing"]
        files, audit = run(out if not i else out / f"candidate-{i+1}", params)
        if exported_plan(files) == candidate["plan"]:
            audit["measurement"] = dict(applied=True, reference=candidate, rejected=rejected,
                                        candidates=len(rows), objective="mean_decode_then_first",
                                        timing_status="pending_link")
            return files, audit
        rejected.append(candidate["rom"])
    seed = table.get("seed") if table and table["context"] == context else None
    if seed:
        # A single-axis experiment leaves the other compatible features on.
        seed = {k: v for k, v in seed.items() if k == "sd_profile" or options.get(k, "auto") == "auto"}
        features = dict(seed)
        if options.get("issue_model") is not None and "q4s_backing" in features:
            features["issue_incumbent"] = features.pop("q4s_backing")
        options = dict(options, **features)
    files, audit = run(out / "modeled" if rejected else out, options)
    reason = ("forced option" if forced else "generated inputs changed" if rejected else
              "no measurement table" if not table else "no matching build context")
    audit["measurement"] = dict(applied=False, reason=reason, rejected=rejected, context=context,
                                seed=seed, timing_status="unmeasured")
    return files, audit


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Compact an exact physical whole-run score for the ordinary builder.")
    parser.add_argument("score", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--timed", type=Path)
    parser.add_argument("--lane", type=Path)
    parser.add_argument("--final-actions", action="store_true")
    args = parser.parse_args()
    roots = {k:v for k,v in (("timed", args.timed), ("lane", args.lane)) if v is not None}
    print(json.dumps(compact_score(json.loads(args.score.read_text()),
                                   json.loads(args.manifest.read_text()), root=args.manifest.parent,
                                   binding_roots=roots, final_actions=args.final_actions), indent=2))
