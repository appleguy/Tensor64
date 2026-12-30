"""Ordinary V6 builds. Reuse one solved schedule for linked whole-run offers."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import planner_build as driver

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(driver.CORE), str(driver.REPO)]

if __name__ == "__main__":
    from importlib.util import find_spec
    runtime = driver.REPO.parent / "codesign/l1-20261211/lead/stack-20261219/.venv-n1/bin/python"
    if (runtime.is_file() and Path(sys.prefix) != runtime.parents[1]
            and any(find_spec(dep) is None for dep in ("jsonschema", "ortools"))):
        os.execv(runtime, [str(runtime), "-B", *sys.argv])

import joint_precision_v8 as precision
import joint_warm_router as warm
import plan_measurements as measurements
import rebind_link
from joint_decision_v8 import Memory, plan_read_only_arena
from planner_kernel_choices import _fold_interval, _warm_router
from planner_text_choice import bind_section_slot
from router_choice_v6 import default_workload
from whole_v6 import save
from codesign.tick_e2e.section_slot_rank import legal_offsets

V6 = driver.DEFAULT.parent


def read(path):
    return json.loads(path.read_text())


def inputs(bundle):
    return {k:(bundle.parent / p).resolve() for k,p in read(bundle)["inputs"].items()}


def workload(bundle):
    from joint_workload_v6 import load
    doc = read(bundle)
    return load(bundle.parent / doc["workload"]) if "workload" in doc else default_workload()


def reserve_fold(base, out, reservation):
    """Request a static linker section for sizing. No authority before the scout."""
    import joint_imem_v8 as imem
    files = inputs(base)
    program = read(files["imem-plan"])
    image = program.get("program", program)
    if image.get("v_kernel") != imem.V_FOLD:
        if reservation is not None:
            raise ValueError("different V implementation in measured reservation")
        return base
    waves = read(files["token-waves"])
    old = waves["memory"].get("read_only_arena")
    if not old or old != image.get("v_fold_table"):
        raise ValueError("missing prior fold reservation")
    if reservation is None:
        return base
    arena = reservation["interval"]
    if (reservation["symbol"] != "tb_pk_value_parts" or
            reservation["capacity"] != arena[1]-arena[0] or arena[1]-arena[0] != old[1]-old[0]):
        raise ValueError("resized fold table")
    memory = dict(waves["memory"])
    del memory["read_only_arena"]
    homes = read(files["precision-plan"])["homes"]
    reserved = plan_read_only_arena(memory, arena=arena,
                                    occupied=[*waves["layout"], *homes.values()])
    out.mkdir(parents=True)
    image["v_fold_table"] = arena
    for name in ("imem-plan","token-waves","precision-plan","mixed-issue-plan"):
        doc = program if name=="imem-plan" else read(files[name])
        if name!="imem-plan":
            if doc["memory"] != waves["memory"]:
                raise ValueError("inconsistent incumbent reservation")
            doc["memory"] = reserved
        files[name] = out / (name+".json")
        save(files[name], doc)
    return rebind_link._emit(base, read(base), files, out)


def verify_fold(arena, nm, occupied):
    """SDK emits an NM only after verify_arena checks every other allocated section."""
    markers = ("__CTOR_LIST__", "__data_start", "__rom_end", "__bss_start", "__bss_end")
    named = {name:set() for name in markers}
    for line in nm.splitlines():
        words = line.split()
        if words and words[-1] in named:
            named[words[-1]].add(int(words[0],16))
    if any(len(spans)!=1 for spans in named.values()):
        raise ValueError("missing or ambiguous static V section boundaries")
    ctor, data, end, bss, high = (s.pop() for s in named.values())
    if (not arena[1] <= ctor <= data <= end == bss < high or
            not _fold_interval(arena, nm, [*occupied, (end,0x80800000)])):
        raise ValueError("missing or overlapping linked V reservation")


def _refresh_ap(files, kernel, prompt, nm, out):
    """Replay existing deferrals once against translated memory, retaining actions."""
    if not kernel["ap"]:
        return
    from joint_router_v6 import KERNEL
    sys.path.insert(0, str(KERNEL))
    try:
        import activation_plan
        docs = [read(files[k]) for k in ("split-schedule", "cold-schedule", "token-waves",
                                         "imem-plan", "model-description")]
        prices = kernel.get("ap_prices")
        kernel["ap"] = activation_plan.rebind(kernel["ap"], *docs, nm,
            read(Path(prices)) if prices else None, prompt=len(prompt.prompt), steps=prompt.cap)
    finally:
        sys.path.pop(0)
    files["kernel-choices"] = out / "translated-kernels.json"
    save(files["kernel-choices"], kernel)


def warm_bundle(base, out, *, link=None, mode="view"):
    """Bind the existing prefill grant and the separate joined decode view."""
    sizing = link is None
    old = inputs(base)
    kernel = read(old["kernel-choices"])
    if kernel["router_masks"] is None or "warm_router" in kernel:
        raise ValueError("expected a plain prefill router offer")
    for key in measurements.KERNEL_REFERENCE_FIELDS:
        if kernel.get(key):
            kernel[key] = str((old["kernel-choices"].parent / kernel[key]).resolve())
    prompt = workload(base)
    mixed = old["mixed-issue-plan"]
    before = (mixed.parent / read(mixed)["linked"]).read_text()
    projection = precision.symbols(before).get("projection_input")
    if kernel["router_grant"] and tuple(kernel["router_grant"]) != projection:
        raise ValueError("prefill workspace differs from its sizing link")
    if sizing:
        out.mkdir(parents=True)
        source = base
    else:
        # Rebind the actual IMEM backings, packet references, and KV history.
        source = rebind_link.bind(base, link, out, before_emit=lambda paths:
            _refresh_ap(paths, kernel, prompt, link.read_text(), out))
    files = inputs(source)
    layout = read(files["token-waves"])
    homes = read(files["precision-plan"])["homes"]
    position = SimpleNamespace(arena=tuple(homes[precision.ARENA]),
                               landing=tuple(homes[precision.LANDING]))
    memory = Memory.bind(layout["memory"], layout["layout"], position)
    nm = before if sizing else link.read_text()
    offer = dict(mode=mode)
    if not sizing:
        arena = layout["memory"].get("read_only_arena")
        if arena:
            verify_fold(arena, nm, [position.arena, *layout["layout"]])
        if mode == "view":
            offer["grant"] = warm.landing(nm)
        if kernel["router_grant"]:
            actual = precision.symbols(nm)["projection_input"]
            if actual[1]-actual[0] != projection[1]-projection[0]:
                raise ValueError("prefill workspace resized")
            kernel["router_grant"] = list(actual)
    kernel["warm_router"] = _warm_router(offer, workload=prompt,
        description=read(files["model-description"]), whole=read(files["whole-schedule"]),
        linked=nm, memory=memory, sizing=sizing)
    files["kernel-choices"] = out / "kernel-choices.json"
    save(files["kernel-choices"], kernel)
    doc = read(source)
    for key in ("binding", "workload"):
        if key in doc:
            doc[key] = str((source.parent / doc[key]).resolve())
    doc["inputs"] = {k:str(v) for k,v in files.items()}
    doc.pop("reference_rom", None)
    target = out / "warm.json"
    save(target, doc)
    driver.options(target, sizing=sizing)
    return target


def section_offer(recipes):
    """The linker declares capacity. Measured offsets only identify prior probes."""
    slot = read(V6 / "exec-down.json")
    sampled = [r["text_placement"] for r in recipes if r["text_placement"]]
    if sampled:
        slot["reservation"] = sampled[0]["reservation"]
    domain = list(legal_offsets(slot))
    slot.update(legal_offsets=domain, offset=domain[0])
    for spec in sampled:
        if spec["offset"] not in domain or spec["reservation"] != slot["reservation"]:
            raise ValueError("measured placement outside the offered reservation")
        if spec["schema"] == slot["schema"]:
            if spec != dict(slot, offset=spec["offset"]):
                raise ValueError("different section ABI")
            slot["offset"] = spec["offset"]
            break
    return slot


def placement_flags(placement, out):
    if placement is None:
        return []
    if placement["schema"] == "b10-exec-down-v1":
        return ["--b10-exec-offset", str(placement["offset"])]
    save(out / "slot.json", placement)
    return ["--section-slot", str(out / "slot.json")]


def run_driver(*args, structural=False, **env):
    # A measured replay must never inherit make's workload overrides.
    inherited = {k:v for k,v in os.environ.items() if k not in (
        "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "T64_WORKLOAD", "T64_BINDING",
        "T64_PLAN_OUT", "T64_OUTPUT", "T64_FINAL_MAP") and
        not (structural and k.startswith("T64_"))}
    command = [sys.executable, "-B", str(HERE / "planner_build.py"), *map(str,args)]
    outcome = None
    with subprocess.Popen(command, env=dict(inherited, T64_Q6D_PAIR="1", **env),
                          text=True, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("{") and '"sdk_outcome"' in line:
                outcome = json.loads(line)["sdk_outcome"]
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return outcome


def sdk_map(bundle, placement, out, *, scout):
    out.mkdir(parents=True)
    symbol_map = out / ("link.nm" if scout else "final.nm")
    outcome = run_driver("--bundle", bundle, *placement_flags(placement, out),
                         "--scout" if scout else "--final-map", symbol_map)
    if not scout:
        save(out / "sdk.json", outcome)
    return symbol_map


def warm_controller(base, out, recipes):
    """An explicit empty list emits a handoff controller even with no edges."""
    modes = [r.get("matrix_handoffs_present") for r in recipes if r["warm_router"]]
    if not any(mode is False for mode in modes):
        return base
    if not all(mode is False for mode in modes):
        raise ValueError("different handoff controllers require separate scouts")
    files = inputs(base)
    whole = read(files["whole-schedule"])
    if "matrix_handoffs" not in whole:
        return base
    if whole["matrix_handoffs"] != [] or whole.get("matrix_output"):
        raise ValueError("cannot suppress live matrix handoffs")
    del whole["matrix_handoffs"]
    out.mkdir(parents=True)
    files["whole-schedule"] = out / "whole-schedule.json"
    save(files["whole-schedule"], whole)
    return rebind_link._emit(base, read(base), files, out)


def checked_reuse(previous, out, programs):
    """Recover the SDK paths only if this solve reproduced every linked recipe."""
    rows = read(previous / "measured.json")["programs"]
    for old, new in zip(rows, programs, strict=True):
        linked = (previous / old["bundle"]).resolve()
        rebuilt = (out / new["bundle"]).resolve()
        if linked != rebuilt and (old["bundle"] != new["bundle"] or
                measurements.linked_bundle_identity(linked) != measurements.linked_bundle_identity(rebuilt)):
            raise ValueError("stored offer differs from the current ordinary solve")
        new["bundle"] = os.path.relpath(linked, out)
        expected = dict(old)
        for field in ("bundle", "final_map", "sdk_outcome"):
            expected[field] = os.path.relpath(previous / old[field], out)
        if expected != new:
            raise ValueError("stored SDK recipe or evidence path differs")


def bind_offers(base, final, out, score_path, *, link=sdk_map, reuse=None):
    """Generate controls from the incumbent, without a second placement solve."""
    score = read(score_path) if score_path else None
    if reuse is not None:
        def link(bundle, placement, location, *, scout):
            return reuse / location.relative_to(out) / ("link.nm" if scout else "final.nm")
    if score and score["workload"] != read(base).get("workload_info"):
        raise ValueError("different calibrated workload")
    recipes = score["recipes"] if score else {}
    slot = section_offer(recipes.values())
    arenas = [r.get("read_only_arena") for r in recipes.values() if r["warm_router"]]
    if arenas and any(a != arenas[0] for a in arenas):
        raise ValueError("different reservations require separate scouts")
    seed = reserve_fold(base, out/"reservation", arenas[0] if arenas else None)
    seed = warm_controller(seed, out/"controller", recipes.values())
    scout = warm_bundle(seed, out / "warm-scout")
    # A section-mode scout gives the actual bounds for every legal aligned
    # offset. Its extra linker symbols cannot stand in for a legacy receipt.
    section_map = link(scout, slot, out / "section-map", scout=True)
    section = warm_bundle(seed, out / "section", link=section_map)
    _, _, domain = bind_section_slot(section, slot, out / "domain")
    print(json.dumps(dict(section_domain=len(domain["cells"]),
                          audit=str(out / "domain/audit.json"))), flush=True)
    if not score:
        return None, dict(reason="no measured workload", clocks={})

    variants = {"section-slot-v1": section}
    programs = []
    for i, (arm, recipe) in enumerate(recipes.items()):
        location = out / f"arm-{i}"
        placement = recipe["text_placement"]
        idx = recipe["dense_index"]
        if not recipe["warm_router"]:
            if placement or idx is not None:
                raise ValueError("unsupported non-router alternative")
            bundle, nm = base, final
        else:
            family = placement["schema"] if placement else None
            if family not in variants:
                sized = link(scout, placement, location / "sizing", scout=True)
                variants[family] = warm_bundle(seed, location / "bound", link=sized)
            bundle = variants[family]
            if family == slot["schema"]:
                if placement != dict(slot, offset=placement["offset"]):
                    raise ValueError("section differs from generated offer")
                # The historical menu index is not a row number in this solve.
                selection = read(inputs(section)["token-waves"])["audit"]
                local = dense_index(selection, recipe["dense_action"])
                if local != domain["selected"]:
                    bundle, _, _ = bind_section_slot(section, placement, location / "control",
                                                      force_row=local)
            elif idx is not None:
                raise ValueError("cannot change the dense row without a section recipe")
            if read(inputs(bundle)["kernel-choices"])["warm_router"] != recipe["warm_router"]:
                raise ValueError("warm view differs from measured sizing")
            nm = link(bundle, placement, location / "linked", scout=False)
            if recipe.get("read_only_arena"):
                verify_fold(recipe["read_only_arena"]["interval"], nm.read_text(),
                            read(inputs(bundle)["token-waves"])["layout"])
        audit = read(inputs(bundle)["token-waves"])["audit"]
        if dense_index(audit, recipe["dense_action"]) != audit["index"]:
            raise ValueError("different warm landing or transfer order")
        programs.append(dict(variant=recipe["variant"], arm=arm, guest_mode="q6-down-pair",
                             dense_index=idx, text_placement=placement,
                             bundle=os.path.relpath(bundle, out),
                             sdk_outcome=os.path.relpath(nm.parent / "sdk.json", out),
                             final_map=os.path.relpath(nm, out)))

    if reuse is not None:
        checked_reuse(reuse, out, programs)
    return compare(out, score_path, programs)


def compare(out, score_path, programs):
    score = read(score_path)
    search = read(V6 / "tinybrain-search.json")
    roots = {k:os.path.relpath(V6/search[k], out) for k in ("timed", "lane") if k in search}
    manifest = out / "measured.json"
    save(manifest, dict(schema="whole-run-v1", identity="actions-v1",
                        score=os.path.relpath(score_path, out),
                        incumbent=score["incumbent"], programs=programs, binding_roots=roots))
    _, selected = measurements.select_linked_bundle(manifest, objective="answer")
    return manifest if selected["clocks"] else None, selected


def dense_index(audit, expected):
    keys = ("windows", "issues", "early")
    found = [i for i,row in enumerate(audit["rows"]) if {k:row[k] for k in keys} == expected]
    if len(found) != 1:
        raise ValueError("no unique matching landing and issue order in solved domain")
    return found[0]


def reprice(previous, out, score, base):
    """Consume existing links only after the same SDK and action checks."""
    programs = []
    rows = read(previous)["programs"]
    anchors = [r for r in rows if (previous.parent/r["bundle"]).resolve()==base.resolve()
               and r["text_placement"] is None]
    if len(anchors)!=1 or anchors[0]["variant"] != read(score)["incumbent"]:
        raise ValueError("prior SDK outcomes lack the current ordinary incumbent")
    for row in rows:
        nm = (previous.parent / row["final_map"]).resolve()
        programs.append(dict(arm=row["arm"], variant=row["variant"], guest_mode=row["guest_mode"],
                             text_placement=row["text_placement"], dense_index=row.get("dense_index"),
                             bundle=os.path.relpath(previous.parent / row["bundle"], out),
                             sdk_outcome=os.path.relpath(nm.parent / "sdk.json", out),
                             final_map=os.path.relpath(nm, out)))
    return compare(out, score, programs)


def finish(root, *, output=None, final_map=None, link=sdk_map, resume=False, reuse=None,
           exploration=None, bss_bind=None):
    """The recorded choice is provisional until the driver's final SDK check."""
    base = root / "ordinary/solve/bundle.json"
    score = V6 / "measured" / (workload(base).name + ".json")
    target = root / datetime.now().strftime("finish-%H%M%S-%f") if resume else root
    out = target / "offers"
    out.mkdir(parents=True)
    previous = root / "offers/measured.json"
    try:
        if reuse is not None:
            if not resume or not reuse.is_relative_to(root):
                raise ValueError("reuse requires existing offers from this plan directory")
            manifest, choice = bind_offers(base, root/"ordinary/final.nm", out, score, reuse=reuse)
        elif (resume and previous.is_file() and score.is_file()
                and any(not r["warm_router"] for r in read(score)["recipes"].values())):
            manifest, choice = reprice(previous, out, score, base)
        else:
            manifest, choice = bind_offers(base, root/"ordinary/final.nm", out,
                                           score if score.is_file() else None, link=link)
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        manifest, choice = None, dict(reason=str(error), clocks={})
    if manifest:
        args = ["--measured-bundles", manifest, "--objective", "answer", "--ordinary-fallback", base]
    else:
        args = ["--bundle", base, "--fallback-reason", choice["reason"]]
        print("Unpriced, retaining ordinary build:", choice["reason"], file=sys.stderr)
    record = dict(ordinary=str(base), measured_manifest=str(manifest) if manifest else None,
                  selection=choice, timing_scope="measured comparison only, see SDK outcome")
    save(target / "selection.json", record)
    if output:
        args.extend(["--output", output])
    outcome = run_driver(*args, "--final-map", final_map or target/"final.nm")
    save(target / "sdk.json", outcome)
    if exploration is not None:
        from planner_bss_finish import explore
        result = explore(manifest, base, exploration, read=read, workload=workload, bind=bss_bind)
        save(target / "bss-exploration.json", result)
        return result


def unpriced(workload, root, *, output=None, final_map=None, dense=None):
    from planner_unpriced import produce
    from planner_workload_binding import calibration_probe
    workload = workload.resolve()
    probe = calibration_probe(workload)
    probe_args = {"probe": probe} if probe is not None else {}
    if dense is not None:
        if probe is not None:
            raise ValueError("cannot combine dense retention and calibration")
        probe_args["dense_spec"] = dense
    transition_env = {"T64_OBSERVE_TRANSITION": "1"} if probe is not None else {}
    seed = produce(workload, root / "seed", **probe_args)
    scout = root / "link.nm"
    run_driver("--bundle", seed, "--scout", scout, structural=True, **transition_env)
    bundle = produce(workload, root / "solve", link=scout, **probe_args)
    final = final_map.resolve() if final_map else root / "final.nm"
    args = ["--bundle", bundle, "--final-map", final]
    if output:
        args += ["--output", output]
    outcome = run_driver(*args, structural=True, **transition_env)
    save(root / "sdk.json", outcome)
    return outcome


def bss_experiment(root, request, *, output, final_map):
    """Link one explicit unpriced JV experiment; never alter the ordinary winner."""
    from bss_linked_selection import confirm_proposal
    from planner_bss_prelink import prepare
    root, final_map = Path(root).resolve(), Path(final_map).resolve()
    if not output or final_map.exists():
        raise ValueError("experiment requires a fresh output and final map")
    bundle, section, proposal = prepare(root, request, read=read, workload=workload)
    target = root / datetime.now().strftime("bss-experiment-%H%M%S-%f")
    target.mkdir(parents=True)
    save(target / "section.json", section)
    save(target / "slot.json", proposal["selected"])
    outcome = run_driver("--bundle", bundle, "--section-slot", target / "section.json",
                         "--data-slot", target / "slot.json", "--final-map", final_map,
                         "--output", output, structural=True)
    from plan_measurements import _identity
    confirmed = confirm_proposal(proposal, final_map.read_text())
    built = outcome.get("built", {}) if outcome else {}
    if (not outcome or not outcome.get("linked_rom") or outcome.get("data_slot") != confirmed
            or outcome.get("final_symbols") != _identity(final_map.read_text())
            or outcome.get("measurement_status") != "unpriced" or outcome.get("timing_applicable") is not False
            or outcome.get("fallback") is not False or outcome.get("output") != str(output)
            or outcome.get("section_slot") != section or Path(built.get("bundle", "")).resolve() != bundle
            or built.get("rom") != outcome.get("linked_rom") or built.get("symbols") != outcome.get("final_symbols")
            or built.get("offset") != section["offset"]):
        raise ValueError("experiment SDK outcome differs from the confirmed link")
    result = dict(classification="unpriced modeled BSS experiment", proposal=proposal,
                  confirmed_slot=confirmed, sdk=outcome, output=str(output), final_map=str(final_map))
    save(target / "result.json", result)
    return result


def main(argv=None):
    from planner_workload_binding import MissingCalibration, resolve
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--plan-out", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--final-map", type=Path)
    parser.add_argument("--finish", action="store_true", help="reuse a prior solve and any SDK outcomes")
    parser.add_argument("--reuse-offers", type=Path, help="verify prior offer links against the same solve")
    parser.add_argument("--bss-prelink", type=Path, help="explicit unpriced JV proposal for one fresh experimental link")
    parser.add_argument("--dense-plan", type=Path)
    parser.add_argument("--dense-mode", choices=("view", "keep"))
    args = parser.parse_args(argv)
    if args.dense_plan or args.dense_mode:
        if (not args.dense_plan or not args.dense_mode or not args.workload or
                args.finish or args.reuse_offers or args.bss_prelink):
            parser.error("dense comparison requires a fresh workload, plan and mode")
    if args.reuse_offers and not args.finish:
        parser.error("--reuse-offers requires --finish")
    if args.bss_prelink:
        if not args.finish or not args.plan_out or args.workload or args.reuse_offers or not args.output or not args.final_map:
            parser.error("--bss-prelink requires --finish, --plan-out, --output and --final-map")
        return bss_experiment(args.plan_out, read(args.bss_prelink), output=args.output, final_map=args.final_map)
    if args.finish:
        if not args.plan_out or args.workload:
            parser.error("--finish uses an existing --plan-out with its original workload")
        return finish(args.plan_out.resolve(), output=args.output, final_map=args.final_map, resume=True,
                      reuse=args.reuse_offers.resolve() if args.reuse_offers else None)
    root = (args.plan_out or driver.CORE/"build"/datetime.now().strftime("plan-%Y%m%d-%H%M%S-%f")).resolve()
    root.mkdir(parents=True)
    if args.dense_plan:
        from joint_rdram_dense import spec_from_ledger
        spec = spec_from_ledger(read(args.dense_plan), args.dense_mode)
        return unpriced(args.workload, root, output=args.output, final_map=args.final_map, dense=spec)
    try:
        prompt, binding = resolve(args.workload, root)
    except MissingCalibration:
        return unpriced(args.workload, root, output=args.output, final_map=args.final_map)
    flags = ["--workload", prompt, "--binding", binding] if prompt else []
    outcome = run_driver(*flags, T64_PLAN_OUT=str(root / "ordinary"))
    save(root / "ordinary/sdk.json", outcome)
    finish(root, output=args.output, final_map=args.final_map)


if __name__ == "__main__":
    main()
