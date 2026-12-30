"""Solve an admitted token offline. Export only shape-indexed guest decisions."""
import json
import os
from pathlib import Path
from collections import Counter
from dataclasses import asdict, replace
from codesign.tick_e2e import joint_guest, joint_ring, whole_policy, whole_token, resident_handoff
from codesign.tick_e2e.verify_schedule import Interval
from codesign.tick_e2e import token_cpsat as cp
from decision_remote import remote
from whole_token_v6 import cut_coverage, packed_accesses, project


def _retain_results(original, replanned):
    """Fresh transport bindings have new leases, but the same arithmetic writes."""
    bindings = dict(replanned.bindings)
    consumers = {c for t in replanned.transfers for c in t.consumers}
    for key, prior in original.bindings.items():
        if not isinstance(prior, dict) or "fixed_result" not in prior:
            continue
        if key not in consumers:
            raise ValueError("lost a planned result producer during issue selection")
        bindings[key] = {**bindings.get(key, {}), "fixed_result": prior["fixed_result"]}
    return replace(replanned, bindings=bindings)


def issue_edges(token, waves):
    """Invert joint_ring.bind at eligible two-landing FIFO boundaries."""
    for index, (name, plan, _) in enumerate(token.streams):
        wave = waves[name]
        if not wave.ring:
            continue
        if not (wave.ring.split_pi and wave.ring.independent and
                len(wave.grants["rdram"].windows) == 2 and not wave.ring.overlap_cost):
            raise ValueError("expected fixed-price two-landing controller")
        prefix = str(index)+"/"
        deps = {e.id:e.prerequisites for e in plan.graph.events}
        for ordinal, (previous,current) in enumerate(zip(plan.transfers,plan.transfers[1:]),1):
            if current.id not in wave.eligible:
                continue
            release = previous.events["ram_release"]
            consume, = previous.consumers
            arm = current.id+".arm"
            ready = current.events["sd_ready"]
            join = current.events["pi_join"]
            active = arm in deps[consume]
            if (release in deps[join]) != active or (release in deps[ready]) == active:
                raise ValueError("unexpected rolling controller order")
            key = ("experts.%d.bypass" % current.band.layer,ordinal)
            yield cp.Switch(key, ((prefix+release,prefix+ready),),
                            ((prefix+arm,prefix+consume),(prefix+release,prefix+join)), active,
                            ((prefix+arm,prefix+current.events["pi_issue"]),))


def homes(dense):
    audit = dense["audit"]
    selected = audit["rows"][audit["index"]]
    def option(row):
        return cp.Layout(tuple(("rdram",a,b) for a,b in row["windows"]),row["delta"])
    # Compare the already checked linked domains of the same dense implementation.
    options = tuple(option(row) for row in audit["rows"]
                    if row["program"] == selected["program"] and row["issues"] == selected["issues"])
    if selected["windows"] != dense["layout"]:
        raise ValueError("dense plan differs from selected layout")
    return options,option(selected)


def matched_residual(edges, token, trial):
    """Use a measured difference once for the shared decision it isolates.

    Keep issued work, observed wait and the fitted residual separate. Different
    visit counts or packet shapes need another measurement.
    """
    if not trial:
        return {}
    matched = Counter()
    total = Counter()
    for edge in edges:
        _, ordinal = edge.key
        total[edge.key] += 1
        prefix = edge.launch[0][0].split("/",1)[0]
        tx = token.streams[int(prefix)][1].transfers
        b = tx[ordinal].band
        if ([b.role,b.row,b.valid_bytes,b.pi_bytes] == trial["request"]
                and (ordinal == len(tx)-1) == trial["terminal"]):
            matched[edge.key] += 1
    if len(matched) != 1:
        return {}
    key, = matched
    if matched[key] != total[key] or total[key] != trial["visits"]:
        return {}
    difference = trial["serial_minus_early_observed"] - trial["serial_minus_early_modeled"]
    return {key:(max(0,difference), max(0,-difference))}


def _solve(token, edges, layouts, initial, seconds, cuts=(), trial=None):
    # Identical shapes share one decision regardless of admitted identity or
    # rank. A prompt with no misses in a layer uses the same compiled rule.
    shape = {}
    for _, plan, _ in token.streams:
        if plan.transfers[0].id+".arm" not in plan.witness:
            continue
        bands = [t.band for t in plan.transfers]
        key = f"experts.{bands[0].layer}.bypass"
        sig = tuple((b.role,b.valid_bytes,b.pi_bytes) for b in bands)
        if sig != shape.setdefault(key,sig):
            raise ValueError("inconsistent bypass shape")
    edges = tuple(replace(e,key=(shape[e.key[0]],e.key[1])) for e in edges)
    residuals = matched_residual(edges, token, trial)
    s = cp.solve(token,edges+cuts,layouts=layouts,original=initial,seconds=seconds,
                 residuals=residuals)
    masks = {}
    for group,sig in shape.items():
        masks[group] = sorted(i for (key,i),active in s.choices.items() if key == sig and active)
    return dict(status=s.status, ticks=s.ticks, control=s.baseline, lower_bound=s.lower_bound,
                correction=s.correction, score_bound=s.score_bound,
                fitted_trial=trial if residuals else None,
                opened=[k for (kind,k),chosen in s.choices.items() if kind=="handoff" and chosen],
                gap=s.gap, selected_layout=[(a,b) for _,a,b in s.layout.windows],
                rolling_pages=s.layout.rolling,
                address_count=len(s.addresses), decisions=len(s.choices), early_masks=masks,
                stamps=[(s.witness[e.id].start,s.witness[e.id].end) for e in token.model.graph.events])


def complete_masks(groups, selected):
    """Apply the same rule to a layer even when all its admitted experts hit."""
    templates = {g["id"]:g for g in groups if g["id"].endswith(".bypass")}
    def shape(name):
        return tuple((r["role"],r["valid_bytes"],r["pi_bytes"])
                     for r in templates[name]["requests"])
    rules = {}
    for name,mask in selected.items():
        if rules.setdefault(shape(name),mask) != mask:
            raise ValueError("different issue masks for one packet shape")
    # An entirely unseen shape has no service samples in this objective.
    # Keep its input plan instead of synthesizing a different action order.
    masks = {}
    retained = []
    for name,group in templates.items():
        if shape(name) in rules:
            masks[name] = rules[shape(name)]
        else:
            masks[name] = sorted(joint_ring.advanced_ordinals(group["actions"]))
            retained.append(name)
    return masks,retained


def search(config, bundle, *, seconds=15, runner=remote, handoffs=None, cart_policy=None,
           cpu_services=None):
    from resident_cuts_v6 import opportunities
    if handoffs not in (None,"control","solve","attention","attention-control"):
        raise ValueError("unknown handoff choice")
    waves = {}
    doc = json.loads(bundle.read_text())
    files = doc["inputs"]
    source = bundle.parent/files["whole-schedule"]
    schedule = json.loads(source.read_text())
    if "rolling_pages" in schedule and cart_policy is None:
        raise ValueError("reselect cart policy for a compiled rolling bundle")
    if "matrix_handoffs" in schedule and handoffs is None:
        raise ValueError("reselect solve or control for a compiled handoff bundle")
    token = project(config, bundle, on_wave=waves.__setitem__, use_handoffs=False,
                    cpu_services=cpu_services)
    edges = tuple(issue_edges(token, waves))
    dense = json.loads((bundle.parent/files["token-waves"]).read_text())
    layouts,initial = homes(dense)
    if cart_policy:
        import cart_pages_v6 as cart
        layouts,initial,windows,scores,order,complete = cart.domains(
            cart_policy,json.loads(config.read_text()),schedule,token,waves,layouts,initial,
            bundle.parent/files["placement"], json.loads((bundle.parent/files["model-description"]).read_text()))
    available = opportunities(token,dense) if handoffs in ("solve","attention","attention-control") else {}
    if handoffs != "attention":
        available = {name:row for name,row in available.items() if row[2] != 3}
    if cpu_services:
        # Do not let an early PI cross a measured input preparation. Other
        # transitions (such as Q to K with shared input) remain admissible.
        preparations = {e.id for e in token.model.graph.events if e.operation.startswith("prepare.")}
        available = {name:row for name,row in available.items()
                     if token.cuts[name].previous not in preparations}
    offered, cuts = resident_handoff.bind(token,available)
    session = json.loads((bundle.parent/files["session-plan"]).read_text())
    program = json.loads((bundle.parent/files["imem-plan"]).read_text())
    context = dict(image=session["image"],route_cpu=doc.get("route_cpu"),
                   strip_backing=program.get("strip_backing"),
                   position=json.loads((bundle.parent/"search.json").read_text())["position"],
                   **{k:session["selected"][k] for k in ("sd_receive","credits")})
    # A prompt-specific trial cannot seed the default context, even at equal length.
    context["workload"] = doc.get("workload_info")
    trial = json.loads(config.read_text()).get("issue_trial")
    if not trial or any(trial.get(k) != v for k,v in context.items()):
        trial = None
    result = runner(_solve,offered,edges,layouts,initial,seconds,cuts,trial)
    if cart_policy:
        pages = tuple(result["rolling_pages"])
        result.update(cart_score=asdict(scores[pages]),cart_order=order,bank_patterns_complete=complete,
                      cart_alternatives=[dict(pages=p,**asdict(s)) for p,s in scores.items()])
    if handoffs:
        result["handoffs"] = [available[name] for name in result["opened"]]
        result["handoff_incumbent"] = result["control"]
        result["control"] = token.verify(token.witness)
    def replay(streams):
        joined = whole_token.join(streams,after=token.after,sp_dma=token.sp_dma)
        return resident_handoff.bind(joined,available,active=result["opened"])[0]
    result["early_masks"],result["unobserved_shapes"] = complete_masks(
        json.loads(source.read_text())["groups"],result["early_masks"])
    # Reproduce the selected timing with the actual controller. Neither global
    # timestamps nor expert IDs are consumed by the guest.
    actual = {e.id:Interval(*row) for e,row in
              zip(token.model.graph.events,result["stamps"],strict=True)}
    streams = []
    equivalent = {}
    for i,(name,p,owner) in enumerate(token.streams):
        w = waves[name]
        if w.ring:
            key = f"experts.{p.transfers[0].band.layer}.bypass"
            original = p
            if cart_policy:
                w = cart.bind_wave(w,windows[pages])
            p,rows = whole_policy.solve_wave(w,early_mask=result["early_masks"][key])
            p = _retain_results(original, p)
            sig = tuple((t.band.role,t.band.valid_bytes,t.band.pi_bytes) for t in p.transfers)
            equivalent[sig] = equivalent.get(sig,True) and p.result.makespan == original.result.makespan
            origin = actual[f"{i}/{w.entry}"].start
            local = {k:Interval(actual[f"{i}/{k}"].start-origin,actual[f"{i}/{k}"].end-origin)
                     for k in p.witness}
            issued = replace(p,result=replace(p.result,witness=local,
                             makespan=max(v.end for v in local.values())))
            if [list(row) for row in joint_guest.emit(w,issued)] != rows:
                raise ValueError("CP-SAT and controller issue orders differ")
        streams.append((name,p,owner))
    emitted = replay(streams)
    if emitted.verify(actual)!=result["ticks"]:
        raise ValueError("lowered token does not admit solver witness")
    # A feasible time-limited solution can leave gaps. The controller runs
    # eagerly. Check its schedule independently under the very same order.
    # Keep original templates on a tie across every occurrence of a shape.
    groups = {g["id"]:g for g in json.loads(source.read_text())["groups"]}
    for i,(name,p,owner) in enumerate(token.streams):
        if waves[name].ring:
            sig = tuple((t.band.role,t.band.valid_bytes,t.band.pi_bytes) for t in p.transfers)
            if equivalent[sig] and not result["fitted_trial"] and not cart_policy:
                streams[i] = name,p,owner
                for group in groups.values():
                    if group["id"].endswith(".bypass") and tuple(
                            (r["role"],r["valid_bytes"],r["pi_bytes"]) for r in group["requests"]) == sig:
                        result["early_masks"][group["id"]] = sorted(
                            joint_ring.advanced_ordinals(group["actions"]))
    emitted = replay(streams)
    ticks = emitted.verify(emitted.witness)
    if not result["lower_bound"] <= ticks <= result["ticks"]:
        raise ValueError("lowered controller outside certified interval")
    for switch in edges+cuts:
        for arm,issue in switch.launch:
            if emitted.witness[arm].end != emitted.witness[issue].start:
                raise ValueError("controller delayed automatic launch")
    resources = {e.id:e.resources for e in token.model.graph.events}
    by_rail = {}
    for key,stamp in token.witness.items():
        if stamp.start == stamp.end:
            continue
        for rail in resources[key]:
            by_rail.setdefault(rail, []).append(key)
    for rail, keys in by_rail.items():
        for prior, key in cp.fifo_pairs(keys, token.witness, cuts if rail=="cpu" else ()):
            if emitted.witness[key].start < emitted.witness[prior].end:
                raise ValueError("controller changed fixed resource order")
    score = ticks + result["correction"]
    if score < result["score_bound"]:
        raise ValueError("lowered controller violates the fitted score bound")
    result.update(solver_ticks=result["ticks"],ticks=ticks,score=score,
                  gap=(score-result["score_bound"])/score if score else 0,
                  stamps=[(emitted.witness[e.id].start,emitted.witness[e.id].end)
                          for e in token.model.graph.events])
    coverage = cut_coverage(emitted)
    counts = Counter(row["status"] for row in coverage.values())
    if cpu_services:
        result["cpu_calibration"] = {k:cpu_services[k] for k in
                                     ("schema","rom_zhash","position","evidence")}
        if "expert_cpu" in cpu_services:
            extra = cpu_services["expert_cpu"]
            result["cpu_calibration"]["expert"] = dict(schema=extra["schema"],
                calls=len(extra["events"]), ticks=sum(r["ticks"] for r in extra["events"].values()))
    result.update(cut_counts=counts,
                  unpriced_services=[row["operation"] for row in coverage.values()
                                     if row["status"] == "unknown"],
                  events=len(token.model.graph.events),reservations=len(token.reservations),
                  packed_logical_accesses=packed_accesses(emitted),
                  resources=Counter(r for e in token.model.graph.events for r in e.resources),
                  waves=len(token.cuts),unpriced_fences=counts["unknown"],layouts=len(layouts),
                  application_count=len(edges)+len(cuts),
                  scope="admitted warm token, fixed traffic and FIFO resources, inclusive SP",
                  offered_boundaries=len(cuts))
    return result


def lower(config, bundle, inputs, timed, audit, *, seconds, out=None, handoffs=None, cart_policy=None,
          cpu_services=None):
    """Emit controller tables in a new directory or refine a fresh search."""
    from token_mixed import calibrated
    from whole_queue_v6 import compile_credit
    from joint_ring_v8 import lower_pages
    from joint_placement_v8 import load as placement
    import joint_whole_schedule
    root = bundle.parent
    desc = json.loads(bundle.read_text())
    paths = {k:(root/v).resolve() for k,v in desc["inputs"].items()}
    outputs = ("placement","whole-schedule","mixed-issue-plan")
    if out is None and any(paths[k].parent != root.resolve() for k in outputs):
        raise ValueError("refinement requires private generated plan tables")
    policy,whole,mixed = (json.loads(paths[k].read_text()) for k in outputs)
    report = search(config,bundle,seconds=seconds,handoffs=handoffs,cart_policy=cart_policy,
                    cpu_services=cpu_services)
    layout = tuple(map(tuple,whole["layout"]))
    if tuple(map(tuple,report["selected_layout"])) != layout:
        raise ValueError("new layout requires dense rebinding")
    groups = {g["id"]:g for g in whole["groups"]}
    if handoffs:
        whole["matrix_handoffs"] = report["handoffs"]
        if handoffs in ("attention","attention-control"):
            whole["matrix_output"] = True
        else:
            whole.pop("matrix_output", None)
    depth = int(audit["candidate"].split("/")[-1])
    masks = report["early_masks"]
    old = {k:groups[k]["actions"] for k in masks}
    compile_credit(inputs,layout,calibrated(timed)[1],groups,depth,early_masks=masks)
    if cart_policy:
        from cart_pages_v6 import bind_groups, bounds
        whole["rolling_pages"] = report["rolling_pages"]
        whole["rolling_domain"] = bounds(json.loads(config.read_text())["rolling_domain"])
        bind_groups(groups,report["rolling_pages"],report["cart_order"],report["cart_score"])
    policy["groups"] = [groups[g["id"]] if g["id"] in masks else g for g in policy["groups"]]
    controller = Path(__file__).resolve().parent.parent/"tinybrain"/"v8_image_c_roll.h"
    _, cart,_ = lower_pages(controller.read_text(),placement(paths["placement"],description=inputs.description),
                           whole.get("rolling_pages"), **whole.get("rolling_domain",{}))
    _,document,_,_ = joint_whole_schedule.load(whole,mixed,inputs.description,cart)
    report["changed"] = [k for k in masks if old[k] != groups[k]["actions"]]
    if out is not None:
        # Rebase the linker map with the mixed plan when exporting a new bundle.
        linked = paths["mixed-issue-plan"].parent / document["linked"]
        document["linked"] = os.path.relpath(linked, out)
        out.mkdir(parents=True)
        root = out
        for key in outputs:
            paths[key] = out/(key+".json")
        desc["inputs"] = {k:os.path.relpath(p,out) for k,p in paths.items()}
        for key in ("binding", "workload"):
            if key in desc:
                desc[key] = os.path.relpath(bundle.parent/desc[key], out)
    for key,doc in zip(outputs,(policy,whole,document),strict=True):
        paths[key].write_text(json.dumps(doc,indent=2)+"\n")
    with (root/"token-solution.json").open("x") as stream:
        json.dump(report,stream)
    audit["whole_token"] = {k:v for k,v in report.items() if k not in ("stamps","early_masks")}
    audit["whole_token"]["advanced_by_layer"] = {k:len(v) for k,v in masks.items()}
    if out is not None:
        from planner_build import options
        options(out/"bundle.json",config=desc)
        (out/"search.json").write_text(json.dumps(audit,indent=2)+"\n")
        (out/"bundle.json").write_text(json.dumps(desc,indent=2)+"\n")
    return report


def refine(config, bundle, out, seconds, handoffs=None, cart_policy=None, cpu_services=None):
    """Reoptimize issue order against an existing physical search, keeping its layout."""
    from token_inputs import TokenInputs
    from planner_build import options
    options(bundle)
    spec = json.loads(config.read_text())
    audit = json.loads((bundle.parent/"search.json").read_text())
    timed = config.parent/spec["timed"]
    document = json.loads(bundle.read_text())
    binding = bundle.parent/document["binding"] if "binding" in document else config.parent/spec["binding"]
    inp = TokenInputs.deployed(timed,config.parent/spec["lane"],routes=(),
                              landing_count=2,offsets=None,binding=binding)
    return lower(config,bundle,inp,timed,audit,seconds=seconds,out=out,handoffs=handoffs,
                 cart_policy=cart_policy,cpu_services=cpu_services)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seconds",type=float,default=15)
    parser.add_argument("--refine",action="store_true",help="emit a new derived build bundle")
    parser.add_argument("--cpu-services",type=Path,help="emulated CPU service receipt for the input bundle")
    parser.add_argument("--expert-services",type=Path,help="expert companion to the same retirement capture")
    parser.add_argument("--cart-policy",choices=("control","solve"))
    parser.add_argument("--handoffs",choices=("control","solve","attention","attention-control"))
    args = parser.parse_args()
    services = json.loads(args.cpu_services.read_text()) if args.cpu_services else None
    if args.expert_services:
        if not services or services["schema"] != "tick-retirement-cpu-v1":
            parser.error("--expert-services requires --cpu-services with the matching retirement capture")
        services["expert_cpu"] = json.loads(args.expert_services.read_text())
    if args.refine:
        result = refine(args.config,args.bundle,args.output,args.seconds,args.handoffs,args.cart_policy,services)
    else:
        result = search(args.config,args.bundle,seconds=args.seconds,handoffs=args.handoffs,
                        cart_policy=args.cart_policy,cpu_services=services)
        with args.output.open("x") as stream:
            json.dump(result,stream)
    del result["stamps"]
    print(json.dumps(result))


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
