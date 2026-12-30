"""Solve an admitted token offline. Export only shape-indexed guest decisions."""
import json
import os
from pathlib import Path
from collections import Counter, defaultdict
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


def prefill_retention(policy, model, prompt):
    """Choose quotas from an observed prompt profile, without decode admissions."""
    from codesign.tick_e2e import whole_selection
    from fractions import Fraction
    from math import lcm
    plan = policy["placement"]
    rule = policy["placement_rule"]
    if (rule["tie"] != "lower_id" or plan["packed_image"] != model["image"]
            or rule != whole_selection.bind(policy, model["experts"])):
        raise ValueError("incompatible prefill placement")
    n = model["experts"]
    width = model["top_k"]
    counts = [Counter() for _ in range(model["layers"])]
    for layer, ids in prompt:
        if (not 0 <= layer < len(counts) or len(set(ids)) != len(ids) or len(ids) != width
                or any(not 0 <= e < n for e in ids)):
            raise ValueError("invalid prompt admission")
        counts[layer].update(ids)
    classes, costs = [], []
    for layer, (fan, shape) in enumerate(zip(counts, model["expert_layers"], strict=True)):
        if not fan or shape["layer"] != layer:
            raise ValueError("incomplete prefill profile")
        size = shape["payload_bytes"]
        classes.append((shape["group"], size))
        # The final layer can see fewer prompt positions. Price each layer
        # per position so last-position pruning does not erase its value.
        positions = sum(fan.values()) // width
        scores = sorted(fan.values(), reverse=True)
        costs.append([Fraction(size * v, positions) for v in (scores + [0]*width)[:width]])
    scale = lcm(*(c.denominator for row in costs for c in row))
    weights = [[int(c*scale) for c in row] for row in costs]
    old = rule["quotas"]
    quotas = cp.retained_prefixes(classes, old, weights)
    pools = defaultdict(list)
    kept = []
    for layer, row in enumerate(plan["layers"]):
        slots = [plan["slots"][i] for i in row["slots"]]
        kept.append(slots[:quotas[layer]])
        pools[classes[layer]].extend(slots[quotas[layer]:])
    layers, slots = [], []
    for layer, keep in enumerate(kept):
        while len(keep) < quotas[layer]:
            keep.append(pools[classes[layer]].pop())
        layers.append(dict(layer=layer, slots=list(range(len(slots), len(slots)+len(keep)))))
        for rank, slot in enumerate(keep):
            slots.append(dict(slot, id=len(slots), key=f"l{layer}s{rank}", rank=rank))
    def expected(q):
        return float(sum(sum(row[:k]) for row,k in zip(costs,q,strict=True)))
    audit = dict(original=old, selected=quotas, positions=[sum(c.values())//width for c in counts],
                 expected_saved_bytes=[expected(old), expected(quotas)])
    selected = dict(policy, placement=dict(plan, layers=layers, slots=slots), prefill_retention=audit)
    selected["placement_rule"] = whole_selection.bind(selected, n, rule["tie"])
    return selected


def prefix_costs(model, cuts, service):
    """Conditional savings within an expert. Re-start at every dispatch."""
    from codesign.tick_e2e.prefix_timeline import PacketTime, timeline
    costs = {}
    for shape in model["expert_layers"]:
        layer = shape["layer"]
        packets = shape["request_extents"]
        rows = {}
        for cut in [0,*cuts[layer],len(packets)]:
            jobs = []
            for i,e in enumerate(packets):
                consumer = "down" if e["role"]=="down" else "gate"
                use = service["use"][consumer]
                if i+1 < len(packets) and consumer=="gate" and packets[i+1]["role"]=="down":
                    use += service["use"]["activation"]
                sd = round(e["padded_bytes"]*service["hz"]/service["sd_Bps"])
                pi = round(e["pi_bytes"]*service["hz"]/service["pi_Bps"])
                # The next operator may stage SD, but its PI waits for the fold.
                fence = i>0 and consumer=="down" and packets[i-1]["role"]!="down"
                jobs.append(PacketTime(0 if i<cut else sd, pi, use, fence))
            rows[cut] = timeline(jobs, pages=service["pages"], landings=service["landings"])
        costs[layer] = {k:v["elapsed"] for k,v in rows.items()}
    return costs


def _savings(costs):
    return {i:{k:row[0]-cost for k,cost in row.items()} for i,row in costs.items()}


def packet_placement(description, plan, fanout, protected, *, coverage=False, seconds=1,
                     preserve=False, pair_cuts=False, service=None, staging=(),
                     horizon=None):
    """Price packet cuts from the current prompt only. Keep the PWD0 pages free."""
    from math import lcm
    from codesign.tick_e2e.shape_placement import compile_prefixes, PrefixTiming
    from joint_placement_v8 import _model
    if plan["packed_image"] != description["image"]:
        raise ValueError("wrong packed image")
    grant = {k: plan[k] for k in ("windows", "exclusions", "address_space", "publication")}
    model = _model(description)
    width = model["top_k"]
    positions, cuts = {}, {}
    for shape in model["expert_layers"]:
        layer = shape["layer"]
        shape["experts"] = model["experts"]
        fan = fanout[layer]
        count, rem = divmod(sum(fan), width)
        if (len(fan) != model["experts"] or not count or rem
                or any(type(v) is not int or not 0 <= v <= count for v in fan)):
            raise ValueError("invalid prompt fanout")
        positions[layer] = count
        packets = shape["request_extents"]
        down = next(i for i,e in enumerate(packets) if e["role"]=="down")
        cuts[layer] = [down]
        if pair_cuts:
            if [p["role"] for p in packets[:down]] != ["gate", "up"] * (down//2):
                raise ValueError("gate and up are not paired")
            cuts[layer] = list(range(2, down+1, 2))
    scale = lcm(*positions.values())
    values = {i:[v*(scale//n) for v in sorted(fanout[i], reverse=True)[:width]]
              for i,n in positions.items()}
    floor = {x["layer"]:len(x["slots"]) for x in plan["layers"]} if preserve else None
    modes = []
    if horizon is not None:
        if not service or staging or coverage:
            raise ValueError("horizon planning requires timed base staging")
        # Every admitted expert is a miss in the reference. Service curves
        # depend on the number of scratch pages, even for uncached experts.
        base = service["pages"]
        limit = horizon["max_pages"]
        if not base <= limit <= max(len(x["request_extents"]) for x in model["expert_layers"]):
            raise ValueError("page budget outside the expert pipeline")
        for depth in range(base,limit+1):
            times = prefix_costs(model,cuts,dict(service,pages=depth))
            # The host sensitivity charges one cold premium per short slot.
            # No assertion that a physical prefill delta was caused by it.
            setup = {i:{c:horizon["partial_setup"] if c != max(row) else 0
                        for c in row if c} for i,row in times.items()}
            profile = PrefixTiming(width*sum(row[0] for row in times.values()),
                                   _savings(times), setup, (horizon["page_size"],)*(depth-base))
            if not modes or (profile.saved,profile.miss_ticks) != (modes[-1].saved,modes[-1].miss_ticks):
                modes.append(profile)
    costs = prefix_costs(model, cuts, service) if service and not modes else None
    savings = _savings(costs) if costs else None
    placement, audit = compile_prefixes(model, grant, values, cuts, reserved=protected,
                                        seconds=seconds, coverage=coverage, minimum_full=floor,
                                        avoided_ticks=savings, staging=staging, profiles=modes,
                                        decisions=horizon["decisions"] if modes else 1,
                                        scale=scale if modes else 1)
    if modes:
        depths = [base+len(m.staging) for m in modes]
        service = dict(service,pages=depths[audit["profile_index"]])
        costs = prefix_costs(model,cuts,service)
        savings = _savings(costs)
        audit.update(horizon=horizon, depth_options=depths)
    return dict(placement=placement, audit=dict(audit, scale=scale, positions=positions,
                                               minimum_full=floor, allowed_cuts=cuts,
                                               service=service, savings=savings, costs=costs))


def replay_prefixes(placement, physical, savings=None):
    """Compare immutable pins on observed masks. No rank order or time inferred."""
    waves = physical["waves"]
    pre = {w["layer"]:w for w in waves if w["phase"]==1}
    pins = {}
    for layer in placement["layers"]:
        i = layer["layer"]
        fan = pre[i]["fanout"]
        order = sorted((e for e in range(len(fan)) if fan[e]), key=lambda e:(-fan[e],e))
        baseline = order[:pre[i]["quota"]]
        if (pre[i]["next"][:len(baseline)] != baseline
                or sum(1<<e for e in baseline) != pre[i]["pin"]):
            raise ValueError("observed pin rule differs")
        if len(layer["slots"]) > len(order):
            raise ValueError("missing prefill support")
        pins[i] = {}
        for rank, sid in enumerate(layer["slots"]):
            slot = placement["slots"][sid]
            extents = slot["request_extents"]
            count = slot.get("resident_packets",len(extents))
            size = sum(e["padded_bytes"] for e in extents[:count])
            if (slot["rank"] != rank or not 0 < count <= len(extents)
                    or size != slot["payload"][1]-slot["payload"][0]):
                raise ValueError("incorrect packet reservation")
            ticks = savings[i][count] if savings else 0
            pins[i][order[rank]] = (count, size, count < len(extents), ticks)
    rows = []
    for phase in physical["phases"]:
        current = phase["current"]
        if current["i"] <= 1:
            continue
        observed = [w for w in waves if w["phase"] == current["i"]]
        if sorted(w["layer"] for w in observed) != sorted(pins):
            raise ValueError("incomplete decode masks")
        if any(w["fill"] or w["next"] != pre[w["layer"]]["next"] or w["prior"] != w["next"]
               for w in observed):
            raise ValueError("requires immutable warm pins")
        hits = [item for w in observed for e,item in pins[w["layer"]].items() if w["used"] & (1<<e)]
        old = current["resident_expert"]
        rows.append(dict(phase=current["i"], full=sum(not h[2] for h in hits),
                         partial=sum(h[2] for h in hits), pi_bytes=current["pi_bytes"], pi_calls=current["calls"],
                         sd_calls=current["sd_calls"]+old["hits"]-sum(h[0] for h in hits),
                         sd_bytes=current["sd_bytes"]+old["hit_bytes"]-sum(h[1] for h in hits)))
        if savings:
            rows[-1]["modeled_saved_ticks"] = sum(h[3] for h in hits)
    return rows


def split_search(config, bundle, score, *, seconds, coverage, preserve=False, pair_cuts=False,
                 rate=None, extra_pages=0, decisions=None, partial_setup=0, max_pages=None):
    """Export a slot proposal separately from the full-slot guest build."""
    def read(p):
        return json.loads(p.read_text())
    paths = read(bundle)["inputs"]
    model, policy, whole = (read(bundle.parent/paths[k]) for k in
                            ("model-description","placement","whole-schedule"))
    shape = read(config)["rolling_domain"]["shape"]
    reserved = [[a-shape["guard_before"],a+shape["payload_bytes"]+shape["guard_after"]]
                for a in whole["rolling_pages"]]
    physical = read(score)["physical"]
    fans = {w["layer"]:w["fanout"] for w in physical["waves"] if w["phase"] == 1}
    service = None
    steps = [p["current"] for p in physical["phases"] if p["current"]["i"]>1]
    if extra_pages < 0 or (extra_pages and rate is None):
        raise ValueError("extra pages require a timing sensitivity")
    if rate is not None:
        if rate <= 0:
            raise ValueError("expected positive SD bytes/sec")
        use = {}
        for role in ("gate","down","activation"):
            ops = [s["operators"][role] for s in steps]
            count = (model["layers"]*model["top_k"]*len(steps) if role=="activation"
                     else sum(op["chunks"] for op in ops))
            use[role] = round(sum(op["wall"]-op["reader"] for op in ops)/count)
        service = dict(hz=physical["hz"], use=use, pages=len(reserved)+extra_pages, landings=2,
                       sd_Bps=rate, pi_Bps=51200000, scope="within_expert_only")
    horizon = None
    if decisions is not None:
        if extra_pages or not service or type(partial_setup) is not int or partial_setup<0:
            raise ValueError("joint timing requires base credits and a nonnegative cold price")
        horizon = dict(decisions=decisions, partial_setup=partial_setup,
                       max_pages=len(reserved) if max_pages is None else max_pages,
                       page_size=shape["payload_bytes"])
    elif partial_setup or max_pages is not None:
        raise ValueError("setup and page budget require a decision horizon")
    result = packet_placement(model, policy["placement"], fans, reserved,
                              coverage=coverage, seconds=seconds, preserve=preserve, pair_cuts=pair_cuts,
                              service=service, staging=[shape["payload_bytes"]]*extra_pages, horizon=horizon)
    savings = result["audit"]["savings"]
    control = savings
    miss_delta = 0
    if result["audit"]["extra_staging"]:
        from joint_placement_v8 import _model
        current_costs = prefix_costs(_model(model),result["audit"]["allowed_cuts"],
                                     dict(service,pages=len(reserved)))
        control = _savings(current_costs)
        # A different queue depth changes the all-miss reference too.
        miss_delta = model["top_k"] * sum(result["audit"]["costs"][i][0]-row[0]
                                           for i,row in current_costs.items())
        result["audit"]["miss_delta_ticks"] = miss_delta
        result["audit"]["control_savings"] = control
    result["control"] = replay_prefixes(policy["placement"], physical, control)
    for s, actual in zip(steps, result["control"], strict=True):
        if any(s[k] != actual[k] for k in ("sd_bytes","sd_calls")):
            raise ValueError("control prefill replay differs from captured traffic")
    result["projected"] = replay_prefixes(result["placement"], physical, savings)
    if service:
        for s, old, new in zip(steps, result["control"], result["projected"], strict=True):
            delta = miss_delta + old["modeled_saved_ticks"] - new["modeled_saved_ticks"]
            new["modeled_delta_ticks"] = delta
            new["conditional_seconds"] = (s["ticks"]+delta)/service["hz"]
        if horizon:
            audit = result["audit"]
            if decisions == len(steps):
                # Post-solve replay only. Never select cuts from these masks.
                audit["replayed_delta_ticks"] = audit["setup_ticks"]+sum(
                    row["modeled_delta_ticks"] for row in result["projected"])
    return result


def emit_prefix(bundle, proposal, out):
    """Bind the solved slots to an existing linked controller and backing."""
    from codesign.tick_e2e import whole_selection
    from joint_placement_v8 import load
    from joint_ring_v8 import lower_pages
    from planner_build import options
    options(bundle)
    desc = json.loads(bundle.read_text())
    paths = {k:(bundle.parent/v).resolve() for k,v in desc["inputs"].items()}
    policy = json.loads(paths["placement"].read_text())
    model = json.loads(paths["model-description"].read_text())
    whole = json.loads(paths["whole-schedule"].read_text())
    result = json.loads(proposal.read_text())
    if result["audit"].get("extra_staging") or any(
            slot.get("resident_packets",28) not in (16,28) for slot in result["placement"]["slots"]):
        raise ValueError("unlinked staging depth or cold split")
    plan = result["placement"]
    if any(policy["placement"][k] != plan[k] for k in
           ("windows","exclusions","publication","packed_image","address_space")):
        raise ValueError("prefix proposal changed its grant or image")
    selection = policy["selection"]
    key = selection["index"]
    row = selection["rows"][key]
    # The original full-slot price belongs to the control only.
    selection["rows"] = [dict(label=row["label"], windows=row["windows"],
                              slots=len(plan["slots"]), packing="packet-prefix")]
    selection.update(index=0,status=result["audit"]["status"])
    policy["placement"] = plan
    policy["placement_rule"] = whole_selection.bind(policy, model["experts"])
    out.mkdir(parents=True)
    paths["placement"] = out/"policy.json"
    paths["placement"].write_text(json.dumps(policy)+"\n")
    paths["placement-policy"] = out/"placement_policy.inc"
    paths["placement-policy"].write_text(whole_selection.emit(policy["placement_rule"]))
    placed = load(paths["placement"],description=model)
    controller = Path(__file__).resolve().parent.parent/"tinybrain"/"v8_image_c_roll.h"
    lower_pages(controller.read_text(),placed,whole["rolling_pages"],**whole["rolling_domain"])
    desc["inputs"] = {k:os.path.relpath(v,out) for k,v in paths.items()}
    for k in ("workload","binding"):
        if k in desc:
            desc[k] = os.path.relpath(bundle.parent/desc[k],out)
    if "dense_backing" in desc:
        for k in ("manifest","source"):
            desc["dense_backing"][k] = os.path.relpath(bundle.parent/desc["dense_backing"][k],out)
    desc.pop("reference_rom",None)
    target = out/"bundle.json"
    target.write_text(json.dumps(desc,indent=2)+"\n")
    return options(target)[0]


def search(config, bundle, *, seconds=15, runner=remote, handoffs=None, cart_policy=None,
           cpu_services=None, retained=None):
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
                    cpu_services=cpu_services, retained=retained)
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
    if cart_policy:
        # At fixed issue order cart banks carry no calibrated delay. Break
        # ties with simultaneous service on the eager (not solver-idle) trace.
        winner, exposure = cart.select_service_pages(emitted,waves,scores,incumbent=pages)
        result["cart_service"] = exposure
        if winner != pages:
            for i,(name,p,owner) in enumerate(streams):
                if not waves[name].ring:
                    continue
                wave = cart.bind_wave(waves[name],windows[winner])
                key = f"experts.{p.transfers[0].band.layer}.bypass"
                updated,_ = whole_policy.solve_wave(wave,early_mask=result["early_masks"][key])
                streams[i] = name,_retain_results(p,updated),owner
            rebound = replay(streams)
            if rebound.verify(rebound.witness) != ticks or rebound.witness != emitted.witness:
                raise ValueError("cart tie-break changed the eager schedule")
            emitted = rebound
            result.update(rolling_pages=winner,cart_score=asdict(scores[winner]))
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
    demand = [tx for _, stream, _ in emitted.streams for tx in stream.transfers]
    reads = [tx.band for tx in demand if "sd_issue" in tx.events]
    by_role = Counter()
    for band in reads:
        by_role[band.role] += band.sd_bytes
    result["traffic"] = dict(sd_calls=len(reads), sd_bytes=sum(b.sd_bytes for b in reads),
                             pi_calls=len(demand), pi_bytes=sum(tx.band.pi_bytes for tx in demand),
                             sd_bytes_by_role=dict(by_role))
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
          cpu_services=None, optimize_retention=False):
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
    retained = None
    if optimize_retention:
        if out is None or cpu_services or "dense_backing" in desc:
            raise ValueError("retention needs a new bundle before physical rebinding or CPU calibration")
        prompt = ((r["layer"], r["ids"]) for r in inputs.routes if r["phase"] == inputs.prompt_phase)
        policy = prefill_retention(policy, inputs.description, prompt)
        retained = policy["placement"]
        audit["placement_rule"] = policy["placement_rule"]
    report = search(config,bundle,seconds=seconds,handoffs=handoffs,cart_policy=cart_policy,
                    cpu_services=cpu_services,retained=retained)
    if retained is not None:
        report["prefill_retention"] = policy["prefill_retention"]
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
    current_windows = None
    if "rolling_pages" in whole:
        from cart_pages_v6 import page_spans
        current_windows = page_spans(placement(paths["placement"],description=inputs.description),
                                     whole["rolling_pages"],whole.get("rolling_domain"))
    compile_credit(inputs,layout,calibrated(timed)[1],groups,depth,early_masks=masks,
                   current_windows=current_windows)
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


def refine(config, bundle, out, seconds, handoffs=None, cart_policy=None, cpu_services=None,
           optimize_retention=False):
    """Reoptimize issue order against an existing physical search, keeping its layout."""
    from token_inputs import TokenInputs
    from planner_build import options
    options(bundle)
    spec = json.loads(config.read_text())
    audit = json.loads((bundle.parent/"search.json").read_text())
    timed = config.parent/spec["timed"]
    document = json.loads(bundle.read_text())
    binding = bundle.parent/document["binding"] if "binding" in document else config.parent/spec["binding"]
    inp = TokenInputs.deployed(timed,config.parent/spec["lane"],routes=None if optimize_retention else (),
                              landing_count=2,offsets=None,binding=binding)
    return lower(config,bundle,inp,timed,audit,seconds=seconds,out=out,handoffs=handoffs,
                 cart_policy=cart_policy,cpu_services=cpu_services,optimize_retention=optimize_retention)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seconds",type=float,default=15)
    parser.add_argument("--refine",action="store_true",help="emit a new derived build bundle")
    parser.add_argument("--prefill-retention",action="store_true",
                        help="reassign compatible expert slots by prompt-estimated SD bytes")
    parser.add_argument("--split-score",type=Path,help="use physical prompt fanout to plan packet prefixes")
    parser.add_argument("--emit-prefix",type=Path,help="bind a packet-prefix proposal to the input bundle")
    parser.add_argument("--cover-starts",action="store_true",help="prioritize resident prefix starts")
    parser.add_argument("--preserve-full",action="store_true",help="retain all incumbent full-slot ranks")
    parser.add_argument("--pair-cuts",action="store_true",help="explore cuts after each gate/up pair")
    parser.add_argument("--sd-Bps",type=int,help="optimize conditional stall reduction at this SD byte rate")
    parser.add_argument("--extra-pages",type=int,default=0,help="reserve additional hypothetical staging pages")
    parser.add_argument("--cpu-services",type=Path,help="emulated CPU service receipt for the input bundle")
    parser.add_argument("--expert-services",type=Path,help="expert companion to the same retirement capture")
    parser.add_argument("--cart-policy",choices=("control","solve"))
    parser.add_argument("--handoffs",choices=("control","solve","attention","attention-control"))
    args = parser.parse_args()
    if args.emit_prefix:
        if any((args.refine,args.prefill_retention,args.cpu_services,args.expert_services,args.handoffs,
                args.cart_policy,args.cover_starts,args.preserve_full,args.pair_cuts,args.extra_pages,
                args.sd_Bps is not None,args.split_score)):
            parser.error("emit a saved proposal separately from optimization")
        print(json.dumps(emit_prefix(args.bundle,args.emit_prefix,args.output)))
        raise SystemExit
    if args.split_score:
        if args.refine or args.prefill_retention or args.cpu_services or args.expert_services or args.handoffs or args.cart_policy:
            parser.error("split placement is a separate proposal, not a refined guest bundle")
        result = split_search(args.config, args.bundle, args.split_score, seconds=args.seconds,
                              coverage=args.cover_starts, preserve=args.preserve_full, pair_cuts=args.pair_cuts,
                              rate=args.sd_Bps, extra_pages=args.extra_pages)
        with args.output.open("x") as stream:
            json.dump(result,stream,indent=2)
        print(json.dumps(result["projected"]))
        raise SystemExit
    if args.cover_starts or args.preserve_full or args.pair_cuts or args.sd_Bps is not None or args.extra_pages:
        parser.error("packet placement options require --split-score")
    if args.prefill_retention and not args.refine:
        parser.error("--prefill-retention requires --refine")
    services = json.loads(args.cpu_services.read_text()) if args.cpu_services else None
    if args.expert_services:
        if not services or services["schema"] != "tick-retirement-cpu-v1":
            parser.error("--expert-services requires --cpu-services with the matching retirement capture")
        services["expert_cpu"] = json.loads(args.expert_services.read_text())
    if args.refine:
        result = refine(args.config,args.bundle,args.output,args.seconds,args.handoffs,args.cart_policy,services,
                        args.prefill_retention)
    else:
        result = search(args.config,args.bundle,seconds=args.seconds,handoffs=args.handoffs,
                        cart_policy=args.cart_policy,cpu_services=services)
        with args.output.open("x") as stream:
            json.dump(result,stream)
    del result["stamps"]
    print(json.dumps(result))


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
