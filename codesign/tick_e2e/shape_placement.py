"""Adapter-neutral retained-object producer for tick-placement-v1."""
from dataclasses import dataclass
from codesign.tick_e2e import joint_placement as jp, model_description as md


def describe(doc, groups, geometry):
    """groups supplies (layer, group, payload size, ordered Packet tuple).
    Geometry is a binding from the caller, separate from the backing model.
    """
    md.check_model(doc)
    model = {k: doc[k] for k in ("schema", "architecture", "image", "layers", "experts", "top_k")}
    if 'routing' in doc:
        model['routing'] = doc['routing']
    layers = []
    for i, group, size, packets in groups:
        md.layout(doc, packets, size)
        if not 0 <= i < doc["layers"] or any(x["layer"] == i for x in layers):
            raise ValueError("invalid layer")
        extents = []
        for p in packets:
            b = p.band
            extents.append(dict(role=b.role, row=getattr(b, "row", p.offset), offset=p.offset,
                                valid_bytes=b.valid_bytes, padded_bytes=max(b.pi_bytes, b.sd_bytes),
                                pi_bytes=b.pi_bytes))
        layers.append(dict(layer=i, group=group, payload_bytes=size, experts=doc["experts"],
                           request_extents=extents, **geometry[i]))
    return dict(model, expert_layers=layers)


def _inputs(model, grant, values):
    md.check_model(model)
    windows = [dict(id=f"w{i}", start=a, end=b) for i, (a, b) in enumerate(grant["windows"])]
    pools = []
    dense = model.get('routing') == 'dense'
    for x in model["expert_layers"]:
        i = x["layer"]
        v = tuple(values[i])
        if type(i) is not int or not 0 <= i < model['layers'] or x['experts'] != model['experts']:
            raise ValueError('layer differs from model')
        if len(v) > (1 if dense else x["experts"]) or any(type(y) is not int for y in v):
            raise ValueError("rank prices outside admission")
        cursor = 0
        for e in sorted(x["request_extents"], key=lambda e: e["offset"]):
            if e["offset"] != cursor or not 0 < e["valid_bytes"] <= e["pi_bytes"] <= e["padded_bytes"]:
                raise ValueError("packet alias, gap or truncation")
            cursor += e["padded_bytes"]
        if not cursor or cursor != x["payload_bytes"]:
            raise ValueError("incomplete retained object")
        pools.append(jp.Pool(f"l{i}", cursor, x["alignment"], x["guard_before"], x["guard_after"], v))
    return tuple(pools), windows


def _export(model, grant, pools, counts, addr, prefixes=None):
    layers, slots = [], []
    for x, p, n in zip(model["expert_layers"], pools, counts, strict=True):
        ids = []
        for rank in range(n):
            key = f"{p.name}s{rank}"
            start = addr[key]
            packets = x["request_extents"]
            cut = len(packets) if prefixes is None else prefixes[key]
            end = start + (p.size if cut == len(packets) else packets[cut]["offset"])
            ids.append(len(slots))
            slots.append(dict(id=len(slots), group=x["group"], payload=[start, end],
                              guard_before=start-p.before, guard_after=end, key=key,
                              rank=None if model.get("routing") == "dense" else rank,
                              allocation=[start-p.before, end+p.after], request_extents=x["request_extents"],
                              lifetime=dict(acquire="fill", ready="all_ack", release="handback")))
            if cut != len(packets):
                slots[-1]["resident_packets"] = cut
        layers.append(dict(layer=x["layer"], slots=ids))
    return dict({k:model[k] for k in ('routing',) if k in model},
                schema="tick-placement-v1", address_space=grant["address_space"],
                packed_image=model["image"], publication=grant["publication"],
                windows=grant["windows"], exclusions=grant["exclusions"], layers=layers, slots=slots)


@dataclass(frozen=True)
class PrefixTiming:
    """A legal service schedule and its extra, simultaneously live staging payloads.

    miss_ticks covers all requests in one decision with no retained hits.
    saved[layer][cut] is per hit. setup[layer][cut] is charged once per
    selected slot, even if the warm path never hits it.
    """
    miss_ticks: int
    saved: dict
    setup: dict
    staging: tuple = ()


def compile_prefixes(model, grant, values, cuts, *, reserved=(), seconds=1, coverage=False,
                     minimum_full=None, avoided_ticks=None, staging=(), profiles=(),
                     decisions=1, scale=1):
    """Jointly select packet-aligned prefixes, rank quotas and guarded homes.

    values are per-rank access frequencies in a common integer scale.
    coverage prioritizes covering more starts, with saved bytes breaking ties.
    Alternatively supply expected stall reduction at each permitted cut.
    Reserved spans include currently bound staging pages outside the slot ABI.
    With profiles, values/scale is expected hits per decision. Maximize
    savings versus the first profile's all-miss cost over the whole horizon.
    """
    from collections import defaultdict
    from ortools.sat.python import cp_model
    from . import window_pack
    pools, windows = _inputs(model, grant, values)
    if coverage and avoided_ticks is not None:
        raise ValueError("choose one prefix objective")
    exclusions = [*grant["exclusions"], *reserved]
    _, ranges, excluded = window_pack._inputs([], windows, exclusions)
    gaps = list(window_pack._gaps(ranges, excluded))
    geometry = {p.spec()[1:] for p in pools}
    if len(geometry) != 1:
        raise ValueError("expected common alignment and guards")
    (align, before, after), = geometry
    if profiles and (staging or avoided_ticks is not None or coverage):
        raise ValueError("timing profiles own staging and benefits")
    if any(type(v) is not int or v < 1 for v in (decisions,scale)) or (
            not profiles and (decisions,scale) != (1,1)):
        raise ValueError("positive scaled horizon requires timing profiles")
    if any(type(n) is not int or n <= 0 for row in [staging, *(p.staging for p in profiles)]
           for n in row):
        raise ValueError("invalid staging payload")
    solver_model = cp_model.CpModel()
    sizes = defaultdict(list)
    choices, gains = {}, []
    modes = []
    if profiles:
        for index, profile in enumerate(profiles):
            if type(profile.miss_ticks) is not int or profile.miss_ticks < 0:
                raise ValueError("invalid all-miss cost")
            mode = solver_model.new_bool_var(f"schedule{index}")
            modes.append(mode)
            gains.append((profiles[0].miss_ticks-profile.miss_ticks)*scale*decisions*mode)
            for size in profile.staging:
                sizes[size].append(mode)
        solver_model.add_exactly_one(modes)
    max_bytes = sum(sum(p.values)*p.size for p in pools)
    for x, p in zip(model["expert_layers"], pools, strict=True):
        packets = x["request_extents"]
        ends = sorted(set(cuts[x["layer"]]) | {len(packets)})
        if (any(type(c) is not int or not 1 <= c <= len(packets) for c in ends)
                or any(v < 0 for v in p.values)
                or any(a["offset"] >= b["offset"] for a,b in zip(packets, packets[1:]))):
            raise ValueError("invalid packet prefix or rank value")
        previous = p.size
        floor = 0 if minimum_full is None else minimum_full[x["layer"]]
        if type(floor) is not int or not 0 <= floor <= len(p.values):
            raise ValueError("invalid full-slot minimum")
        for r, weight in enumerate(p.values):
            key = f"{p.name}s{r}"
            row = {}
            for cut in ends:
                size = p.size if cut == len(packets) else packets[cut]["offset"]
                bit = solver_model.new_bool_var(f"{key}p{cut}")
                row[cut] = (size, bit)
                sizes[size].append(bit)
                benefit = size + (max_bytes+1 if coverage else 0)
                if avoided_ticks is not None:
                    benefit = avoided_ticks[x["layer"]][cut]
                    if type(benefit) is not int or benefit < 0:
                        raise ValueError("invalid prefix benefit")
                if profiles:
                    alternatives = []
                    for index, profile in enumerate(profiles):
                        saved = profile.saved[x["layer"]][cut]
                        setup = profile.setup[x["layer"]][cut]
                        if type(saved) is not int or type(setup) is not int or setup < 0:
                            raise ValueError("invalid hit or setup cost")
                        active = bit
                        if len(profiles) > 1:
                            active = solver_model.new_bool_var(f"{key}p{cut}m{index}")
                            solver_model.add(active <= modes[index])
                            alternatives.append(active)
                        gains.append((weight*decisions*saved - scale*setup)*active)
                    if alternatives:
                        solver_model.add(sum(alternatives) == bit)
                else:
                    gains.append(weight * benefit * bit)
            choices[key] = row
            solver_model.add(sum(b for _, b in row.values()) <= int(weight > 0))
            selected = sum(s*b for s,b in row.values())
            solver_model.add(selected <= previous)
            if r < floor:
                solver_model.add(selected == p.size)
            previous = selected
    for size in staging:
        sizes[size].append(1)
    capacity = max((len(p.staging) for p in profiles),default=len(staging))
    cells = jp._cell_counts(solver_model, gaps, {s:sum(v) for s,v in sizes.items()},
                            len(choices)+capacity, align, before, after)
    solver_model.maximize(sum(gains))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(solver_model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise window_pack.SearchLimit(solver.status_name(status))
    chosen, pending, specs, addresses = {}, defaultdict(list), [], {}
    for key, row in choices.items():
        for cut, (size, bit) in row.items():
            if solver.value(bit):
                chosen[key] = cut
                pending[size].append(key)
                specs.append(dict(id=key, size=size, alignment=align,
                                  guard_before=before, guard_after=after))
    timing = {}
    if profiles:
        index, = (i for i,mode in enumerate(modes) if solver.value(mode))
        profile = profiles[index]
        staging = profile.staging
        cold = warm = 0
        for x,p in zip(model["expert_layers"],pools,strict=True):
            for r,weight in enumerate(p.values):
                cut = chosen.get(f"{p.name}s{r}")
                if cut is not None:
                    cold += profile.setup[x["layer"]][cut]
                    warm += weight*profile.saved[x["layer"]][cut]
        total = cold*scale + decisions*(profile.miss_ticks*scale-warm)
        if solver.value(sum(gains)) != profiles[0].miss_ticks*decisions*scale-total:
            raise ValueError("horizon objective differs from selected cuts")
        timing = dict(profile_index=index, decisions=decisions, scale=scale, setup_ticks=cold,
                      warm_scaled_ticks=profile.miss_ticks*scale-warm,total_scaled_ticks=total)
    for i, size in enumerate(staging):
        key = f"stage{i}"
        pending[size].append(key)
        specs.append(dict(id=key, size=size, alignment=align, guard_before=before, guard_after=after))
    for j,(lo,_,_) in enumerate(gaps):
        for size in sizes:
            for _ in range(solver.value(cells[size,j])):
                start = ((lo+before+align-1)//align)*align
                addresses[pending[size].pop()] = start
                lo = start + size + after
    window_pack.validate(specs, windows, exclusions, addresses)
    quotas = [sum(f"{p.name}s{r}" in chosen for r in range(len(p.values))) for p in pools]
    plan = _export(model, grant, pools, quotas, addresses, chosen)
    pages = [(addresses[f"stage{i}"],size) for i,size in enumerate(staging)]
    return plan, dict(status=solver.status_name(status), quotas=quotas, coverage=coverage,
                      extra_staging=pages,
                      reserved=reserved, score=solver.value(sum(gains)),
                      bound=solver.best_objective_bound, **timing)


def unpack(doc):
    counts = tuple(len(x["slots"]) for x in doc["layers"])
    addresses = {f'l{x["layer"]}s{r}': doc["slots"][k]["payload"][0]
                 for x in doc["layers"] for r, k in enumerate(x["slots"])}
    return counts, addresses


def check(model, grant, values, doc):
    pools, windows = _inputs(model, grant, values)
    q, a = unpack(doc)
    score = jp.verify(pools, q, windows, grant["exclusions"], a)
    if _export(model, grant, pools, q, a) != doc:
        raise ValueError("slot record differs from admitted layout")
    return score


def compile_slots(model, grant, values, *, incumbent=None, pin=False, **limits):
    pools, windows = _inputs(model, grant, values)
    seed = ((0,) * len(pools), {}) if incumbent is None else unpack(incumbent)
    if incumbent is not None:
        expected = _export(model, grant, pools, *seed)
        for k in expected:
            if k != "slots" and incumbent[k] != expected[k]:
                raise ValueError("control outside identity or grant")
        if len(expected["slots"]) != len(incumbent["slots"]) or any(
                any(b[k] != v for k, v in a.items())
                for a, b in zip(incumbent["slots"], expected["slots"])):
            raise ValueError("control slot differs from model")
    if pin:
        q, a = seed
        audit = dict(status="pinned", selected=jp.verify(pools, q, windows, grant["exclusions"], a))
    else:
        q, a, audit = jp.solve(pools, seed, windows, grant["exclusions"], **limits)
    doc = _export(model, grant, pools, q, a)
    if check(model, grant, values, doc) != audit["selected"]:
        raise ValueError("objective mismatch")
    return doc, audit

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
