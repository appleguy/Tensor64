"""Adapter-neutral retained-object producer for tick-placement-v1."""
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


def _export(model, grant, pools, counts, addr):
    layers, slots = [], []
    for x, p, n in zip(model["expert_layers"], pools, counts, strict=True):
        ids = []
        for rank in range(n):
            key = f"{p.name}s{rank}"
            start = addr[key]
            end = start + p.size
            ids.append(len(slots))
            slots.append(dict(id=len(slots), group=x["group"], payload=[start, end],
                              guard_before=start-p.before, guard_after=end, key=key,
                              rank=None if model.get("routing") == "dense" else rank,
                              allocation=[start-p.before, end+p.after], request_extents=x["request_extents"],
                              lifetime=dict(acquire="fill", ready="all_ack", release="handback")))
        layers.append(dict(layer=x["layer"], slots=ids))
    return dict({k:model[k] for k in ('routing',) if k in model},
                schema="tick-placement-v1", address_space=grant["address_space"],
                packed_image=model["image"], publication=grant["publication"],
                windows=grant["windows"], exclusions=grant["exclusions"], layers=layers, slots=slots)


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
