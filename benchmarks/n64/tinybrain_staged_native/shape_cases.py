"""Small real descriptor bindings. The adapters own addresses and service assumptions."""
import json
from pathlib import Path
from codesign.tick_e2e.model_description import Packet
from codesign.tick_e2e.joint_residency import CatalogSpan
from codesign.tick_e2e.shape_placement import describe, compile_slots


def read(path):
    return json.loads(path.read_text())


def emit(root, name, data):
    target = root / (name + ".json")
    if target.exists() or target.is_symlink():
        if read(target) != data:
            raise ValueError(f"changed output {target}")
    else:
        with target.open("x") as out:
            json.dump(data, out, indent=2)
            out.write("\n")


def n1(root):
    doc = read(root / "description_n1.json")
    visit = read(root / "model_n1.json")["jg_n1_serial"]
    first = visit["fragments"][0]
    obj = first["object"]
    spec = doc["catalog"][obj]
    packets = []
    for f, x in zip(spec["packets"], (r for r in visit["fragments"] if r["load"] == first["load"]), strict=True):
        if any(x[k] != v for k, v in f.items()) or x["object"] != obj:
            raise ValueError("observed PI fragment differs from catalog")
        b = CatalogSpan(x["id"], doc["image"], obj, f["bytes"], f["source"])
        packets.append(Packet(x["id"], b, f["offset"], tuple(x["users"]), "route"))
    size = spec["payload_bytes"]
    start, end = visit["pool"][first["ram"]]
    if start + size != end:
        raise ValueError("assembly does not match the observed pool")
    model = describe(doc, [(0, obj, size, packets)],
                     {0: dict(alignment=8, guard_before=0, guard_after=0)})
    grant = dict(address_space="rdram", publication="admitted_visit", exclusions=[], windows=[[start, end]])
    values = {0: [size]}  # one hypothetical avoided reload in bytes
    emit(root, "shape_other_model", model)
    for suffix, g in (("", grant), ("_tight", dict(grant, windows=[[start, end-1]]))):
        plan, audit = compile_slots(model, g, values)
        emit(root, "shape_other"+suffix+"_grant", g)
        emit(root, "shape_other"+suffix, plan)
        print("N1"+suffix, obj, audit)
    return model, grant, values


def v6_model(doc, binding):
    from description_v8 import matrix_band
    groups = []
    for x in doc["expert_layers"]:
        i = x["layer"]
        packets = []
        for item in x["packets"]:
            role = item["role"]
            key = f'{role}.{item["row"]}'
            band = matrix_band(doc, x["roles"][role], i, role, 0, item["index"], key)
            if band.row != item["row"]:
                raise ValueError("role row mismatch")
            packets.append(Packet(key, band, item["offset"], ("use",), "route"))
        groups.append((i, x["group"], x["payload_bytes"], packets))
    return describe(doc, groups, {i: binding for i, *_ in groups})


def prices(model, history):
    # Frozen historical service only. Do not inspect evaluation routes.
    phases = history["phases"][2:]
    service = sum(p["operators"][op]["sd"] for p in phases for op in ("gate", "down"))
    volume = sum(p["resident_expert"]["bypass_bytes"] for p in phases)
    ranks = range(model["top_k"], 0, -1)
    return {x["layer"]: [round(service * x["payload_bytes"] * r / (volume * sum(ranks)))
                         for r in ranks] for x in model["expert_layers"]}


def v6(root, scores):
    from description_v8 import load_description
    doc = load_description(root / "description_v8.json")
    control = read(root / "placement.json")
    grant = {k: control[k] for k in ("windows", "exclusions", "address_space", "publication")}
    model = v6_model(doc, read(root / "shape_v6_binding.json"))
    capture, = read(scores / "JOINT-GUEST-SCORE.json")["captures"].values()
    values = prices(model, capture["result"])
    emit(root, "shape_v6_model", model)
    emit(root, "shape_v6_grant", grant)
    reduced = dict(grant, windows=grant["windows"][:-1])
    emit(root, "shape_v6_tight_grant", reduced)
    for name, g, seed, pin in (("shape_v6", grant, control, True),
                               ("shape_v6_best", grant, control, False),
                               ("shape_v6_tight", reduced, None, False)):
        plan, audit = compile_slots(model, g, values, incumbent=seed, pin=pin)
        print(name, [len(x["slots"]) for x in plan["layers"]], audit)
        emit(root, name, plan)
    return doc, model, grant, values


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
