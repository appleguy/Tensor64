"""One observed N1 token. Only the current visit is passed to admission."""
import json
from pathlib import Path
import sys
from codesign.planner import build, shape, timing
from codesign.tick_e2e import shape_placement as sp, model_description as md
from codesign.tick_e2e.joint_residency import CatalogSpan


def inputs(s, slots):
    groups, geometry, values = [], {}, {}
    image = s.manifest["export_sha256"]
    stride = timing.SLOT
    for i, layer in enumerate(shape.LAYERS):
        catalog = [o for o in s.obj.values() if o.kind == "expert" and o.name.startswith(layer+".")]
        if i == 0:
            count = len(catalog)
        size, = {o.bytes for o in catalog}
        if len(catalog) != count or size > stride or (stride-size)%32:
            raise ValueError("incompatible expert slot geometry")
        # Physical cuts subdivide a single assembly extent. Do not issue this template.
        ref = next(o for o in catalog if len(shape.transfers(o)) == 1)
        span = CatalogSpan(ref.name, image, "expert", size, ref.pieces[0][0])
        groups.append((i, layer, size, [md.Packet(ref.name, span, 0, ("pair",), "route")]))
        guard = (stride-size)//2
        geometry[i] = dict(alignment=16, guard_before=guard, guard_after=guard)
        # Symmetric diminishing rank prior, independent of the saved visits.
        values[i] = [size*k for k in range(shape.TOPK,0,-1)]
    doc = dict(schema="tick-model-v1", image=image, architecture="n1",
               layers=len(groups), experts=count, top_k=shape.TOPK)
    model = sp.describe(doc, groups, geometry)
    if slots <= 2:
        raise ValueError("reserve two transient pair operands")
    end = (slots-2)*stride
    grant = dict(address_space="rdram", publication="admitted_visit",
                 windows=[[0,end]], exclusions=[])
    transient = [[a+guard,a+stride-guard] for a in (end,end+stride)]
    return model, grant, values, transient


def admit(s, plan, v, route, owners):
    """owners is the acknowledged map scoped to this image and token."""
    model, placement = plan["model"], plan["placement"]
    if not 0 <= v < shape.SITES or model["image"] != s.manifest["export_sha256"]:
        raise ValueError("visit outside admitted image")
    if len(set(owners.values())) != len(owners):
        raise ValueError("duplicate slot owner")
    for name, slot_id in owners.items():
        if (type(slot_id) is not int or not 0 <= slot_id < len(placement["slots"])
                or name not in s.obj or s.obj[name].kind != "expert"
                or not name.startswith(placement["slots"][slot_id]["group"]+".x")):
            raise ValueError("owner outside layer")
    i = v % model["layers"]
    layer = shape.LAYERS[i]
    ids = placement["layers"][i]["slots"]
    if v < model["layers"] and set(ids).intersection(owners.values()):
        raise ValueError("initial fill would overwrite carry")
    if (len(route)!=model["top_k"] or len(set(route))!=len(route) or
            any(type(k) is not int or not 0<=k<model["experts"] for k in route)):
        raise ValueError("invalid current admission")
    rows, actions, request = [], [], 0
    for rank, expert in enumerate(route):
        obj = f"{layer}.x{expert}"
        hit = obj in owners
        slot = owners.get(obj)
        if v < model["layers"] and rank < len(ids):
            slot = ids[rank]
        extent = placement["slots"][slot]["payload"] if slot is not None else plan["transient"][rank%2]
        base, end = extent
        consumer = build.key_pair(0, (v*len(route)+rank)//2+1)
        fragments, packets, offset = [], [], 0
        for source, n in shape.transfers(s.obj[obj]):
            b = CatalogSpan(str(request),model["image"],obj,n,source)
            packets.append(md.Packet(str(request),b,offset,(str(consumer),),"route"))
            fragments.append(dict(request=request, source=source, bytes=n, offset=offset))
            offset += n
            request += 1
        md.layout(model, packets, end-base)
        rows.append(dict(object=obj, rank=rank, base=base, slot=slot, hit=hit,
                         retain=slot is not None, consumer=consumer, fragments=fragments))
        if rank%2:
            pair = rows[-2:]
            for x in pair:
                if not x["hit"]:
                    for f in x["fragments"]:
                        j = f["request"]
                        actions.extend([[j,op,j,j] for op in ("PI_ISSUE","PI_JOIN_RESTORE")])
            for op in ("USE","RELEASE"):
                for x in pair:
                    for f in x["fragments"]:
                        j = f["request"]
                        actions.append([j,op,j,j])
    return dict(visit=v,layer=i,objects=rows,actions=actions,
                handback=ids if v+model["layers"]>=shape.SITES else [])


def compile_token(s, routes, slots):
    model, grant, values, transient = inputs(s, slots)
    placement, audit = sp.compile_slots(model, grant, values)
    plan = dict(model=model,grant=grant,placement=placement,transient=transient,
                arena=[0,slots*timing.SLOT],visits=[],status=audit["status"])
    owners = {}
    for v, route in enumerate(routes):
        visit = admit(s,plan,v,route,owners)
        plan["visits"].append(visit)
        # Success branch only. Failed joins/consumers never publish or hand back.
        for x in visit["objects"]:
            if x["retain"]:
                owners[x["object"]] = x["slot"]
        owners = {k:a for k,a in owners.items() if a not in visit["handback"]}
    if owners or len(plan["visits"]) != shape.SITES:
        raise ValueError("incomplete token")
    return plan


def main(root):
    s = shape.Shape()
    first = shape.routes()[0][0]
    for name, slots in (("pass_n1",68),("pass_n1_tight",34)):
        p = compile_token(s,first["visits"],slots)
        out = root/(name+".json")
        if out.exists():
            if json.loads(out.read_text()) != p:
                raise ValueError("different output")
        else:
            with out.open("x") as stream:
                json.dump(p,stream,separators=(",",":"))
        print(name, first["pos"], p["status"],len(p["placement"]["slots"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
