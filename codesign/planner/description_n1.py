"""Geometry of the first N1 expert visit. No route, timing or RAM commitment."""
from pathlib import Path
import json
import sys

if __package__:
    from . import shape
else:
    import shape


def project(s):
    layer = shape.LAYERS[0]
    experts = {}
    for name, obj in s.obj.items():
        if obj.kind == "expert" and name.startswith(layer + "."):
            fragments = []
            offset = 0
            for source, size in shape.transfers(obj):
                fragments.append(dict(source=source, offset=offset, bytes=size))
                offset += size
            if offset != obj.bytes:
                raise ValueError("incomplete N1 backing")
            experts[name] = dict(payload_bytes=offset, packets=fragments)
    return dict(schema="tick-model-v1", architecture="n1", image=s.manifest["export_sha256"],
                layers=len(shape.LAYERS), experts=len(experts), top_k=shape.TOPK,
                visits=shape.SITES, layer=layer, loads_per_user=2, catalog=experts)


def description(s, path=None):
    expected = project(s)
    if path is None:
        return expected
    supplied = json.loads(Path(path).read_text())
    if json.dumps(expected, sort_keys=True) != json.dumps(supplied, sort_keys=True):
        raise ValueError("N1 description differs from Flow catalog")
    return supplied


def bind(doc, graph, identity, descriptors, prices, source):
    from codesign.tick_e2e import model_description as md
    from codesign.tick_e2e.joint_residency import CatalogSpan
    packets, loads, services, meta = [], {}, {}, {}
    for d in descriptors:
        key, obj = d["id"], d["object"]
        f = doc["catalog"][obj]["packets"][d["part"]]
        if any(d[k] != f[k] for k in ("source", "offset", "bytes")):
            raise ValueError("Flow fragment differs from admitted layout")
        name = f'{obj}@{f["offset"]}+{f["bytes"]}'
        band = CatalogSpan(name, doc["image"], obj, f["bytes"], f["source"])
        p = md.Packet(key, band, f["offset"], d["users"], "route")
        packets.append(p)
        loads.setdefault(obj, []).append(p)
        for user in p.users:
            meta.setdefault(user, {}).setdefault("fragments", {})[key] = d
        services[key] = None, source.event_prices[key], source.event_prices[d["gap"]]
    for obj, group in loads.items():
        md.layout(doc, group, doc["catalog"][obj]["payload_bytes"])
    return md.bind(doc, identity, graph, packets, prices=prices, services=services, bindings=meta)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        json.dump(project(shape.Shape()), out, indent=2)

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
