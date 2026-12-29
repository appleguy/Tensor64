"""Join architecture packet layouts and observed consumers to Tick, before placement."""
from dataclasses import dataclass
from .event_ir import Graph
from .joint_residency import Band, CatalogSpan, Request
from .workload import ModelWorkload


@dataclass(frozen=True)
class Packet:
    key: str
    band: Band | CatalogSpan
    offset: int  # local byte offset inside the assembled object
    users: tuple
    known_after: str


def check_model(doc):
    dense = doc.get("routing") == "dense"
    if (doc["schema"] != "tick-model-v1" or
            type(doc["layers"]) is not int or doc["layers"] <= 0 or
            not all(type(doc[k]) is int for k in ("experts", "top_k")) or
            (dense and (doc["top_k"] or doc["experts"])) or
            (not dense and not 0 < doc["top_k"] <= doc["experts"]) or
            not all(isinstance(doc[k], str) and doc[k] for k in ("image", "architecture"))):
        raise ValueError("invalid model identity or dimensions")


def bind(doc, identity, graph, packets, *, prices, services, bindings=None):
    """One admitted operator slice. No routing, grant creation or price inference."""
    check_model(doc)
    if not isinstance(graph, Graph) or not graph.complete:
        raise ValueError("incomplete operator graph")
    events = {e.id for e in graph.events}
    meta = {k: dict(v) for k, v in (bindings or {}).items()}
    if meta.keys() - events:
        raise ValueError("binding outside operator graph")
    requests = []
    seen = set()
    for p in packets:
        b = p.band
        if (b.image != doc["image"] or p.key in seen or
                type(p.offset) is not int or p.offset < 0 or
                p.known_after not in events or not p.users or
                not set(p.users) <= events or len(set(p.users)) != len(p.users)):
            raise ValueError("invalid packet or unavailable consumer")
        if isinstance(b, Band) and (b.layer >= doc["layers"] or
                                    (b.expert is not None and b.expert >= doc["experts"])):
            raise ValueError("packet outside model")
        seen.add(p.key)
        sd, pi, join = services[p.key]
        if isinstance(b, CatalogSpan) != (sd is None):
            raise ValueError("service does not match backing")
        requests.append(Request(p.key, b, p.known_after, p.users, sd, pi, join))
        for user in p.users:
            binding = meta.setdefault(user, {})
            binding.setdefault("model_inputs", []).append(dict(
                key=p.key, band=b.id, offset=p.offset, valid_bytes=b.valid_bytes,
                pi_bytes=b.pi_bytes, known_after=p.known_after))
    if not seen or seen != services.keys():
        raise ValueError("service domain differs from admitted packet set")
    return ModelWorkload(graph, prices, identity, meta), tuple(requests)


def layout(doc, packets, extent):
    """Validate the whole object before any offset is added to a live grant."""
    check_model(doc)
    cursor = 0
    for p in sorted(packets, key=lambda p: p.offset):
        b = p.band
        if p.offset != cursor or b.image != doc["image"]:
            raise ValueError("wrong backing, hole or alias in object layout")
        cursor += max(b.pi_bytes, b.sd_bytes)
    if not cursor or cursor != extent:
        raise ValueError("object size mismatch")

def retained_payload(wave, base, extent):
    """Constrain a subwave to packet offsets inside an already granted payload.

    The caller owns outer guards, admission, and publication of the complete object.
    Each packet gets an independently held payload window in physical order.
    """
    from dataclasses import replace
    from .joint_residency import Grant, Policy
    outer = wave.grants["cart"]
    if not outer.permits(base, extent):
        raise ValueError("object exceeds grant")
    windows, addresses = [], []
    for r in wave.requests:
        band = r.band
        if not isinstance(band, Band):
            raise ValueError("requires mutable storage")
        offsets = set()
        for user in r.consumers:
            item, = (p for p in wave.model.bindings[user]["model_inputs"] if p["key"] == r.id)
            if (item["band"], item["pi_bytes"], item["valid_bytes"], item["known_after"]) != (
                    band.id, band.pi_bytes, band.valid_bytes, r.known_after):
                raise ValueError("stale model binding")
            offsets.add(item["offset"])
        offset, = offsets
        addr = base + offset
        if offset < 0 or addr % outer.align or offset + band.sd_bytes > extent:
            raise ValueError("packet outside payload")
        windows.append((addr, addr + band.sd_bytes))
        addresses.append(("cart", band.id, addr))
    keys = tuple(k for _, k, _ in addresses)
    policy = Policy(mode="fixed", keep=tuple(("cart", k) for k in keys),
                    fixed_addresses=tuple(addresses), groups=(keys,))
    grant = Grant(tuple(sorted(windows)), align=outer.align, guard_before=0, guard_after=0)
    return replace(wave, policy=policy, grants={**wave.grants, "cart":grant})


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
