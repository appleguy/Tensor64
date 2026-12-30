"""Compile a ranked guarded placement against independent model and grant data."""

from dataclasses import dataclass
from pathlib import Path

from codesign.tick_e2e.model_description import check_model
from codesign.tick_e2e.window_pack import validate


LIFETIME = {"acquire": "fill", "ready": "all_ack", "release": "handback"}
LIMIT = (1 << 32) - 1


def integer(value, lo=0, hi=LIMIT):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"placement integer outside [{lo}, {hi}]: {value!r}")
    return value


def span(pair):
    lo, hi = pair
    integer(lo)
    integer(hi, lo + 1)
    return lo, hi


@dataclass(frozen=True)
class Slot:
    base: int
    size: int
    before: int
    after: int
    resident_packets: int | None = None
    full_packets: int = 0

    @property
    def allocation(self):
        return self.base - self.before, self.base + self.size + self.after


@dataclass(frozen=True)
class Placement:
    slots: tuple
    starts: tuple
    covered: tuple


def extents(rows, size):
    """Check ordered padded fragments, leaving any deliberate gaps intact."""
    result = []
    used = []
    identities = set()
    for row in rows:
        role, index = row["role"], integer(row["row"])
        if not isinstance(role, str) or not role or (role, index) in identities:
            raise ValueError("invalid or repeated placement fragment identity")
        identities.add((role, index))
        offset = integer(row["offset"], 0, size - 1)
        padded = integer(row["padded_bytes"], 1, size - offset)
        valid = integer(row["valid_bytes"], 1, padded)
        pi = integer(row["pi_bytes"], valid, padded)
        result.append(dict(role=role, row=index, offset=offset, valid_bytes=valid,
                           padded_bytes=padded, pi_bytes=pi))
        used.append((offset, offset + padded))
    used.sort()
    if any(end > start for (_, end), (start, _) in zip(used, used[1:])):
        raise ValueError("placement fragment payloads overlap")
    return result


def compile_placement(doc, model, grant, *, prefix_cuts=()):
    check_model(model)
    for key, expected in (("schema", "tick-placement-v1"),
                          ("address_space", grant["address_space"]),
                          ("publication", grant["publication"]),
                          ("packed_image", model["image"])):
        if doc.get(key) != expected:
            raise ValueError(f"placement {key} differs from its binding")
    windows = tuple(map(span, doc["windows"]))
    granted = tuple(map(span, grant["windows"]))
    exclusions = tuple(map(span, doc["exclusions"]))
    if (any(not any(a <= lo < hi <= b for a, b in granted) for lo, hi in windows)
            or not set(map(span, grant["exclusions"])).issubset(exclusions)):
        raise ValueError("placement exceeds the grant or omits an exclusion")
    n_layers = integer(model["layers"], 1)
    routing = model.get("routing", "ranked")
    if routing not in ("ranked", "dense") or doc.get("routing", "ranked") != routing:
        raise ValueError("placement routing differs from its model")
    dense = routing == "dense"
    n_experts = integer(model["experts"])
    top_k = model["top_k"]
    shapes = {integer(r["layer"]): r for r in model["expert_layers"]}
    layers = {integer(r["layer"]): r["slots"] for r in doc["layers"]}
    if (not shapes or len(shapes) != len(model["expert_layers"]) or len(layers) != len(doc["layers"])
            or shapes.keys() != layers.keys() or any(layer >= n_layers for layer in shapes)):
        raise ValueError("placement must cover each admitted layer exactly once")

    slots = {integer(r["id"]): r for r in doc["slots"]}
    if len(slots) != len(doc["slots"]):
        raise ValueError("duplicate placement slot ID")
    ordered, objects, assignments, starts = [], [], {}, [0]
    keys = set()
    for layer in range(n_layers):
        if layer not in shapes:
            starts.append(len(ordered))
            continue
        shape, ids = shapes[layer], layers[layer]
        expert_count = integer(shape.get("experts", n_experts), top_k, n_experts)
        if len(ids) > (1 if dense else expert_count):
            raise ValueError("retained rank count exceeds model experts")
        size = integer(shape["payload_bytes"], 1)
        before, after = integer(shape["guard_before"]), integer(shape["guard_after"])
        align = integer(shape["alignment"], 1)
        requests = extents(shape.get("request_extents", ()), size)
        for rank, ident in enumerate(ids):
            ident = str(integer(ident))
            row = slots.get(int(ident))
            if row is None or ident in assignments:
                raise ValueError("placement rank has an unknown or multiply owned slot")
            lo, hi = span(row["payload"])
            cut = integer(row.get("resident_packets", len(requests)), 0, len(requests))
            partial = cut != len(requests)
            resident_size = size
            if partial:
                if not cut or cut not in prefix_cuts or "request_extents" not in row:
                    raise ValueError("unsupported resident packet prefix")
                resident_size = max(r["offset"]+r["padded_bytes"] for r in requests[:cut])
                if any(r["offset"] < resident_size for r in requests[cut:]):
                    raise ValueError("resident prefix overlaps transient suffix")
            slot = Slot(lo, resident_size, before, after, cut if partial else None, len(requests))
            if (row["group"], hi-lo, integer(row["guard_before"]), integer(row["guard_after"])) != (
                    shape["group"], resident_size, lo-before, hi):
                raise ValueError(f"slot {ident} differs from model payload or guards")
            if "key" in row:
                key = row["key"]
                if not isinstance(key, str) or not key or key in keys:
                    raise ValueError("invalid or duplicate placement key")
                keys.add(key)
            ranked = (row.get("rank") is None if dense else
                      "rank" not in row or integer(row["rank"]) == rank)
            if (not ranked
                    or "allocation" in row and span(row["allocation"]) != slot.allocation
                    or "lifetime" in row and row["lifetime"] != LIFETIME
                    or "request_extents" in row and extents(row["request_extents"], size) != requests):
                raise ValueError(f"slot {ident} differs from ranked placement contract")
            objects.append(dict(id=ident, size=resident_size, alignment=align,
                                guard_before=before, guard_after=after))
            assignments[ident] = lo
            ordered.append(slot)
        starts.append(len(ordered))
    if len(ordered) != len(slots):
        raise ValueError("unowned placement slot")
    validate(objects, [dict(id=f"w{i}", start=lo, end=hi)
                       for i, (lo, hi) in enumerate(windows)], exclusions, assignments)
    return Placement(tuple(ordered), tuple(starts), tuple(i in shapes for i in range(n_layers)))


def layout_c(placement, *, quota_floor=1, peer=None):
    slots, starts = placement.slots, placement.starts
    width = max(quota_floor, *(b-a for a, b in zip(starts, starts[1:])))
    index = "uint8_t" if len(slots) <= 255 else "uint32_t"
    bases = ",".join(f"0x{s.base:08x}u" for s in slots) or "0"
    sizes = ",".join(f"{s.size}u" for s in slots) or "0"
    indices = ",".join(map(str, starts))
    guards = ",".join(f"{{{s.before}u,{s.after}u}}" for s in slots) or "{0,0}"
    if peer is not None:
        # Both inputs have already passed model and grant validation. Only
        # the selected export supplies addresses, lengths and logical ranks.
        if (not all(placement.covered) or placement.covered != peer.covered or
                len(starts) != len(peer.starts) or not slots or not peer.slots):
            raise ValueError("paired layouts need matching complete layer coverage")
        capacity = max(len(slots), len(peer.slots))
        width = max(width, *(b-a for a, b in zip(peer.starts, peer.starts[1:])))
        counts = [s.full_packets if s.resident_packets is None else s.resident_packets
                  for s in slots + peer.slots]
        index = "uint8_t" if max(capacity, max(counts)) <= 255 else "uint32_t"
        lengths = ",".join(map(str, counts[:len(slots)]))
        # Keep the compiler from specializing either image for its initializers.
        return f"""enum {{ MR_MAX_QUOTA={width}, MRP_LAYERS={len(starts)-1}, MRP_CAPACITY={capacity} }};
#define MRP_LAYERS_BOUND 1
#define MRP_STORAGE MRP_CAPACITY
static const volatile struct {{
    unsigned base[MRP_STORAGE], size[MRP_STORAGE], guards[MRP_STORAGE][2];
    {index} lengths[MRP_STORAGE], start[MRP_LAYERS+1];
}} mr_plan={{{{{bases}}},{{{sizes}}},{{{guards}}},{{{lengths}}},{{{indices}}}}};
#define mr_start (mr_plan.start)
#define MR_COUNT ((unsigned)mr_start[MRP_LAYERS])
#define mr_base (mr_plan.base)
#define mr_size (mr_plan.size)
#define mrp_guards (mr_plan.guards)
#define mr_lengths (mr_plan.lengths)
""" + Path(__file__).with_suffix(".inc").read_text()
    coverage = ""
    present = ""
    if not all(placement.covered):
        coverage = "static const bool mrp_covered[MRP_LAYERS]={" + ",".join(
            "true" if yes else "false" for yes in placement.covered) + "};\n"
        present = "#define MRP_PARTIAL 1\n"
    # ISO C backing storage for an empty logical layout.
    return f"""enum {{ MR_COUNT={len(slots)}, MR_MAX_QUOTA={width}, MRP_LAYERS={len(starts)-1} }};
#define MRP_LAYERS_BOUND 1
#define MRP_STORAGE (MR_COUNT ? MR_COUNT : 1)
static const unsigned mr_base[MRP_STORAGE]={{{bases}}};
static const unsigned mr_size[MRP_STORAGE]={{{sizes}}};
static const {index} mr_start[{len(starts)}]={{{indices}}};
static const unsigned mrp_guards[MRP_STORAGE][2]={{{guards}}};
""" + present + coverage + Path(__file__).with_name("joint_placement_reader.inc").read_text()
