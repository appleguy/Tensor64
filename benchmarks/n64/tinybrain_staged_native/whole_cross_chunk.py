"""Lower the optional first-down SD post without merging expert KEEP chunks."""

import json
from pathlib import Path

import joint_placement_v8
from joint_split_schedule import validate_actions


def build(split, cold, placement):
    """Use only guarded whole-slot destinations in a validated placement."""
    if (split["schema"] != "tick-split-v1" or split["image"] != cold["image"]
            or split["landing"] != cold["landing"]):
        raise ValueError("cross-chunk plan differs from the cold link")
    packets = {}
    for group in cold["groups"]:
        if group["role"] in ("gate", "up", "down"):
            packets.setdefault(group["layer"], []).extend(group["requests"])
    edges = []
    for plan in split["experts"]:
        layer = plan["layer"]
        chunk = plan["chunks"]
        bands = sorted(packets[layer], key=lambda band: band["ordinal"])
        cut = next((i for i, band in enumerate(bands) if band["role"] == "down"), None)
        if cut is None:
            continue
        if (len(chunk) != 2 or any(row["backend"] != "split" for row in chunk)
                or [(row["first"], row["count"]) for row in chunk]
                != [(0, cut), (cut, len(bands) - cut)]):
            continue
        if (not cut or bands[cut-1]["role"] != "up"
                or [band["ordinal"] for band in bands] != list(range(len(bands)))
                or any(band["role"] == "down" for band in bands[:cut])
                or any(band["role"] != "down" for band in bands[cut:])):
            raise ValueError("invalid activation cut")
        for row in chunk:
            validate_actions(row["count"], row["actions"])
        left, right = bands[cut-1:cut+1]
        spans = sorted((band["offset"], band["offset"] + band["sectors"] * 512) for band in bands)
        if (any(not 0 <= start < stop or start % 512 for start, stop in spans)
                or any(a[1] > b[0] for a, b in zip(spans, spans[1:]))
                or any(band["lba"] is not None or band["cart"] is not None for band in (left, right))
                or right["pi_bytes"] != right["sectors"] * 512 or right["skip"]):
            raise ValueError("first down overlaps the prior extent or has an incompatible transfer")
        slots = placement.slots[placement.starts[layer]:placement.starts[layer+1]]
        full_size = spans[-1][1]
        full = [slot for slot in slots if slot.resident_packets in (None, len(bands))]
        if not full:
            continue
        if any(slot.size != full_size or slot.before != 4 or slot.after != 4 for slot in full):
            raise ValueError("first down leaves the guarded full expert slot")
        edges.append(dict(layer=layer, left=cut-1, right=cut, sectors=right["sectors"],
                          guard_bytes=full_size+8, issue="PI_JOIN_RESTORE", claim="SD_READY"))
    if [edge["layer"] for edge in edges] != sorted({edge["layer"] for edge in edges}):
        raise ValueError("cross-chunk layers must be unique and sorted")
    return dict(schema="tick-cross-v1", image=split["image"], landing=split["landing"], edges=edges)


def from_bound(split_path, cold_path, placement_path, *, description=None, grant_path=None):
    """Bind an already-selected split and cold recipe to its checked slots."""
    def read(path):
        return json.loads(Path(path).read_text())

    placement_doc = read(placement_path)
    placement_doc = placement_doc.get("placement", placement_doc)
    split, cold = read(split_path), read(cold_path)
    if placement_doc["packed_image"] != split["image"]:
        raise ValueError("cross-chunk placement belongs to another image")
    placement = joint_placement_v8.load(Path(placement_path), description=description,
                                        grant_path=grant_path)
    return build(split, cold, placement)
