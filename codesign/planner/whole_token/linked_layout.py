"""Adapt a grounding linked-layout document to whole-token geometry."""

from geometry import Geometry, Landing, Lease, PlacementError, RDRAM

EPOCH = {"prefill": 0, "first decode": 1, "second decode": 2}


def geometry_dict(layout):
    """Translate physical reservations once, omitting SD-file offsets."""
    if layout["schema"] != "ground.layout.v1":
        raise PlacementError("expected ground.layout.v1")
    if layout["landing"] is None:
        raise PlacementError("layout has no linked wave ring")
    result = {**layout["windows"], "landing": layout["landing"],
              "pages": layout["pages"], "resident": {}, "leases": []}
    for row in layout["homes"] + layout["fixed"] + layout["leases"]:
        space = row["space"]
        if space == "card":
            continue
        if space == "ram" and row["address"] + row["bytes"] <= RDRAM[0]:
            # IRQ vectors and boot globals lie outside geometry.py's usable RAM.
            continue
        item = {key: row[key] for key in ("space", "address", "bytes")}
        for source, target in (("from", "start"), ("to", "end")):
            phase = row.get(source)
            if phase is not None:
                if isinstance(phase, int):
                    item[target] = phase
                elif phase in EPOCH:
                    item[target] = EPOCH[phase]
                else:
                    raise PlacementError(f"no whole-token epoch for {phase!r}")
        if space == "ram" and "object" in row:
            del item["space"]
            result["resident"][row["object"]] = item
        else:
            result["leases"].append(dict(item, name=row.get("name") or row["object"]))
    return result


def checked_geometry(layout):
    data = geometry_dict(layout)
    leases = [Lease.from_dict(row) for row in data["leases"]]
    leases.extend(Lease.from_dict(dict(row, space="ram", name=name))
                  for name, row in data["resident"].items())
    windows = {space: [tuple(bounds) for bounds in data[space]] for space in ("ram", "cart")}
    geometry = Geometry(windows, Landing(**data["landing"]),
                        tuple(tuple(page) for page in data["pages"]), tuple(leases))
    geometry.validate()
    return geometry
