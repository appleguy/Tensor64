"""Store each expert's card bands in the order the console reads them.

The packed image keeps gate, up and down in separate areas, so every gate or up
read jumps. This writes a second expert area: for each layer and expert, bands
follow the description's packet order (g0 u0 g1 u1 ... then down), so a 56 KB
page is one card read and a whole expert is one run. Band bytes do not change.

Usage: expert_order.py DESCRIPTION.json IMAGE AREA_LBA NEW_DESCRIPTION.json [AREA.bin]
Without AREA.bin only the description is written.
"""
import copy
import json
from pathlib import Path
import sys


def bands(desc):
    """Every expert band in new order: (layer, expert, role, index, old lba, sectors)."""
    size = desc["sector_bytes"]
    for group in desc["expert_layers"]:
        for expert in range(desc["experts"]):
            for packet in group["packets"]:
                role = group["roles"][packet["role"]]
                sectors = role["padded_bytes"] // size
                step = role.get("band_step", sectors)
                stride = role.get("expert_step", role["bands"] * sectors)
                yield (group["layer"], expert, packet["role"], packet["index"],
                       role["first_lba"] + expert * stride + packet["index"] * step, sectors)


def reorder(desc, area):
    """The same description with every expert band moved into the area at `area`."""
    new = copy.deepcopy(desc)
    size = desc["sector_bytes"]
    first = area
    for group in new["expert_layers"]:
        at, seen = {}, {}
        cursor = 0
        for packet in group["packets"]:
            seen.setdefault(packet["role"], []).append((packet["index"], cursor))
            cursor += group["roles"][packet["role"]]["padded_bytes"] // size
        for name, role in group["roles"].items():
            places = seen[name]
            if [i for i, _ in places] != list(range(role["bands"])):
                raise ValueError(f"layer {group['layer']} {name}: bands are not read in order")
            steps = {b - a for (_, a), (_, b) in zip(places, places[1:])}
            if len(steps) > 1:
                raise ValueError(f"layer {group['layer']} {name}: bands are not evenly spaced")
            at[name] = dict(first_lba=first + places[0][1], expert_step=cursor,
                            band_step=steps.pop() if steps else cursor)
        for name, fields in at.items():
            group["roles"][name].update(fields)
        first += cursor * desc["experts"]
    new["expert_area"] = dict(first_lba=area, sectors=first - area)
    return new


def write(desc, image, out):
    """Copy the bands from the packed image to `out` in the new order."""
    size = desc["sector_bytes"]
    for *_, lba, sectors in bands(desc):
        image.seek((lba - desc["image_lba"]) * size)
        data = image.read(sectors * size)
        if len(data) != sectors * size:
            raise ValueError(f"image ends inside card sector {lba}")
        out.write(data)


def check(desc, new, image, area):
    """Compare every band at its new address with the packed image."""
    size, count = desc["sector_bytes"], 0
    base = new["expert_area"]["first_lba"]
    for old, moved in zip(bands(desc), bands(new), strict=True):
        if old[:4] != moved[:4] or old[5] != moved[5]:
            raise ValueError(f"band order differs at {old[:4]}")
        image.seek((old[4] - desc["image_lba"]) * size)
        area.seek((moved[4] - base) * size)
        if image.read(old[5] * size) != area.read(old[5] * size):
            raise ValueError(f"bytes differ at {old[:4]}")
        count += 1
    return count


def main(argv):
    if len(argv) not in (4, 5):
        raise SystemExit(__doc__)
    desc = json.loads(Path(argv[0]).read_text())
    if "expert_area" in desc:
        raise SystemExit("this description is already in read order")
    new = reorder(desc, int(argv[2], 0))
    if len(argv) == 5:
        with open(argv[1], "rb") as image:
            with open(argv[4], "xb") as out:
                write(desc, image, out)
            with open(argv[4], "rb") as area:
                print(f"{check(desc, new, image, area)} bands match the packed image")
    Path(argv[3]).write_text(json.dumps(new) + "\n")
    print("card area", new["expert_area"])


if __name__ == "__main__":
    main(sys.argv[1:])

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
