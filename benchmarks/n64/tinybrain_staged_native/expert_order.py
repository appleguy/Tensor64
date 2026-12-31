"""Write each layer's bands to the card in the order the console reads them.

The packed image keeps attention, gate, up and down in separate areas, so every
gate or up read jumps. This writes a second area beside it. For each layer:
every expert as g0 u0 g1 u1 ... then down, so a 56 KB page is one card read and
an expert is one run. The packed image is not touched. Attention stays in the
packed image: it is read once, before the first token.

With --fold, attention q k v o comes first in each layer and Q4 bands get the multiplier trailers of
tinybrain_packed_kernels/q4_fold.py and format 4. Q6 and (unless --v12) Q8 bands keep their
bytes. Without it no band's bytes change. --tight is --fold with those bands packed further by
q4_tight.py. --v12 also packs V in the same 102-sector slots. "card_bytes" is then what a band takes on the card.

Usage: expert_order.py [--fold|--tight [--v12]] DESCRIPTION.json IMAGE AREA_LBA NEW.json [AREA.bin]
Without AREA.bin only the description is written.
"""
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tinybrain_packed_kernels"))
import q4_fold  # noqa: E402
import q4_tight  # noqa: E402

ATTENTION = "qkvo"
Q4, Q4_FOLD = 1, 4


def bands(desc):
    """Every band in new order: (layer, expert or None, role, index), LBA, sectors, matrix."""
    size = desc["sector_bytes"]
    for attention, group in zip(desc["attention"], desc["expert_layers"], strict=True):
        layer = group["layer"]
        for role in ATTENTION:
            matrix = attention[role]
            sectors = matrix.get("card_bytes", matrix["padded_bytes"]) // size
            for index in range(matrix["bands"]):
                yield (layer, None, role, index), matrix["first_lba"] + index * sectors, sectors, matrix
        for expert in range(desc["experts"]):
            for packet in group["packets"]:
                role = group["roles"][packet["role"]]
                sectors = role.get("card_bytes", role["padded_bytes"]) // size
                step = role.get("band_step", sectors)
                stride = role.get("expert_step", role["bands"] * sectors)
                yield ((layer, expert, packet["role"], packet["index"]),
                       role["first_lba"] + expert * stride + packet["index"] * step, sectors, role)


def reorder(desc, area, fold=False, tight=False, v12=False):
    """The same description with every expert band in the area at `area`, folded attention too."""
    new = copy.deepcopy(desc)
    size = desc["sector_bytes"]
    first = area
    for matrix in [m for a in new["attention"] for m in a.values()] + [r for g in new["expert_layers"] for r in g["roles"].values()]:
        if tight and matrix["format"] == Q4:
            matrix["card_bytes"] = matrix["valid_bytes"] // q4_tight.WIDE * q4_tight.TIGHT

    def sectors(matrix):
        return matrix.get("card_bytes", matrix["padded_bytes"]) // size
    for attention, group in zip(new["attention"], new["expert_layers"], strict=True):
        for role in ATTENTION if fold else ():
            attention[role]["first_lba"] = first
            if tight:
                attention[role]["band_step"] = sectors(attention[role])
            first += attention[role]["bands"] * sectors(attention[role])
        seen, cursor = {}, 0
        for packet in group["packets"]:
            seen.setdefault(packet["role"], []).append((packet["index"], cursor))
            cursor += sectors(group["roles"][packet["role"]])
        for name, role in group["roles"].items():
            places = seen[name]
            if [i for i, _ in places] != list(range(role["bands"])):
                raise ValueError(f"layer {group['layer']} {name}: bands are not read in order")
            steps = {b - a for (_, a), (_, b) in zip(places, places[1:])}
            if len(steps) > 1:
                raise ValueError(f"layer {group['layer']} {name}: bands are not evenly spaced")
            role.update(first_lba=first + places[0][1], expert_step=cursor,
                        band_step=steps.pop() if steps else cursor)
        first += cursor * desc["experts"]
        for matrix in [attention[r] for r in ATTENTION] + list(group["roles"].values()):
            if fold and matrix["format"] == Q4:
                matrix["format"] = Q4_FOLD
    new["read_area"] = dict(first_lba=area, sectors=first - area, fold=fold, **({"tight": True} if tight else {}))
    if v12:
        if not (tight and fold):
            raise ValueError("--v12 needs --tight")
        new["read_area"]["v12"] = True
    return new


def moved(desc, new, image):
    """Each band's new LBA and new bytes, from the packed image."""
    size = desc["sector_bytes"]
    for (key, lba, sectors, _), (key2, to, sectors2, matrix) in zip(bands(desc), bands(new), strict=True):
        if key != key2 or sectors != sectors2 and "card_bytes" not in matrix:
            raise ValueError(f"band order differs at {key}")
        if to == lba:
            continue
        image.seek((lba - desc["image_lba"]) * size)
        data = image.read(sectors * size)
        if len(data) != sectors * size:
            raise ValueError(f"image ends inside card sector {lba}")
        if matrix["format"] == Q4_FOLD:
            valid = matrix["valid_bytes"]
            band = q4_fold.fold_band(data[:valid])[0]
            data = q4_tight.pack(band) if "card_bytes" in matrix else band + data[valid:]
        elif key[1] is None and key[2] == "v" and new["read_area"].get("v12"):
            from v12 import pack
            data = pack(data).ljust(sectors * size, b"\0")
        yield key, to, data


def write(desc, new, image, out):
    size, base = desc["sector_bytes"], new["read_area"]["first_lba"]
    for key, to, data in moved(desc, new, image):
        if out.tell() != (to - base) * size:
            raise ValueError(f"gap in the new area at {key}")
        out.write(data)


def check(desc, new, image, area):
    """Read the area back and compare every band with the packed image."""
    size, base, count = desc["sector_bytes"], new["read_area"]["first_lba"], 0
    for key, to, data in moved(desc, new, image):
        area.seek((to - base) * size)
        if area.read(len(data)) != data:
            raise ValueError(f"bytes differ at {key}")
        count += 1
    return count


def main(argv):
    v12 = "--v12" in argv
    tight = "--tight" in argv
    fold = tight or "--fold" in argv
    argv = [a for a in argv if a not in ("--fold", "--tight", "--v12")]
    if len(argv) not in (4, 5):
        raise SystemExit(__doc__)
    desc = json.loads(Path(argv[0]).read_text())
    if "read_area" in desc:
        raise SystemExit("this description is already in read order")
    new = reorder(desc, int(argv[2], 0), fold, tight, v12)
    if len(argv) == 5:
        with open(argv[1], "rb") as image:
            with open(argv[4], "xb") as out:
                write(desc, new, image, out)
            with open(argv[4], "rb") as area:
                print(f"{check(desc, new, image, area)} bands match the packed image")
    Path(argv[3]).write_text(json.dumps(new) + "\n")
    print("card area", new["read_area"])


if __name__ == "__main__":
    main(sys.argv[1:])

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
