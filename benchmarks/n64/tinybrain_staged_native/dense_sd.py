"""Plan dense file extents from the actual cold issue order of a solved bundle."""
import json
from pathlib import Path

from planned_resident_build import PACKED_HASH


def read(path):
    return json.loads(Path(path).read_text())


def inputs(bundle):
    return {key: (bundle.parent / name).resolve()
            for key, name in read(bundle)["inputs"].items()}


def matrices(model):
    """Return (lookup key, starting sector, length) packets in executor order."""
    from generate_v8_lookup import band_key
    unit = model["sector_bytes"]
    yield "head", [(band_key(0, 0, 0, p["row"]), p["lba"], p["padded_bytes"] // unit)
                   for p in model["head"]]
    for layer, roles in enumerate(model["attention"]):
        for name, m in roles.items():
            size = m["padded_bytes"] // unit
            yield f"{layer}.{name}", [
                (band_key(layer, m["lookup_role"], 0, i*m["rows"]),
                 m["first_lba"] + i*size, size) for i in range(m["bands"])]


def plan(bundle):
    from codesign.tick_e2e.sd_layout import solve
    paths = inputs(bundle)
    model = read(paths["model-description"])
    cold = read(paths["cold-schedule"])
    if model["image"] != PACKED_HASH or cold["image"] != model["image"]:
        raise ValueError("expected original packed backing")
    groups = dict(matrices(model))
    order = []
    for g in cold["groups"]:
        key = "head" if g["role"] == "head" else f"{g['layer']}.{g['role']}"
        if key in groups:
            if [(r["lba"], r["sectors"]) for r in g["requests"]] != [
                    (lba, size) for _, lba, size in groups[key]]:
                raise ValueError("cold requests differ from dense geometry")
            order.append(key)
    if sorted(order) != sorted(groups):
        raise ValueError("incomplete dense issue order")
    extents = {key: (rows[0][1], sum(r[2] for r in rows)) for key, rows in groups.items()}
    starts = solve(extents, order)
    return dict(source_image=model["image"], image_lba=model["image_lba"],
                sector_bytes=model["sector_bytes"],
                moves=[dict(old_lba=extents[k][0], new_lba=starts[k], sectors=extents[k][1])
                       for k in order])


def packet_map(model, layout):
    extents = {m["old_lba"]: m for m in layout["moves"]}
    keys, addresses = {}, {}
    for _, packets in matrices(model):
        first = packets[0][1]
        move = extents.pop(first)
        end = first
        for key, lba, sectors in packets:
            if lba != end or key in keys or lba in addresses:
                raise ValueError("dense packet coverage")
            keys[key] = addresses[lba] = move["new_lba"] + lba - first
            end += sectors
        if end != first + move["sectors"]:
            raise ValueError("matrix extent mismatch")
    if extents:
        raise ValueError("unassigned SD extent")
    return keys, addresses


def checked(source, manifest, spec):
    import re
    import subprocess
    digest = subprocess.check_output(["zhash", str(manifest)], text=True).split()[0]
    if digest != spec["manifest_digest"]:
        raise ValueError("SD manifest differs from backing measurement")
    image = spec["image"]
    if not re.fullmatch("[0-9a-f]{64}", image) or image == PACKED_HASH:
        raise ValueError("reordered packed image digest required")
    layout = read(manifest)
    if layout != plan(source):
        raise ValueError("SD moves differ from solved cold schedule")
    model = read(inputs(source)["model-description"])
    return packet_map(model, layout)


def binding(bundle):
    spec = read(bundle)["dense_backing"]
    keys, _ = checked(bundle.parent / spec["source"], bundle.parent / spec["manifest"], spec)
    return spec["image"], keys


def relocate(value, addresses, image):
    if isinstance(value, dict):
        return {k: (addresses.get(v, v) if k in ("lba", "first_lba")
                    else image if k in ("image", "packed_image", "model") and v == PACKED_HASH
                    else relocate(v, addresses, image)) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(x, addresses, image) for x in value]
    return value


def bind(source, manifest, output, manifest_digest, image):
    from os.path import relpath
    spec = dict(source=relpath(source, output), manifest=relpath(manifest, output),
                manifest_digest=manifest_digest, image=image)
    _, addresses = checked(source, manifest, spec)
    config = read(source)
    config.pop("reference_rom", None)
    config["dense_backing"] = spec
    output.mkdir(parents=True, exist_ok=False)
    for name, path in inputs(source).items():
        target = path
        # The baseline producer evidence describes unchanged expert packets.
        if name not in ("producer-evidence", "placement-policy", "imem-plan", "history-plan"):
            data = relocate(read(path), addresses, image)
            target = output / (name + ".json")
            target.write_text(json.dumps(data) + "\n")
        config["inputs"][name] = relpath(target, output)
    for key in ("workload", "binding"):
        if key in config:
            config[key] = relpath(source.parent / config[key], output)
    (output / "bundle.json").write_text(json.dumps(config, indent=2) + "\n")


def main(argv):
    import argparse
    parser = argparse.ArgumentParser(prog="planner_build.py " + argv[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    if argv[0] == "sd-bind":
        parser.add_argument("--moves", type=Path, required=True)
        parser.add_argument("--manifest-digest", required=True)
        parser.add_argument("--packed-digest", required=True)
    args = parser.parse_args(argv[1:])
    if argv[0] == "sd-plan":
        with args.output.open("x") as f:
            f.write(json.dumps(plan(args.bundle), indent=2) + "\n")
    else:
        bind(args.bundle, args.moves, args.output, args.manifest_digest, args.packed_digest)
    return 0
