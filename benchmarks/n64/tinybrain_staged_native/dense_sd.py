"""Plan dense file extents from the actual cold issue order of a solved bundle."""
import json
from pathlib import Path

from planned_resident_build import PACKED_HASH, PACKED_LBA, PACKED_SECTORS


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


def plan(bundle, *, identity=False):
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
    starts = {k: start for k, (start, _) in extents.items()} if identity else solve(extents, order)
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
    if not re.fullmatch("[0-9a-f]{64}", image):
        raise ValueError("packed image digest required")
    layout = read(manifest)
    if layout != plan(source, identity=image == PACKED_HASH):
        raise ValueError("SD moves differ from solved cold schedule")
    model = read(inputs(source)["model-description"])
    return packet_map(model, layout)


def binding(bundle):
    spec = read(bundle)["dense_backing"]
    keys, _ = checked(bundle.parent / spec["source"], bundle.parent / spec["manifest"], spec)
    if "physical_packed_lba" in spec:
        physical_base(inputs(bundle), spec)
    return spec["image"], keys


def physical_base(paths, spec):
    """Keep tickets file-relative to their original aperture until descriptor posting."""
    from joint_lifecycle import File
    files = read(paths["lifecycle"])["files"]
    model = read(paths["model-description"])
    unit = model["sector_bytes"]
    session = read(paths["session-plan"])["selected"]
    if unit != 512 or model["image_lba"] != PACKED_LBA or session["lifetime"] != "handback":
        raise ValueError("physical SD binding requires the packed LIST handback session")
    packed = File.load(files["packed"], unit)
    if packed.extents != ((0, PACKED_LBA, PACKED_SECTORS),):
        raise ValueError("unexpected logical packed aperture")
    base = spec["physical_packed_lba"]
    if type(base) is not int or not 0 < base <= 2**32 - PACKED_SECTORS:
        raise ValueError("invalid physical packed LBA")
    native = File.load(files["native"], unit)
    current = base == PACKED_LBA and spec["image"] == PACKED_HASH
    protected = native.extents + (() if current else packed.extents)
    if any(base < lba + count and lba < base + PACKED_SECTORS for _, lba, count in protected):
        raise ValueError("physical packed image overlaps deployed media")
    return base


def physical_pass(bundle):
    """Use the same load and translation in the control and reordered guests."""
    from resident_frequency_build import edit
    spec = read(bundle)["dense_backing"]
    base = physical_base(inputs(bundle), spec)

    def apply(unit, data):
        if unit.name != "native.c":
            return data
        # The planned handback controller sends even singleton reads through LIST.
        # Its V8C_ROLL_PLANNED guard disables the legacy direct command path.
        if "#define V8C_ROLL_SESSION 1" not in data or "#define V8C_ROLL_PLANNED 1" not in data:
            raise ValueError("physical packed binding needs planned LIST for singleton reads")
        anchor = "static inline void v8c_roll_post("
        data = edit(data, anchor, f"""static const volatile uint32_t jv_packed_base={base}u;
_Static_assert(V8C_PACKED_FIRST=={PACKED_LBA}u && V8C_PACKED_COUNT=={PACKED_SECTORS}u,
               "logical packed aperture");
static inline uint32_t jv_physical_lba(uint32_t lba)
{{
    uint32_t offset=lba-V8C_PACKED_FIRST;
    return offset<V8C_PACKED_COUNT ? jv_packed_base+offset : lba;
}}
""" + anchor)
        return edit(data, "v8c_poke(c,a+12,lba);", "v8c_poke(c,a+12,jv_physical_lba(lba));")
    return apply


def relocate(value, addresses, image):
    if isinstance(value, dict):
        return {k: (addresses.get(v, v) if k in ("lba", "first_lba")
                    else image if k in ("image", "packed_image", "model") and v == PACKED_HASH
                    else relocate(v, addresses, image)) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(x, addresses, image) for x in value]
    return value


def bind(source, manifest, output, manifest_digest, image, *, physical_packed_lba=None):
    from os.path import relpath
    spec = dict(source=relpath(source, output), manifest=relpath(manifest, output),
                manifest_digest=manifest_digest, image=image)
    _, addresses = checked(source, manifest, spec)
    if physical_packed_lba is not None:
        spec["physical_packed_lba"] = physical_packed_lba
        physical_base(inputs(source), spec)
    config = read(source)
    config.pop("reference_rom", None)
    config["dense_backing"] = spec
    output.mkdir(parents=True, exist_ok=False)
    for name, path in inputs(source).items():
        target = path
        # The baseline producer evidence describes unchanged expert packets.
        if image != PACKED_HASH and name not in ("producer-evidence", "placement-policy", "imem-plan", "history-plan"):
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
        parser.add_argument("--physical-packed-lba", type=int,
                            help="first sector of the verified contiguous file on the card")
    else:
        parser.add_argument("--identity", action="store_true", help="preserve original order for a matched control")
    args = parser.parse_args(argv[1:])
    if argv[0] == "sd-plan":
        with args.output.open("x") as f:
            f.write(json.dumps(plan(args.bundle, identity=args.identity), indent=2) + "\n")
    else:
        bind(args.bundle, args.moves, args.output, args.manifest_digest, args.packed_digest,
             physical_packed_lba=args.physical_packed_lba)
    return 0
