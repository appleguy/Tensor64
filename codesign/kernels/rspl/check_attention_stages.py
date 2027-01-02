"""Build and replay the attention stages against the integer C reference."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import struct
import subprocess

from check_attention import Shape
from probe_list import write as probe_write
from tooling import HERE, assemble, compile_rs, event_run, instructions, run

STAGES = ("prepare", "append", "weights", "values", "code")
ADDRESSES = tuple(0x200000 + n * 0x10000 for n in range(8))


def pack(kind, values):
    return struct.pack(f">{len(values)}{kind}", *values)


def planar(words):
    return pack("h", [w >> 16 for w in words]) + pack("H", [w & 65535 for w in words])


def build(stage, folder):
    stem = f"attention_{stage}"
    parts = [(HERE / f"{stem}.S").read_text()]
    if stage != "code":
        rot = stage in ("append", "prepare")
        vector = "attention_append" if rot else stem
        listing = compile_rs(HERE / f"{vector}.rspl", f"{stem}-vector", folder=folder)
        function = "attention_rotate" if rot else stem
        parts.append(function + ":\n" + "\n".join(instructions(listing, function)))
        if rot:
            parts.append((HERE / "attention_block.S").read_text())
    if stage != "values":
        parts.append((HERE / "fixed.S").read_text())
    source = "\n".join(parts)
    image = assemble(source)
    (folder / f"{stem}-linked.S").write_text(source)
    (folder / f"{stem}.bin").write_bytes(image)
    return image


def reference(check, seed, count, shape, edge, base):
    command = [str(check), str(seed), str(count), str(shape.queries), str(edge), str(base)]
    text = subprocess.check_output(command, text=True)
    data = defaultdict(list)
    for line in text.splitlines():
        name, *nums = line.split()
        data[name].append(tuple(map(int, nums)))
    return data


def cache_fixture(image, shape, count, data, name):
    """Preserve every cache byte apart from the new position and its scales."""
    n = count - 1
    padded = (count+7) & -8
    d = shape.dim
    key_stride = d*16+32
    keys = bytearray(b"\x43" * (key_stride * (padded//8)))
    vals = bytearray(b"\x34" * (padded*d*2))
    scales = bytearray(b"\x12" * (padded*4))
    kraw, vraw, key_at, val_at, vs_at, *_ = ADDRESSES
    inputs = [(kraw, pack("i", data["key_raw"][0])), (vraw, pack("i", data["value_raw"][0])),
              (key_at, bytes(keys)), (val_at, bytes(vals)), (vs_at, bytes(scales))]
    base = n//8 * key_stride
    for f, k in enumerate(data["key"][0]):
        struct.pack_into(">h", keys, base + f*16+(n&7)*2, k)
    struct.pack_into(">i", keys, base + d*16+(n&7)*4, data["key_scale"][0][n])
    for t in range(d//8):
        at = t*padded*16+n*16
        vals[at:at+16] = pack("h", data["value"][0][t*8:t*8+8])
    struct.pack_into(">i", scales, n*4, data["value_scale"][0][n])
    dmem = bytearray(4096)
    dmem[0x200:0x200+2*d] = pack("h", data["rotate_a"][0])
    dmem[0x280:0x280+2*d] = pack("h", data["rotate_b"][0])
    ke, ve = data["exponents"][0]
    km = round(1.4426950408889634 / math.sqrt(d) / 127 * 16777216)
    struct.pack_into(">8I3i", dmem, 0xfc0, kraw, vraw, key_at, val_at, vs_at, n, padded, d, ke, ve, km)
    outputs = [("rdram", at, bytes(blob)) for at, blob in ((key_at, keys), (val_at, vals), (vs_at, scales))]
    return event_run.Program(name, image, bytes(dmem), inputs=inputs, outputs=outputs)


def fixture(stage, image, shape, count, data, tag):
    name = f"{stage}-{tag}"
    if stage == "append":
        return cache_fixture(image, shape, count, data, name)
    padded = (count+7) & -8
    q, d = shape.queries, shape.dim
    src, aux, dst, meta, *_ = ADDRESSES
    dmem = bytearray(4096)
    if stage == "prepare":
        dmem[0x200:0x200+2*d] = pack("h", data["rotate_a"][0])
        dmem[0x280:0x280+2*d] = pack("h", data["rotate_b"][0])
        struct.pack_into(">4I4i", dmem, 0xfc0, src, dst, d, q, *([-22]*4))
        sums = b"".join(pack("i", row) for row in data["query_raw"])
        packet = b"".join(pack("h", row) for row in data["query_normalized"])
        packet += b"".join(pack("i", row) for row in data["up"])
        return event_run.Program(name, image, bytes(dmem), inputs=[(src, sums)],
                                 outputs=[("rdram", dst, packet.ljust(shape.packet, b"\0"))])
    weights = b"".join(pack("h", row + (0,)*(padded-count)) for row in data["weights"])
    value_sums = b"".join(planar(row[f:f+8]) for f in range(0, d, 8) for row in data["value_sum"])
    if stage == "weights":
        scores = [row + (-(1 << 31),)*(padded-count) for row in data["scores"]]
        tile_major = b"".join(planar(row[n:n+8]) for n in range(0, padded, 8) for row in scores)
        scales = pack("i", data["value_scale"][0] + (0,)*(padded-count))
        struct.pack_into(">2I", dmem, 0xfe0, src, meta)
        struct.pack_into(">4I", dmem, 0xff0, aux, dst, count, q)
        inputs = [(src, tile_major), (aux, scales)]
        outputs = [("rdram", dst, weights), ("rdram", meta, b"".join(pack("I", x) for x in data["weight_receipt"]))]
    elif stage == "values":
        capacity = 128 if count % 2 else padded
        rows = data["values"][0] + (32767,)*((capacity-count)*d)
        values = b"".join(pack("h", rows[n*d+f:n*d+f+8]) for f in range(0, d, 8) for n in range(capacity))
        struct.pack_into(">7I", dmem, 0xfe0, src, aux, dst, padded, q, d//8, capacity)
        inputs = [(src, values), (aux, weights)]
        outputs = [("rdram", dst, value_sums)]
    else:
        codes = [c for group in data["code"] for c in group]
        records = b"".join(pack("h", codes[n:n+128]).ljust(272, b"\0") for n in range(0, len(codes), 128))
        struct.pack_into(">5I", dmem, 0xfe0, src, dst, meta, d, q)
        inputs = [(src, value_sums)]
        outputs = [("rdram", dst, records), ("rdram", meta, b"".join(pack("i", x) for x in data["code_receipt"]))]
    return event_run.Program(name, image, bytes(dmem), inputs=inputs, outputs=outputs)


POINTERS = {"prepare": (0xfc0,0xfc4), "append": (0xfc0,0xfc4,0xfc8,0xfcc,0xfd0), "weights": (0xfe0,0xfe4,0xff0,0xff4),
            "values": (0xfe0,0xfe4,0xfe8), "code": (0xfe0,0xfe4,0xfe8)}
DMEM = {"prepare": 1328, "append": 1896, "weights": 3696, "values": 4000, "code": 1792}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stage", choices=STAGES, action="append")
    got = parser.parse_args()
    shape = Shape.read(got.model)
    if shape.dim != 64 or shape.queries > 4:
        raise ValueError("the current C reference fixture covers 64 features and up to four queries")
    geom = json.loads(got.model.read_text())["geometry"]
    limit = min(128, geom["context_length"])
    if limit < 1:
        raise ValueError("history capacity must be positive")
    base = geom["rope_base"]
    folder = got.folder
    folder.mkdir(parents=True, exist_ok=True)
    check = folder / ("attention-ref-" + "-".join(got.stage or STAGES))
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(HERE / "attention_stages_ref.c"), "-lm", "-o", str(check)], check=True)
    cases = [(17,n,0,f"n{n}") for n in (1,7,8,9,24,48,49,64,127,128) if n < limit]
    cases += [(17,limit,0,f"n{limit}"), (92,limit,1,"rails"), (27,limit,2,"exponents"), (47,limit,3,"zero")]
    datasets = [(count, reference(check, seed, count, shape, edge, base), tag) for seed,count,edge,tag in cases]
    for stage in got.stage or STAGES:
        code = build(stage, folder)
        jobs = [fixture(stage, code, shape, count, data, tag) for count,data,tag in datasets]
        print(stage, len(code), flush=True)
        results = run(jobs)
        (folder / f"{stage}-events.json").write_text(json.dumps(results, indent=2) + "\n")
        probe = [p for p in jobs if p.name in {f"{stage}-n{limit}", f"{stage}-rails"}]
        probe_write(probe, {p.name: POINTERS[stage] for p in probe},
                    {p.name: results[p.name]["us"] for p in probe}, folder / f"{stage}-probe")
        row = results[f"{stage}-n{limit}"]
        print(f"{round(row['us']*62.5)} cycles, {sum(r['words'] for r in results.values())} exact words", flush=True)


if __name__ == "__main__":
    main()
