"""V8 model geometry from the deployed packed lookup. No service or grants."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import re
import sys

from mixed_build import deployed_lookup
from generate_v8_lookup import band_fields
from planned_resident_build import PACKED_HASH, PACKED_LBA, PACKED_SECTORS, ROLES, manifest_entries

SECTOR = 512
ATTENTION = dict(zip("qkvo", range(1, 5)))
PRIMARY_TOP_K = 4  # externally selected four-expert V8 arithmetic


def check(ok, message):
    if not ok:
        raise ValueError(message)


def project(entries, *, split=False):
    """Reduce affine tables only after checking every backing packet."""
    groups = defaultdict(list)
    for key, fields in sorted(entries.items()):
        layer, kind, expert, row = band_fields(key)
        sector, valid, padded, cols, rows, fmt = fields
        check(0 < valid <= padded and padded % SECTOR == 0 and
              0 <= sector < sector + padded // SECTOR <= PACKED_SECTORS, "packed extent")
        groups[layer, kind, expert].append((row, *fields))

    def matrix(layer, kind, count):
        table = groups[layer, kind, 0]
        check(table, "missing role")
        _, first, valid, padded, cols, rows, fmt = table[0]
        bands = len(table)
        for expert in range(count):
            actual = groups.pop((layer, kind, expert))
            expected = [(i * rows, first + (expert * bands + i) * (padded // SECTOR),
                         valid, padded, cols, rows, fmt) for i in range(bands)]
            check(actual == expected, "non-affine matrix or wrong key order")
        return dict(lookup_role=kind, first_lba=PACKED_LBA + first, bands=bands,
                    rows=rows, cols=cols, valid_bytes=valid, padded_bytes=padded, format=fmt)

    count = 1 + max(e for _, _, e in groups)
    layers = 1 + max(layer for layer, _, _ in groups)
    expert_layers, attention = [], []
    for layer in range(layers):
        roles = {name: matrix(layer, code, count) for name, code in ROLES.items()}
        check(roles["gate"]["bands"] == roles["up"]["bands"], "unpaired gate and up")
        issue = [(role, i) for i in range(roles["gate"]["bands"]) for role in ("gate", "up")]
        issue.extend(("down", i) for i in range(roles["down"]["bands"]))
        order = [(k, i) for k, v in roles.items() for i in range(v["bands"])] if split else issue
        offsets, cursor = {}, 0
        for role, i in order:
            offsets[role, i] = cursor
            cursor += roles[role]["padded_bytes"]
        packets = [dict(role=k, index=i, row=i * roles[k]["rows"], offset=offsets[k, i])
                   for k, i in issue]
        group = {1: "Q4", 2: "HALF"}[roles["down"]["format"]]
        expert_layers.append(dict(layer=layer, group=group, roles=roles,
                                  packets=packets, payload_bytes=cursor))
        attention.append({role: matrix(layer, code, 1) for role, code in ATTENTION.items()})
    head = []
    for row, sector, valid, padded, cols, rows, fmt in groups.pop((0, 0, 0)):
        head.append(dict(row=row, rows=rows, cols=cols, format=fmt, lba=PACKED_LBA + sector,
                         valid_bytes=valid, padded_bytes=padded))
    check(not groups, "unbound lookup rows")
    return dict(schema="tick-model-v1", architecture="v8", image=PACKED_HASH,
                sector_bytes=SECTOR, image_lba=PACKED_LBA, layers=layers, experts=count,
                top_k=PRIMARY_TOP_K, expert_layers=expert_layers, attention=attention, head=head)


def bind_dense_lbas(lookup, lbas):
    """Rebind absolute dense LBAs inside the sector cover of a checked lookup."""
    entries = manifest_entries(lookup)
    dense = {key: fields for key, fields in entries.items() if band_fields(key)[1] <= 4}
    check(all(type(key) is int and key in dense and type(lba) is int
              for key, lba in lbas.items()), "expected dense lookup keys and integer LBAs")

    def cover(rows):
        spans = []
        for first, end in sorted((sector, sector + padded // SECTOR)
                                 for sector, _, padded, *_ in rows):
            check(0 <= first < end <= PACKED_SECTORS, "dense LBA outside packed image")
            check(not spans or spans[-1][1] <= first, "overlapping dense LBAs")
            if spans and spans[-1][1] == first:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((first, end))
        return spans

    bound = {key: (lbas[key] - PACKED_LBA, *fields[1:]) if key in lbas else fields
             for key, fields in dense.items()}
    check(cover(bound.values()) == cover(dense.values()), "dense LBA cover changed")

    def row(match):
        key = int(match[1])
        return f"{{{key}u,{bound[key][0]}u," if key in lbas else match[0]

    marker = "static const struct v8_entry v8_entries[] = {"
    start = lookup.index(marker) + len(marker)
    end = lookup.index("};", start)
    rows = re.sub(r"^\{(\d+)u,\d+u,", row, lookup[start:end], flags=re.M)
    return lookup[:start] + rows + lookup[end:]


def validate(doc, entries=None, *, image=PACKED_HASH):
    """Check every LBA against its bound lookup and admit complete slot layouts."""
    expected = project(manifest_entries(deployed_lookup()) if entries is None else entries)
    expected['image'] = image
    try:
        for actual, ref in zip(doc["expert_layers"], expected["expert_layers"], strict=True):
            spans = []
            for item, packet in zip(actual["packets"], ref["packets"], strict=True):
                pos = item["offset"]
                check(type(pos) is int and pos % SECTOR == 0, "unaligned offset")
                end = pos + ref["roles"][packet["role"]]["padded_bytes"]
                spans.append((pos, end))
                packet["offset"] = pos
            cursor = 0
            for lo, hi in sorted(spans):
                check(lo == cursor, "slot overlap or gap")
                cursor = hi
            check(cursor == ref["payload_bytes"], "incorrect slot extent")
        check(json.dumps(doc, sort_keys=True) == json.dumps(expected, sort_keys=True),
              "description does not match bound lookup")
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("incomplete V8 description") from exc
    return doc


def load_description(path, entries=None, *, image=PACKED_HASH):
    return validate(json.loads(Path(path).read_text()), entries, image=image)


@lru_cache(maxsize=1)
def default():
    """Pinned data are generated in memory when no external document was supplied."""
    return project(manifest_entries(deployed_lookup()))


def head_packets(doc):
    from head_pi_template import Packet
    return [Packet(p["row"], p["lba"] - doc["image_lba"], p["valid_bytes"],
                   p["padded_bytes"], p["rows"]) for p in doc["head"]]


def matrix_band(doc, matrix, layer, role, expert, i, key):
    from codesign.tick_e2e.joint_residency import Band
    size = matrix["padded_bytes"]
    count = matrix["bands"]
    sectors = size // doc["sector_bytes"]
    if not 0 <= expert < doc["experts"] or not 0 <= i < count:
        raise ValueError("packet outside admitted matrix")
    lba = matrix["first_lba"] + (expert * count + i) * sectors
    return Band(key, doc["image"], layer, expert, role, i * matrix["rows"],
                (lba - doc["image_lba"]) * doc["sector_bytes"], lba, sectors, size,
                matrix["valid_bytes"])


def attention_catalog(doc, start, end):
    matrices = []
    for layer, roles in enumerate(doc["attention"]):
        for role in ATTENTION:
            matrix = roles[role]
            group = []
            for i in range(matrix["bands"]):
                key = f"l{layer}.{role}.{i * matrix['rows']}"
                band = matrix_band(doc, matrix, layer, role, 0, i, key)
                group.append((band, start))
                start += band.pi_bytes
            matrices.append(group)
    check(start == end, "attention extent differs from admitted backing")
    return matrices


def expert_packets(doc, batch):
    """Resolve one live expert only. Keep request order separate from resident offsets."""
    from codesign.tick_e2e import model_description as md
    first = batch[0].band
    group = doc["expert_layers"][first.layer]
    packets = []
    for item, r in zip(group["packets"], batch, strict=True):
        role = item["role"]
        b = matrix_band(doc, group["roles"][role], first.layer, role, first.expert,
                        item["index"], r.band.id)
        check(b == r.band and b.row == item["row"], "live band differs from model")
        packets.append(md.Packet(r.id, b, item["offset"], r.consumers, r.known_after))
    md.layout(doc, packets, group["payload_bytes"])
    return packets


if __name__ == "__main__":
    lookup = manifest_entries(deployed_lookup())
    for name, split in (("description_v8", False), ("description_v8_split", True)):
        doc = validate(project(lookup, split=split), lookup)
        with (Path(sys.argv[1]) / (name + ".json")).open("x") as out:
            json.dump(doc, out, indent=2)
        print(name, len(lookup), len(doc["head"]), doc["expert_layers"][0]["packets"][:2])

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
