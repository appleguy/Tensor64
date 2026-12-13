"""Bind the first 16 bytes of every PI fetch start to the exact packaged media.

The page table covers the first word of each populated 128 KiB page.  A fetch
can also start between pages and the observed E3fix fault is in the second
halfword of a 64-bit beat, so every start the decoder can issue is listed here.
The list is derived from the exact model.h (tensors, cold transfers and the
slice policy) and checked against the capsule manifest before any bytes are
used.  Starts are 8-byte aligned and all heads are 16 bytes.

Usage (from the staged decoder directory):
    python3 -B start_heads.py --capsule capsule.bin --manifest manifest.json \
        --model model.h --balance 0 > start_heads.inc
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

BUS0 = 0x10000000


def fail(text):
    raise ValueError(text)


def defines(text):
    out = {}
    for name in ("L1_PIVOT", "L1_BASE0", "L1_BASE1", "L1_CART_BYTES",
                 "L1_BANK0_BYTES"):
        found = re.findall(r"#define\s+%s\s+(\d+)u?" % name, text)
        if len(found) == 1:
            out[name] = int(found[0])
    return out


def enums(text):
    m = re.search(r"enum\s*\{\s*((?:M_[A-Z0-9_]+\s*,\s*)+M_[A-Z0-9_]+)\s*\}", text)
    if not m:
        fail("tensor enum")
    return [x.strip() for x in m.group(1).split(",")]


def integers(body):
    return [int(x) for x in re.findall(r"-?\d+", body)]


def parse_model(text):
    names = enums(text)
    body = re.search(r"static const l1_tensor tensors\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if not body:
        fail("tensor table")
    rows = [integers(x) for x in re.findall(r"\{([^{}]+)\}", body.group(1))]
    if len(rows) != len(names) or any(len(r) != 5 for r in rows):
        fail("tensor shape")
    tensors = dict(zip(names, rows))
    body = re.search(r"static const uint32_t cold\[33\]\[3\]\s*=\s*\{(.*?)\};", text, re.S)
    if not body:
        fail("cold table")
    cold = [integers(x) for x in re.findall(r"\{([^{}]+)\}", body.group(1))]
    if len(cold) != 33 or any(len(r) != 3 for r in cold):
        fail("cold shape")
    d = defines(text)
    for k in ("L1_PIVOT", "L1_BASE0", "L1_BASE1", "L1_CART_BYTES", "L1_BANK0_BYTES"):
        if k not in d:
            fail("missing " + k)
    return names, tensors, cold, d


def plan(groups, planes, rows, balance, split):
    """Reproduce l1_slice exactly and return (row start, row count) pairs."""
    cap = 96 // groups
    out = []
    s = 0
    while s < rows:
        if balance and planes == 29:
            if groups != 8 or rows != 16:
                fail("balance geometry")
            count = 5 if (split and s == 8) else min(rows - s, 8)
        elif split and s == 12:
            count = 3
        else:
            count = min(rows - s, cap)
        if count <= 0 or s + count > rows:
            fail("slice overflow")
        out.append((s, count))
        s += count
    return out


def starts(names, tensors, cold, balance):
    """Every PI source start and size the decoder can issue."""
    out = []
    for src, dst, n in cold:
        if n < 16 or (src | n) & 7:
            fail("cold alignment")
        out.append(("cold", src, n, "cold"))
    for name in names:
        cart, ram, rows, cols, planes = tensors[name]
        if ram:
            continue
        if rows % 32 or cols % 64:
            fail("stream geometry")
        groups, total = cols // 64, rows // 32
        if groups < 1 or groups > 18 or total < 1:
            fail("stream groups")
        per_plane = total * groups * 1032
        for plane in range(planes):
            base = cart + plane * per_plane
            for split in (0, 1):
                for s, count in plan(groups, planes, total, balance, split):
                    size = count * groups * 1032
                    if size > 99072 or (size & 7):
                        fail("slice size")
                    out.append(("stream", base + s * groups * 1032, size, name))
    return out


def bus_of(src, d):
    pivot = d["L1_PIVOT"]
    if src < pivot:
        if src + 16 > pivot:
            fail("fetch crosses pivot")
        return d["L1_BASE0"] + src
    return d["L1_BASE1"] + src - pivot


def capsule_view(capsule, manifest, bus, size):
    rom = bus - BUS0
    offset = 0
    for lo, hi in manifest["image"]["segments"]:
        if lo <= rom and rom + size <= hi:
            return capsule[offset + rom - lo:offset + rom - lo + size]
        offset += hi - lo
    fail("fetch outside one capsule segment")


def build(capsule, manifest, model, balance):
    names, tensors, cold, d = parse_model(model)
    if hashlib.sha256(capsule).hexdigest() != manifest["capsule"]:
        fail("capsule mismatch")
    if d["L1_PIVOT"] != manifest["image"]["pivot"]:
        fail("pivot mismatch")
    if d["L1_CART_BYTES"] != manifest["image"]["logical_bytes"] or len(capsule) != d["L1_CART_BYTES"]:
        fail("cart length mismatch")
    if balance not in (0, 1):
        fail("unsupported balance")
    items = starts(names, tensors, cold, balance)
    entries = {}
    for kind, src, n, name in items:
        if src<0 or src%8 or n<16 or n%8 or src+n>d["L1_CART_BYTES"]:
            fail("start outside cart")
        bus = bus_of(src, d)
        if src < d["L1_PIVOT"] < src+n:
            fail("fetch crosses the SC64 hole")
        if len(capsule_view(capsule, manifest, bus, n)) != n:
            fail("short fetch")
        head = capsule_view(capsule, manifest, bus, 16)
        if head != capsule[src:src+16]:
            fail("bad start mapping")
        old = entries.get(bus)
        if old is not None and old != head:
            fail("duplicate start with different data")
        entries[bus] = head
    return sorted(entries.items()), items, d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--capsule", type=Path, default=Path("capsule.bin"))
    p.add_argument("--manifest", type=Path, default=Path("manifest.json"))
    p.add_argument("--model", type=Path, default=Path("model.h"))
    p.add_argument("--balance", type=int, choices=(0, 1), default=0)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    capsule = a.capsule.read_bytes()
    manifest = json.loads(a.manifest.read_bytes())
    entries, items, d = build(capsule, manifest, a.model.read_text(), a.balance)
    if any(bus % 8 for bus, _ in entries):
        fail("unaligned bus")
    print("/* Generated from the exact capsule and model.h. %d starts, balance %d. */"
          % (len(entries), a.balance))
    print("static const uint32_t start_bus[%d] = {" % len(entries))
    for i in range(0, len(entries), 8):
        print("  " + ", ".join("0x%08xu" % b for b, _ in entries[i:i + 8]) + ",")
    print("};")
    print("static const uint32_t start_word[%d][4] = {" % len(entries))
    for _, h in entries:
        print("  {" + ", ".join("0x%08xu" % int.from_bytes(h[i:i + 4], "big")
                                for i in (0, 4, 8, 12)) + "},")
    print("};")
    if a.report:
        classes = {}
        per_tensor = {}
        for kind, src, n, name in items:
            cls = ("cold" if kind == "cold" else
                   "expert" if name.startswith("M_CORE_") else
                   "dense" if name.startswith("M_DENSE") else "stream")
            row = per_tensor.setdefault(name, dict(kind=kind, classification=cls,
                                                   fetches=0, buses=set(), bytes=0))
            row["fetches"] += 1
            row["bytes"] += n
            row["buses"].add(bus_of(src, d))
            classes[cls] = classes.get(cls, 0) + 1
        tensors_report = []
        for name in sorted(per_tensor, key=lambda k: (per_tensor[k]["kind"] != "cold", k)):
            row = per_tensor[name]
            tensors_report.append(dict(name=name, kind=row["kind"],
                                       classification=row["classification"],
                                       fetches=row["fetches"], starts=len(row["buses"]),
                                       bytes=row["bytes"]))
        a.report.write_text(json.dumps(dict(
            balance=a.balance, starts=len(entries), fetches=len(items),
            classes=classes, by_class={k: sorted(v) for k, v in
                                       ((c, [r["name"] for r in tensors_report
                                             if r["classification"] == c])
                                        for c in set(classes))},
            tensors=tensors_report,
            table_bytes=len(entries) * 20, aligned=all(bus % 8 == 0 for bus, _ in entries),
            capsule=manifest["capsule"],
            tables=dict(start_bus=len(entries) * 4, start_word=len(entries) * 16)),
            indent=2, sort_keys=True) + "\n")
