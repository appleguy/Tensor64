"""Generate immutable real-model transfer vectors and their independent checks.

Run from a Tensor64 checkout. Only this HOST step needs the model artifacts.
join.py and the ROM use a sealed transfer list and never call the trainer.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from codesign.event_sim.l1_sc64 import BANK, BASE, MATRIX, STRIPE, layout

PROJECTIONS = ((0,"gate"), (0,"up"), (1,"gate"), (1,"up"), (0,"down"), (1,"down"))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def verify_partition(blocks, n):
    pos = 0
    for src, size in sorted(blocks):
        if pos != src or size <= 0:
            raise ValueError(f"gap or overlap at {pos}, next {src}")
        pos += size
    if pos != n:
        raise ValueError(f"short sweep {pos} of {n}")


def projections(boot, letter, expert, kind, split=False):
    base = boot["tensors"][f"core.{letter}.{kind}"]["cart"] + expert * MATRIX
    for count in (12, 3, 1) if split else (12, 4):
        yield base, count * STRIPE
        base += count * STRIPE


def stream(boot, fixed, pairs):
    assert len(pairs) == 15
    yield from fixed[1]
    for site, selected in enumerate(pairs):
        assert len(selected) == 2 and selected[0] != selected[1] and max(selected) < 29
        for slot, kind in PROJECTIONS:
            yield from projections(boot, site % 5, selected[slot], kind,
                                   split=(slot == 1 and kind == "down"))
    yield from fixed[2]


def generate(co, tag, capsule, out):
    if not __debug__:
        raise RuntimeError("assertions required")
    def get(name):
        return (co / "deployment" / name.replace("TAG", tag)).read_bytes()
    boot = json.loads(get("l1-boot-v3-TAG-20261212.json"))
    media = layout(boot)
    proof = json.loads(get("l1-boot-replay-TAG-20261212.json"))
    raw = get("l1-cart-v3-index-TAG-20261212.json")
    ix = json.loads(raw)
    seal = json.loads((co / "parent" / f"l1-seal-{tag}-20261212.json").read_bytes())
    routes = get("l1-packed-routes-TAG-c13-full-20261212.jsonl")
    log = list(map(json.loads, routes.splitlines()))
    parent, native, ids = log[:3]
    spans = boot["memory"]["spans"]
    assert proof["status"] == "passed" and proof["boundaries"] == spans
    assert len(capsule) == media.length and digest(capsule) == proof["capsule_sha256"]
    assert digest(raw) == boot["index_sha256"] == native["index"]
    assert digest(capsule[:ix["cartridge_payload"]]) == ix["cart_sha256"] == boot["cart_sha256"] == native["cart"]
    patch = boot["correction"]
    assert patch["size"] == 1040 and patch["rdram"] == boot["tensors"]["header"]["rdram"] + 640
    assert digest(capsule[640:1680]) == patch["sha256"] == native["patch"] == ix["down_patch"]["sha256"]
    assert parent["event"] == "parent" and parent["sha"] == seal["sha256"] and seal["step"] == ids["step"]
    assert ids["pack"] == ix["down_patch"]["pack_sha256"] and ids["variant"] == "full"
    assert log[-1]["event"] == "exit" and log[-1]["status"] == "completed"
    rows = [r for r in log if r["event"] == "row"]
    assert [r["i"] for r in rows] == list(range(512))
    # Choose a single real window with all 128 positions live, no fabricated routes.
    def decode(r):
        v = base64.b64decode(r["ids"], validate=True)
        assert len(v) == 128 * 30
        return v
    row = next(r for r in rows if max(decode(r)) < 29)
    routes0 = decode(row)
    banks = [spans["bank0"][0], spans["bank1"][0]]
    assert all(spans["bank"+str(i)][1] == addr+BANK for i, addr in enumerate(banks))
    low, high = spans["scratch"][0], (spans["expert_guard"][1] + 15) & ~15
    assert low == 0xb0000 and high <= 0x740000 and low == spans["runtime_ui"][1]
    out_of_banks = [(low, banks[0]), (banks[0]+BANK, banks[1]), (banks[1]+BANK, high)]
    ram = bytearray(b"\xa5") * high
    commands, phases, coverage = [], [], []
    def transfer(src, dst, size):
        assert not (dst & 15) and low <= dst < dst+size <= high
        part = capsule[src:src+size]
        commands.append([BASE+media.offset(src, size), dst, size, crc32(part)])
        ram[dst:dst+size] = part

    def record(name, start, **extras):
        block = commands[start:]
        phases.append(dict(phase=name, first=start, count=len(block),
                           size=sum(t[2] for t in block), ram_crc=crc32(ram[low:]), **extras))
    for src, dst, n in boot["transfers"]:
        assert any(a <= dst < dst+n <= b for a,b in out_of_banks)
        transfer(src, dst, n)
        coverage.append((src, n))
    # Check the cold plan against the individual tensor destinations.
    fixed = {1: [], 2: []}
    for name, t in sorted(boot["tensors"].items(), key=lambda kv: kv[1]["cart"]):
        if t["target"] == "stream":
            parts = ix["tensors"][name]["parts"]
            assert parts[0][3] == t["cart"] and sum(p[-1] for p in parts) == t["size"]
            # The exporter groups at 72 tiles. The 96-tile runtime cuts only at
            # complete 32-row blocks and can span adjacent exporter parts.
            cursor = t["cart"]
            groups = 18 if ".ffn.down." in name else 8
            for plane, first_row, count, addr, n in parts:
                assert plane == 0 and first_row % 32 == 0 and count % 32 == 0
                assert addr == cursor == t["cart"] + first_row//32 * groups * 1032
                assert n == count//32 * groups * 1032
                cursor += n
            cap = (96//groups) * groups * 1032
            for start in range(t["cart"], cursor, cap):
                fixed[int(name.split(".")[1])].append((start,min(cap,cursor-start)))
        elif t["target"] != "routed":
            dst, n, src = t["rdram"], t["size"], t["cart"]
            assert ram[dst:dst+n] == capsule[src:src+n]
    assert ram[patch["rdram"]:patch["rdram"]+1040] == capsule[640:1680]
    record("cold", 0)
    assert phases[0]["count"] == 33 and phases[0]["size"] == 5258184
    sweep = fixed[1] + fixed[2]
    assert len(sweep) == 24 and sum(n for _,n in sweep) == 1849344
    for letter in range(5):
        for kind in ("gate", "up", "down"):
            for expert in range(29):
                sweep.extend(projections(boot, letter, expert, kind))
    verify_partition(coverage + sweep, media.length)
    def fill(name, xs, **extra):
        start = len(commands)
        for i,(src,n) in enumerate(xs):
            assert n <= BANK and n % 1032 == 0
            transfer(src, banks[i%2], n)
        record(name, start, **extra)
    fill("sweep", sweep)
    for x in (0, 63, 127):
        pairs = [list(routes0[a:a+2]) for a in range(30*x, 30*(x+1), 2)]
        fill(f"token{x}", stream(boot, fixed, pairs), row=row["i"], position=x, pairs=pairs)
        assert phases[-1]["count"] == 219 and phases[-1]["size"] == boot["per_token_total"] == 13737984
    doc = dict(schema="t64.lboot.1", image=media.describe(), tag=tag,
               capsule=digest(capsule), parent=parent["sha"], index=digest(raw),
               patch=patch["sha256"], routes=digest(routes), ram=[low, high], banks=banks,
               phases=phases, commands=commands)
    data = json.dumps(doc, sort_keys=True, separators=(",",":")).encode() + b"\n"
    h = [f'#define MANIFEST_SHA "{digest(data)}"', f'#define CAPSULE_SHA "{digest(capsule)}"',
         f'#define LOWER {low}u', f'#define UPPER {high}u', f'#define PHASES {len(phases)}u',
         "static const phase_t phases[PHASES] = {"]
    h.extend("{%du,%du,%du,0x%08xu}," % (p["first"],p["count"],p["size"],p["ram_crc"]) for p in phases)
    h.append("};\nstatic const command_t commands[] = {")
    h.extend("{0x%08xu,0x%08xu,%du,0x%08xu}," % tuple(c) for c in commands)
    h.append("};\n")
    out.mkdir(exist_ok=False)
    (out/"manifest.json").write_bytes(data)
    (out/"manifest.h").write_text("\n".join(h))
    print(digest(data), [(p["phase"],p["count"],p["size"]) for p in phases])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("co", type=Path)
    p.add_argument("tag")
    p.add_argument("capsule", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    generate(a.co, a.tag, a.capsule.read_bytes(), a.output)
