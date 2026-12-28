"""Physical V6PA rotation and insertion. Clock one phase build per position on reuse."""
from argparse import ArgumentParser
from itertools import product
import json
from math import ceil
from statistics import fmean
import sys

from . import v6_kv_append_price as kv


TARGET = "v6-position-append"
ROM = "d721d0ee2022c765d7ec2deec0d8263019e00948de09ca72131229c7805a5a5c"
POSITIONS = (0, 31, 63, 64, 127)
ARMS = "rhfssfhr"
HZ = 46_875_000
FIELDS = ("phase_count", "rotate_append", "wall")
N = 12
# One rotary + insert per position, then one live reader for each query.
# Use a same-binary control on each side of the split-insertion change.
MODES = {"r": ("r", "h"), "h": ("h", "h"), "f": ("f", "f"),
         "s": ("s", "f"), "t": ("s", "t")}


def score(receipt):
    if (receipt.get("status") != "complete" or receipt.get("evidence") != "physical-capture"
            or receipt.get("target") != TARGET or receipt.get("state") != TARGET
            or receipt.get("rom_zhash") != ROM or not receipt.get("readback_verified")
            or not receipt.get("sram_before") or receipt["sram_before"] != receipt.get("sram_after")
            or not receipt["result"].get("timing_usable")):
        raise ValueError("requires the V6PA physical capture")
    rows = receipt["result"]["cases"]
    groups = {}
    for i, ((pos, lastq, arm), case) in enumerate(zip(product(POSITIONS, (1, 0), ARMS), rows, strict=True)):
        if ((case["pos"], case["lastq"], case["arm"], case["id"], case["ok"]) != (pos, lastq, arm, i, 1)
                or any(case[k] for k in ("q_bad", "kv_bad", "phase_bad", "guard_bad"))):
            raise ValueError("unexpected V6PA condition or failed oracle")
        sums = dict.fromkeys(FIELDS, 0)
        for layer, t in zip(range(N), case["layers"], strict=True):
            if (t["layer"], t["q"], t["build"], t["id"]) != (
                    layer, int(layer < N-1 or lastq), int(arm == "r" or layer == 0), i):
                raise ValueError("wrong layer, query or phase")
            s, phase, end = (t[k] for k in ("start","phase","end"))
            construction = (phase-s) % 2**32
            wall = (end-s) % 2**32
            if not 0 < construction < wall < 2**31 or (construction, wall-construction, wall) != tuple(
                    t[k] for k in FIELDS):
                raise ValueError("raw layer clock mismatch")
            for k in FIELDS:
                sums[k] += t[k]
        if any(sums[k] != case[k] for k in FIELDS):
            raise ValueError("inconsistent layer sums")
        groups.setdefault((pos,lastq,arm), []).append(case)

    points, metrics = {}, dict(cases=len(rows), layers=len(rows)*N)
    for pos,lastq in product(POSITIONS,(1,0)):
        condition = f"p{pos}_q{lastq}"
        modes = {}
        for arm in "rhfs":
            pair = groups[pos,lastq,arm]
            # Mirrored order around the center of each eight-case group.
            layers = [{k:fmean(s["layers"][j][k] for s in pair) for k in FIELDS} for j in range(N)]
            modes[arm] = dict(layers=layers, samples=[s["wall"] for s in pair],
                              **{k:sum(t[k] for t in layers) for k in FIELDS})
            for k in FIELDS:
                metrics[f"{condition}_{arm}_{k}"] = modes[arm][k]
        for left,right in ("rh","hf","fs","rs"):
            label = f"{condition}_{left}_minus_{right}"
            metrics[label] = modes[left]["wall"]-modes[right]["wall"]
            metrics[label+"_wins"] = sum(a>b for a,b in zip(modes[left]["samples"],modes[right]["samples"]))
        points[condition] = modes
    return dict(evidence="MEASURED-PHYS", hz=HZ, rom_zhash=ROM, points=points,
                units="Count", metrics=metrics)


def interpolate(panel, arm, pos, layer, query):
    """Time one layer only. Position zero has the libm zero-angle path.

    Reuse the first measured nonzero position through 31. Interpolate later
    nonzero costs, keeping a distinct value on each side of the storage seam.
    """
    if arm not in ("r","h","f","s") or not 0 <= pos <= 127 or not 0 <= layer < N:
        raise ValueError("unknown rotary sample")
    if not query and layer != N-1:
        raise ValueError("only the last layer can omit its query")
    def value(p):
        return panel["points"][f"p{p}_q{int(query)}"][arm]["layers"][layer]["wall"]
    if pos == 0:
        return ceil(value(0))
    lo = max((p for p in POSITIONS if 0 < p <= pos), default=31)
    hi = next(p for p in POSITIONS if p >= pos)
    if lo == hi:
        return ceil(value(lo))
    return ceil((value(lo)*(hi-pos) + value(hi)*(pos-lo))/(hi-lo))


def reader_shares(panel, arm, live):
    """Use the measured lean wall once. Instrumented shares are diagnostic."""
    wall = kv.interpolate(panel, arm, live)
    sample = panel["diag"][str(64 if live <= 64 else 65 if live < 97 else 128)][arm]
    total = sum(sample[k] for k in ("qk","soft","av"))
    qk = round(sample["qk"] * wall / total)
    soft = round(sample["soft"] * wall / total)
    return qk, soft, wall-qk-soft


def clock(position, attention, mode):
    rotation, reader = MODES[mode]
    expected = kv.TILE_ROM if mode in ("s", "t") else kv.ROM
    for panel, rom in ((position, ROM), (attention, expected)):
        if (panel["rom_zhash"],panel["evidence"],panel["hz"]) != (rom,"MEASURED-PHYS",HZ):
            raise ValueError("requires matched position and attention panels")
    # Position is zero based. Reader lengths include the current token.
    return dict(mode=mode, rotation=rotation, reader=reader, position_rom=ROM, reader_rom=expected,
                insert=[[interpolate(position,rotation,p,layer,True) for layer in range(N)] for p in range(128)],
                last_kv=[interpolate(position,rotation,p,N-1,False) for p in range(128)],
                attention=[reader_shares(attention,reader,p+1) for p in range(128)])


def install(cal, root, mode):
    if not cal:
        raise ValueError("V6PA requires the packet projection clock")
    base = root/"attention/append"
    attention = base/"tiles" if mode in ("s","t") else base
    return dict(cal, kv_clock=clock(json.loads((base/"rotary/score.json").read_text()),
                                    json.loads((attention/"score.json").read_text()),mode))


def window(prices, layer, start, rows, qrows):
    """Return insertion Count and grouped reader shares for one tile of a layer."""
    if (start is None or not (0 <= start < start+rows <= 128 and 0 <= layer < N
                              and 0 <= qrows <= rows) or (layer != N-1 and rows != qrows)):
        raise ValueError("invalid KV tile or query schedule")
    stop = start+rows
    first_query = stop-qrows
    insert = sum(prices["last_kv"][p] if p < first_query else prices["insert"][p][layer]
                 for p in range(start,stop))
    reader = tuple(sum(prices["attention"][p][i] for p in range(first_query,stop)) for i in range(3))
    return insert, reader


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(score(json.load(sys.stdin)), allow_nan=False, indent=2))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.127
