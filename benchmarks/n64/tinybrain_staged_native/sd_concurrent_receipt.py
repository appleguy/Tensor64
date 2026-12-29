"""TBZC step5r2 comparison. A posted request need not still be busy at PI issue."""
import re

END = "TBZC,END,phase=4,drain=1,release=1"
NO_CART = "TBZC,NO_CART,issued=0"
LBA = 15668224
FIELDS = "i start echo last off posted compared diff pending busy still wait pi wall settle total"


def _row(line, kind, fields):
    names = fields.split()
    pattern = "TBZC," + kind + "".join(
        f",{k}=" + ("([0-9a-f]{8})" if k in ("start", "echo", "last", "off", "boot")
                    else "([0-9]+)") for k in names)
    match = re.fullmatch(pattern, line)
    if not match:
        raise ValueError(f"TBZC invalid {kind}")
    return {k: int(v, 16 if k in ("start", "echo", "last", "off", "boot") else 10)
            for k, v in zip(names, match.groups(), strict=True)}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [line.strip() for line in lines if line.startswith("TB") and line[4:5] == ","]
    if not physical and rows == [NO_CART]:
        return dict(physical=False, terminal=NO_CART)
    if (not physical or len(rows) != 9 or rows[-1] != END or
            rows[:2] != ["TBZC,READY,aux=54425a43", "TBZC,START,aux=54425a43"]):
        raise ValueError("TBZC requires fresh AUX and all four arms through handback")
    media = _row(rows[2], "MEDIA,build=tbzc29", "lba sectors hz flags c1 init after")
    if (media["lba"] != LBA or media["sectors"] != 2048 or media["hz"] != 46875000 or
            media["flags"] & 7 != 7 or media["c1"] != media["after"]):
        raise ValueError("TBZC reference or mapping")
    arms = []
    for i, line in enumerate(rows[3:7]):
        a = _row(line, "ARM", FIELDS)
        echo = 0x80400000 if i >= 2 else 0x80000000
        if (a["i"] != i or a["start"] != (0x5d415353 if i >= 2 else 0x5353)
                or a["echo"] != echo or a["last"] != echo | 0x200020 or a["off"] != 0x200020
                or a["posted"] != 32 or a["compared"] != 32 or a["diff"]):
            raise ValueError("TBZC rate, payload or drain")
        if (max(a["busy"], a["still"]) > a["pending"] or a["pending"] > (31 if i & 1 else 0)
                or not a["wait"] or not a["pi"] or a["wait"] + a["pi"] > a["wall"]
                or a["settle"] < 234375 or not a["wall"] + a["settle"] <= a["total"] < 2**32):
            raise ValueError("TBZC timing or overlap sample")
        arms.append(a)
    state = _row(rows[7], "STATE", "calls stages arms restores sectors boot guards aux error")
    if state != dict(calls=144, stages=144, arms=144, restores=144, sectors=10240,
                     boot=0x03071240, guards=1, aux=1, error=0):
        raise ValueError("TBZC incomplete transfer or restore")
    return dict(physical=True, terminal=END, hz=media["hz"], media=media, arms=arms, state=state)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
