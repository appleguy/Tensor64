"""TBZP measures completed 64 KiB jobs, including rejected sample phases."""
import re

END = "TBZP,END,rate=1,mask=255,drain=1,release=1"
NO_CART = "TBZP,NO_CART,issued=0"
LBA = 15668224
FIELDS = "p start echo last off posted compared lba bad timeout diff sd pi"
HEX = {"start", "echo", "last", "off", "boot"}


def _parse(row, kind, fields):
    keys = fields.split()
    parts = row.split(",")
    if parts[:2] != ["TBZP", kind] or len(parts) != len(keys)+2:
        raise ValueError(f"TBZP missing or misplaced {kind}")
    result = {}
    for item,key in zip(parts[2:], keys):
        name, _, value = item.partition("=")
        if name != key or not re.fullmatch("[0-9a-f]{8}" if key in HEX else "[0-9]+", value):
            raise ValueError(f"TBZP malformed {kind} {key}")
        result[key] = int(value, 16 if key in HEX else 10)
    return result


def _check(r, p, *, fast=False, runs=1):
    if not runs:
        if any(r.values()):
            raise ValueError("TBZP unexpected recovery")
        return
    start = 0x5d015353 | (p << 20) if fast else 0x5353
    echo = 0x80400000 if fast else 0x80000000
    if (r["p"], r["start"], r["echo"]) != (p, start, echo):
        raise ValueError("TBZP phase or clock echo mismatch")
    posted, done = r["posted"], r["compared"]
    error = r["last"] & 0x70000000
    if (not r["sd"] or bool(done) != bool(r["pi"]) or r["diff"] > 65536 or
            not 1 <= posted <= 16*runs or done != posted-bool(error)):
        raise ValueError("TBZP transfer count or clock mismatch")
    failed = bool(error or r["diff"])
    if failed:
        if not fast or r["lba"] != LBA+(posted-1)*128:
            raise ValueError("TBZP control, recovery or failed LBA")
    elif r["lba"] or posted != 16*runs:
        raise ValueError("TBZP incomplete pass")
    if error:
        if error not in (0x50000000,0x60000000,0x70000000) or r["diff"]:
            raise ValueError("TBZP invalid terminal error")
        timeout = int(bool(error & 0x20000000))
        if (r["timeout"], r["bad"]) != (timeout, 1-timeout):
            raise ValueError("TBZP terminal error kind")
        last = 0x8f000000 | error | (done << 16) | posted
    else:
        if r["bad"] or r["timeout"]:
            raise ValueError("TBZP spurious error")
        # A new start resets both indices, including each recovery.
        last = echo | ((posted-1)%16+1)*0x10001
    if r["last"] != last or r["off"] != (last & 0x703f003f):
        raise ValueError("TBZP HEAD, TAIL or OFF mismatch")
    return not failed


def validate(lines, *, physical=True):
    if isinstance(lines,str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5] == ","]
    if not physical and rows == [NO_CART]:
        return dict(physical=False, terminal=NO_CART)
    if (not physical or len(rows)!=15 or rows[:2]!=["TBZP,READY,aux=54425a50",
            "TBZP,START,aux=54425a50"] or rows[-1]!=END or
            not rows[2].startswith("TBZP,MEDIA,build=tbzp29,")):
        raise ValueError("TBZP requires fresh AUX, full sweep and handback")
    media = _parse(rows[2].replace(",build=tbzp29","",1), "MEDIA",
                   "lba sectors hz flags c1 init after")
    if ((media["lba"],media["sectors"],media["hz"]) != (LBA,2048,46875000)
            or media["flags"] & 7 != 7 or media["c1"] != media["after"]):
        raise ValueError("TBZP media or config handback")
    control = _parse(rows[3],"CONTROL",FIELDS)
    _check(control,0)
    phases = [_parse(row,"PHASE",FIELDS) for row in rows[4:12]]
    passed = sum(1<<p for p,r in enumerate(phases) if _check(r,p,fast=True))
    recovery = _parse(rows[12],"RECOVERY",FIELDS)
    recoveries = 8-passed.bit_count()
    _check(recovery,0,runs=recoveries)
    state = _parse(rows[13],"STATE","passed calls stages arms restores sd pi boot guards aux error")
    lists = [control,*phases,recovery]
    jobs = 16+sum(r["compared"] for r in lists)
    reference = {k:state[k]-sum(r[k] for r in lists) for k in ("sd","pi")}
    if (state["passed"] != passed or min(reference.values()) <= 0 or
            any(state[k]!=jobs for k in ("calls","stages","arms","restores")) or
            (state["boot"],state["guards"],state["aux"],state["error"]) != (0x03071240,1,1,0)):
        raise ValueError("TBZP mask, accounting or restore mismatch")
    return dict(physical=True, terminal=END, hz=media["hz"], media=media, reference=reference,
                control=control, phases=phases, passed=passed, recovery=recovery,
                recoveries=recoveries, state=state)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
