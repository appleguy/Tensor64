"""Validate both live34 traces, including every eligible O checkpoint."""
import argparse
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("output_emit", Path(__file__).with_name("emit.py"))
emit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(emit)
END = "V6OP,END,mode=boot,cases=10,errors=0,restored=1"


def reader():
    scope = dict(__name__="paired_reader", ARMS=emit.ARMS, donor=emit.base.donor,
                 once=emit.once, pinned=emit.base.pinned)
    code = emit.derived(emit.source("check_receipt.py"))
    exec(emit.once(code, "from emit import ARMS, donor, once, pinned", ""), scope)
    return scope["validate"]


def fields(row):
    return {k: int(v, 0) for k, v in (pair.split("=", 1) for pair in row.split(",")[2:])}


def check_band(i, lo, hi, pi, log, enabled):
    """Replay piece ownership. At each hit join the old and open the next."""
    pos = sum(p["clear"] <= lo for p in pi)
    hit = log["hit"]
    mask = 0
    for bit in range(7):
        if not enabled or pos+1 >= len(pi) or pi[pos+1]["band"] >= 20+i+4:
            break
        if pi[pos]["lo"] > hi:
            raise ValueError("missing active PI piece")
        mask |= 1 << bit
        if hit & (1 << bit):
            if pi[pos]["busy"] or not lo <= pi[pos]["join"] <= pi[pos+1]["len"] <= hi:
                raise ValueError("checkpoint did not dispatch successor")
            pos += 1
    if mask != log["checked"] or hit & ~mask or (pos < len(pi) and pi[pos]["clear"] <= hi):
        raise ValueError("inconsistent checkpoint masks or join")
    paid, busy = log["paid_hit"], log["paid_busy"]
    if (paid < 0 or busy < 0 or bool(paid) != bool(hit) or bool(busy) != bool(mask ^ hit)
            or paid+busy > hi-lo):
        raise ValueError("inconsistent probe intervals")


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.rstrip() for s in lines if s.startswith("V6OP,")]
    if not lines or lines[-1] != END:
        raise ValueError("missing terminal")
    image, = [s for s in lines if s.startswith("V6OP,IMAGE,")]
    boot = int(image.split(",boot=")[1].split(",")[0], 0)
    if f",aux={int(physical)}," not in image or (physical and boot != 0x03071240):
        raise ValueError("unexpected AUX or physical timing")
    if any(int(s.split(",boot=")[1].split(",")[0], 0) != boot
           for s in lines if s.startswith("V6OP,PROFILE,")):
        raise ValueError("boot tuple changed")
    logs = [fields(s) for s in lines if s.startswith("V6OP,PROBE,")]
    if [(p["id"], p["band"]) for p in logs] != [(j, i) for j in (8, 9) for i in range(12)]:
        raise ValueError("missing or duplicate probe rows")
    result = reader()([s for s in lines if not s.startswith("V6OP,PROBE,")], "boot")
    for case in result["cases"]:
        case["o_wall"] = case["total"]-case["phases"]["o"]
        case["after_qkv"] = case["total"]-case["qkv"]
    for j in (8, 9):
        case = result["cases"][j]
        pi = case["pi"][24:]
        row, = [s for s in lines if s.startswith(f"V6OP,CASE,id={j},")]
        start = int(row.split(",start=")[1].split(",")[0])
        bands = [fields(s) for s in lines if s.startswith(f"V6OP,O,id={j},")]
        case["probes"] = [p for p in logs if p["id"] == j]
        for i, (band, log) in enumerate(zip(bands, case["probes"], strict=True)):
            lo, hi = ((band[k]-start) & 0xffffffff for k in ("lo", "hi"))
            check_band(i, lo, hi, pi, log, j == 9)
        case["o_observed"] = sum(p["idle"]-p["len"] for p in pi)
        case["o_join_poll"] = sum(p["idle"]-p["join"] for p in pi)
        case["o_setup_clear"] = sum(p["len"]-p["lo"]+p["clear"]-p["idle"] for p in pi)
    result["output_minus_control"] = []
    for i in range(0, 8, 2):
        c, o = sorted(result["cases"][i:i+2], key=lambda item: item["arm"])
        result["output_minus_control"].append({k: o[k]-c[k] for k in
                                               ("total", "o_wall", "after_qkv", "qkv")})
    result["rows"] = len(lines)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--ares", action="store_true")
    args = cli.parse_args()
    print(json.dumps(validate(args.receipt.read_text(), physical=not args.ares), indent=2))
