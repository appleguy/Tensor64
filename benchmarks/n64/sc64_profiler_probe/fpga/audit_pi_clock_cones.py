"""Read only: attribute the reported 100 MHz setup errors of the matched PI pair."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from audit_retained_trace import CLK, COUNT, one

CASES = {
    "control": "route_async_seed27/out/route.twr",
    "constrained": "site-ncd.rhrUhw/arm-r24c13c/out/route.twr",
}
ERROR = r"^Error: The following path exceeds requirements by (\d+\.\d+)ns$"
DATA = r"^ +Delay: +(\d+\.\d+)ns +\((\d+\.\d+)% logic, (\d+\.\d+)% route\), (\d+) logic levels?\."
ROUTE = r"^ROUTE +\d+ +(\d+\.\d+) +(\S+) to +(\S+) +(\S+)"


def ps(ns):
    return int(Decimal(ns) * 1000)


def parse(trace):
    setup = trace.split("Lattice TRACE Report - Hold", 1)[0]
    block = one(r"^Preference: " + CLK + r"\n([\s\S]*?)(?=^Preference: )", setup)
    scored, errors = map(int, one(COUNT, block))
    cap = int(one(r"^Report level: .*limited to (\d+) items per preference", setup))
    pieces = re.split(ERROR, block, flags=re.M)
    paths = []
    for violation, record in zip(pieces[1::2], pieces[2::2], strict=True):
        record = record.split("\nPassed:", 1)[0]
        source = one(r"^ +Source:.*? (\S+) +\(from clk \+\)", record)
        sink = one(r"^ +Destination:.*? (\S+) +\(to clk \+\)", record)
        delay, logic, route, levels = one(DATA, record)
        data_path = one(r"^ +Data path .*:\n([\s\S]*?)(?=^ +-{4,})", record)
        arcs = [
            {"ps": ps(ns), "from": a, "to": b, "net": net}
            for ns, a, b, net in re.findall(ROUTE, data_path, re.M)
        ]
        if not arcs or not ps(violation):
            raise ValueError("missing physical route arcs or nonpositive setup error")
        paths.append({
            "source": source, "sink": sink, "violation_ps": ps(violation),
            "data_ps": ps(delay), "logic_pct": float(logic),
            "route_pct": float(route), "logic_levels": int(levels),
            "route_arcs": [arc for arc in arcs if arc["ps"]],
        })
    if len(paths) != min(errors, cap):
        raise ValueError("reported setup error count does not match TRACE cap")
    shared = Counter(
        arc for path in paths for arc in {
            (arc["ps"], arc["from"], arc["to"], arc["net"]) for arc in path["route_arcs"]
        }
    )
    return {
        "items_scored": scored, "setup_errors": errors, "verbose_cap": cap,
        "errors_without_detail": errors - len(paths),
        "distinct_logical_endpoint_pairs": len({(p["source"], p["sink"]) for p in paths}),
        "module_pairs": dict(Counter(f'{p["source"].split("/")[0]} -> {p["sink"].split("/")[0]}' for p in paths)),
        "shared_route_arcs": [
            {"count": count, "ps": arc[0], "from": arc[1], "to": arc[2], "net": arc[3]}
            for arc, count in sorted(shared.items(), key=lambda row: (-row[1], -row[0][0], row[0]))
            if count > 1
        ],
        "paths": [{k: v for k, v in p.items() if k != "route_arcs"} for p in paths],
    }


def audit(root):
    prior = json.loads(Path(__file__).with_name("pi_read_placement_receipt.json").read_text())
    result = {}
    for label, relative in CASES.items():
        raw = (root / relative).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != prior[label]["trace_sha256"]:
            raise ValueError(f"{label} report SHA256 mismatch")
        report = parse(raw.decode("ascii"))
        if report["setup_errors"] != prior[label]["clk_setup"]:
            raise ValueError(f"{label} inconsistent clock setup count")
        result[label] = {"trace_sha256": digest, **report}
    return result


def audit_expanded(root, expanded):
    """Verify same input hashes and reproduce the original ten rows before extending."""
    retained = audit(root)["constrained"]
    prior = json.loads(Path(__file__).with_name("pi_read_placement_receipt.json").read_text())
    arm = root / CASES["constrained"]
    local = {
        "route.ncd": hashlib.sha256(arm.with_suffix(".ncd").read_bytes()).hexdigest(),
        "async.prf": hashlib.sha256((arm.parent.parent / "input/async.prf").read_bytes()).hexdigest(),
    }
    remote = {file: digest for digest, file in (line.split() for line in
              (expanded / "input.sha256").read_text().splitlines())}
    if local != remote or local["route.ncd"] != prior["constrained"]["ncd_sha256"]:
        raise ValueError("expanded TRACE input mismatch")
    raw = (expanded / "route.twr").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "b10e23158cdbd891d6ce9cffde64a4d1ead230697cf57728407622113628842f":
        raise ValueError("expanded TRACE SHA256 mismatch")
    report = parse(raw.decode("ascii"))
    verify_expansion(retained, report)
    return {"trace_sha256": digest, "input_sha256": local, **report}


def verify_expansion(old, new):
    if (new["errors_without_detail"] or new["verbose_cap"] <= old["verbose_cap"]
        or any(new[k] != old[k] for k in ("items_scored", "setup_errors"))
        or Counter(map(json.dumps, new["paths"][:len(old["paths"])]))
        != Counter(map(json.dumps, old["paths"]))):
        raise ValueError("expanded TRACE did not replicate and complete the original details")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--expanded", type=Path)
    options = cli.parse_args()
    result = (audit_expanded(options.root, options.expanded) if options.expanded
              else audit(options.root))
    print(json.dumps(result, indent=2, sort_keys=True))
