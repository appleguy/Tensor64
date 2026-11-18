"""Read-only aggregate of retained C1 SD-safe Diamond TRACE/PAR reports.

This only audits the named archive; it never invokes Diamond, signs an image,
or proves external pad timing, hardware boot behavior, or flash admission.
"""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

SEEDS = (13, 17, 19, 23, 27, 29, 31, 37, 41, 43, 47, 53, 59, 67, 73, 89, 97)
LPF_SHA = "a0e6cdce349061fb229fd1542787d6cd51303f4b1651bf8a13feba503246d8a9"
NET = r'MAXDELAY NET "([^"\r\n]+)" (\d+(?:\.\d+)?)\s*ns\s*;'
CLK = r'FREQUENCY NET "clk" 100\.000000 MHz ;'
COUNT = r"(\d+) items? scored, (\d+) timing errors? detected\."
NUM = r"(\d+\.\d+)"


def one(pattern, source):
    matches = re.findall(pattern, source, re.M)
    if len(matches) != 1:
        raise ValueError(f"expected one report field: {pattern!r}, got {len(matches)}")
    return matches[0]


def parse_route(trace, par, budgets):
    if trace.count("Lattice TRACE Report - Setup,") != 1 or trace.count("Lattice TRACE Report - Hold,") != 1:
        raise ValueError("expected both complete TRACE setup and hold sections")
    setup_text, _ = trace.split("Lattice TRACE Report - Hold,", 1)
    fmax = Decimal(one(r"^" + CLK + r"\s*\|\s*100\.000 MHz\|\s*" + NUM + r" MHz\|", setup_text))
    scored, clk_errors = map(int, one(r"^Preference: " + CLK + r"\s+" + COUNT, setup_text))
    if scored == 0 or clk_errors > scored:
        raise ValueError("unscored or invalid system clock timing")
    setup, hold = map(int, one(r"^Timing errors: (\d+) \(setup\), (\d+) \(hold\)\s*$", trace))

    blocks = re.split(r"^Preference: ", setup_text, flags=re.M)
    nets = {}
    for block in blocks[1:]:
        match = re.match(NET, block)
        if not match:
            continue
        name, limit = match.groups()
        if name in nets or Decimal(limit) != budgets.get(name):
            raise ValueError(f"unrecognized, duplicate or changed NET budget: {name}")
        items, errors = map(int, one(r"^\s+" + COUNT, block))
        delay = Decimal(one(r"^(?:Report|Warning):\s*" + NUM + r"ns is the maximum delay for this preference\.", block))
        if items != 1 or errors not in (0, 1) or (delay != Decimal(limit) and bool(errors) != (delay > Decimal(limit))):
            raise ValueError(f"missing or inconsistent NET score: {name}")
        nets[name] = (errors, delay)
    if nets.keys() != budgets.keys():
        raise ValueError("missing NET score")
    bad = {n: float(d - budgets[n]) for n, (errors, d) in nets.items() if errors}
    remaining = setup - clk_errors - len(bad)
    if remaining < 0:
        raise ValueError("inconsistent aggregate TRACE setup error total")
    used, available = map(int, one(r"^\s+SLICE\s+(\d+)/(\d+)\s+\d+% used", par))
    if not 0 < used <= available:
        raise ValueError("invalid PAR utilization")
    return dict(fmax_mhz=float(fmax), setup_total=setup, clk_setup=clk_errors, other_setup=remaining,
                hold_total=hold, net_pass=len(nets) - len(bad), net_total=len(nets),
                net_violations_ns=bad, slices_used=used, slices_total=available,
                timing_pass=fmax >= 100 and setup == 0 and hold == 0 and not bad,
                ten_percent_slice_headroom=used * 10 <= available * 9)


def audit(root):
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    lpf = (root / "constraints/async_clean.sc64.lpf").read_bytes()
    if sha(lpf) != LPF_SHA:
        raise ValueError("LPF differs from independently pinned clean constraints")
    net_rows = re.findall(r"^" + NET, lpf.decode(), re.M)
    budgets = {name: Decimal(value) for name, value in net_rows}
    if len(net_rows) != 24 or len(budgets) != 24:
        raise ValueError("expected 24 distinct original NET budgets")
    rows = []
    for seed in SEEDS:
        out = root / f"route_async_seed{seed}/out"
        status = (out / "status").read_bytes()
        if re.findall(rb"^PAR_RC=(\d+)\s*$", status, re.M) != [b"0"] or re.findall(
                rb"^TRCE_RC=(\d+)\s*$", status, re.M) != [b"0"]:
            raise ValueError(f"seed {seed} has no successful report generation receipt")
        twr = (out / "route.twr").read_bytes()
        par = (out / "route.par").read_bytes()
        par_text = par.decode()
        if int(one(r"^Placement level-cost: 5-(\d+)\.$", par_text)) != seed:
            raise ValueError("PAR seed does not match retained directory")
        parsed = parse_route(twr.decode(), par_text, budgets)
        rows.append(dict(seed=seed, trace_sha256=sha(twr), par_sha256=sha(par), status_sha256=sha(status), **parsed))
    failures = Counter(n for row in rows for n in row["net_violations_ns"])
    return dict(scope="static retained routing reports; not electrical or flash qualification",
                budget_lpf_sha256=LPF_SHA, routes=rows, net_failure_counts=dict(sorted(failures.items())),
                joint_timing_passes=sum(row["timing_pass"] for row in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(audit(p.parse_args().root), indent=2, sort_keys=True))
