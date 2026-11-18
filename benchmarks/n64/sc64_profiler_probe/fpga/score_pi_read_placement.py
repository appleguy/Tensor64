"""Score a matched seed-27 control and one-site Diamond placement experiment."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from audit_pi_read_sites import INPUT_SHA, PREFERENCE, pinned, site
from audit_retained_trace import LPF_SHA, NET, NUM, one, parse_route

TARGET = "R24C13C"
NET0 = "n64_top_inst.n64_pi_inst.n64_pi_read_ff[0]"
COMPONENT = "n64_top_inst/n64_pi_inst/SLICE_1435"
CONSTRAINT = f'\nLOCATE COMP "{COMPONENT}" SITE "{TARGET}" ;\n'.encode()
DUMP_SHA = {
    "map": "a1c27d8fbc9fe2cc24818c0ee3213076e9f926c34b2e2fa57a3c7e4433a6e8d1",
    "route_async_seed27": "3bd62864b18162141ce625813eeff8eefd6777bd120b22e09c20e1bcd9eced38",
    "route_async_seed47": "787a7e72f3782db1c5c763eae6d3c7f4921a4db7d9331e672c0a964888a98a37",
    "arm-r24c13c": "7b2cde22084b5160e2ca13609b963fce69b172b13fdfb37f8e2a52361a6d4966",
}
COMP = re.compile(r"^    NC_COMP:\d+ - <([^<>]+)>, site = (\S+)\s*$", re.M)


def inspect_dump(text):
    matches = list(COMP.finditer(text))
    if not matches:
        raise ValueError("missing packed components")
    occupants = {}
    sinks = []
    for i, match in enumerate(matches):
        name, location = match.groups()
        if location in (TARGET, "R25C13D"):
            if location in occupants:
                raise ValueError("duplicate occupant at candidate site")
            occupants[location] = name
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end]
        if re.search(r"^\s*pin \d+ - M0: <" + re.escape(NET0) + r">$", body, re.M):
            one(r"^\s*Primitive REG0 = <n64_top_inst/n64_pi_inst/n64_pi_read_ff\[1\]>$", body)
            sinks.append((name, location))
    if len(sinks) != 1 or sinks[0][0] != COMPONENT:
        raise ValueError("packed constraint target does not uniquely implement logical /RD sink")
    return dict(component=COMPONENT, site=sinks[0][1], known_occupants=occupants)


def compare_prf(original, constrained):
    if constrained != original + CONSTRAINT:
        raise ValueError("constrained PRF differs by more than the single expected LOCATE")


def summarize(trace, par, budgets):
    keys = {}
    for b in re.split(r"^Preference: ", trace.split("Lattice TRACE Report - Hold,", 1)[0], flags=re.M)[1:]:
        m = re.match(NET, b)
        if m:
            d = Decimal(one(r"^(?:Report|Warning):\s*" + NUM + r"ns is the maximum delay for this preference\.", b))
            ps = d * 1000
            if ps != ps.to_integral_value():
                raise ValueError("NET delay does not have integral picoseconds")
            keys[m[1]] = int(ps)
    timing = parse_route(trace, par, budgets)
    clk, = (b for b in re.split(r"^Preference: ", trace.split("Lattice TRACE Report - Hold,", 1)[0], flags=re.M)
            if b.startswith('FREQUENCY NET "clk" 100.000000 MHz ;'))
    paths = re.findall(
        r"^Error: The following path exceeds requirements by (\d+\.\d+)ns\s+"
        r"Logical Details:[^\n]*\s+Source:.*? (\S+)\s+\(from clk [+-]\)\s+"
        r"Destination:.*? (\S+)\s+\(to clk [+-]\)", clk, re.M)
    if timing["clk_setup"] and not paths:
        raise ValueError("missing internal-clock violation details")
    worst = max(paths, key=lambda p: Decimal(p[0])) if paths else None
    return dict(**timing, net_delay_ps=keys, rd_endpoint=site(trace, budgets[PREFERENCE]),
                worst_reported_clock_path=dict(violation_ps=int(Decimal(worst[0]) * 1000),
                                               source=worst[1], sink=worst[2]) if worst else None)


def load_out(out, budgets, expected=None):
    def read(name, key):
        path = out / name
        return pinned(path, expected[key + "_sha256"]) if expected else path.read_bytes()

    status, trace, par = (read(n, k) for n, k in
                          (("status", "status"), ("route.twr", "trace"), ("route.par", "par")))
    for check in (b"PAR", b"TRCE"):
        if re.findall(rb"^" + check + rb"_RC=(\d+)\s*$", status, re.M) != [b"0"]:
            raise ValueError("routing or TRACE did not complete")
    p = par.decode()
    if one(r"^PAR_SUMMARY::Number of unrouted conns = (\d+)\s*$", p) != "0":
        raise ValueError("incomplete routing")
    command = " ".join(one(r"^Command Line: (.+?)(?=\n\n)", p.replace("\n-exp", " -exp")
                           .replace("\n/w/out/route.ncd", " /w/out/route.ncd")).split())
    return dict(**summarize(trace.decode(), p, budgets), par_command=command,
                ncd_sha256=hashlib.sha256((out / "route.ncd").read_bytes()).hexdigest(),
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                par_sha256=hashlib.sha256(par).hexdigest())


def audit(root, work, reference):
    lpf = pinned(root / "constraints/async_clean.sc64.lpf", LPF_SHA)
    budgets = {name: Decimal(value) for name, value in re.findall(r"^" + NET, lpf.decode(), re.M)}
    arm = work / "arm-r24c13c"
    original = pinned(root / "route_input/async.prf", INPUT_SHA["route_input/async.prf"])
    compare_prf(original, (arm / "input/async.prf").read_bytes())
    pinned(arm / "input/map.ncd", INPUT_SHA["route_input/map.ncd"])
    packing = {name: inspect_dump(pinned(work / f"{name}.txt", sha).decode())
               for name, sha in DUMP_SHA.items()}
    control = load_out(root / "route_async_seed27/out", budgets, reference)
    fixed = load_out(arm / "out", budgets)
    if (control["par_command"] != fixed["par_command"]
            or " -t 27 " not in control["par_command"]
            or packing["map"]["site"] != "<unplaced>"
            or packing["route_async_seed27"]["site"] + ".M0" != control["rd_endpoint"]["sink"]
            or packing["route_async_seed47"]["site"] != TARGET
            or packing["arm-r24c13c"]["site"] != TARGET
            or fixed["rd_endpoint"]["sink"] != TARGET + ".M0"):
        raise ValueError("arms are not matched or placement was not honored")
    return dict(scope="offline matched route; no release or hardware qualification",
                control=control, constrained=fixed, packing=packing, dump_sha256=DUMP_SHA,
                placement_change=CONSTRAINT.decode().strip(),
                base_prf_sha256=INPUT_SHA["route_input/async.prf"],
                input_map_sha256=INPUT_SHA["route_input/map.ncd"],
                net_delta_ps={k: d - control["net_delay_ps"][k] for k, d in fixed["net_delay_ps"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("work", type=Path)
    a = cli.parse_args()
    receipt = json.loads(Path(__file__).with_name("retained_trace_audit.json").read_text())
    seed27 = next(x for x in receipt["routes"] if x["seed"] == 27)
    print(json.dumps(audit(a.root, a.work, seed27), indent=2, sort_keys=True))
