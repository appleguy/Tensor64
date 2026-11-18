"""Identify observed physical /RD sink sites from exact retained TRACE evidence."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from audit_retained_trace import audit as trace_audit, one

INPUT_SHA = {
    "route_input/map.ncd": "4ec05992662e2a737347074da5a927e4ad93ca6f4478cc9cff308d5ed1646c3c",
    "route_input/async.prf": "a443cf44af3390fd59c13459606d52ca5df650e617b92839979897f78b93f345",
}
BOOT_TRACE_SHA = "67078d81e646cb63b7058391d0811c61a01a2ade955c025189b1261172dcfff0"
PREFERENCE = '*n64_pi_read_ff[0]*'
SOURCE = "IOL_B13A.IN"
LIMIT_PS = 931


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected bytes: {path.name}")
    return raw


def site(trace, limit_ns):
    setup = trace.split("Lattice TRACE Report - Hold,", 1)[0]
    blocks = re.split(r"^Preference: ", setup, flags=re.M)
    block, = (b for b in blocks if b.startswith(f'MAXDELAY NET "{PREFERENCE}" '))
    limit = Decimal(one(r'^MAXDELAY NET "[^"]+" (\d+\.\d+) ns ;', block))
    if limit != limit_ns or one(r"^\s+(\d+) items? scored,", block) != "1":
        raise ValueError("changed limit or nonunique /RD score")
    one(r"^\s*(?:Report|Error):\s+\d+\.\d+ns delay on "
        r"n64_top_inst\.n64_pi_inst\.n64_pi_read_ff\[0\] (meets|exceeds)", block)
    d, origin, dest = one(r"^\s*(\d+\.\d+)ns\s+(\S+) to (\S+)\s*$", block)
    maximum = one(r"^(?:Report|Warning):\s+(\d+\.\d+)ns is the maximum delay for this preference\.", block)
    ps = Decimal(d) * 1000
    if (origin != SOURCE or not re.fullmatch(r"R\d+C\d+[A-D]\.M0", dest)
            or Decimal(d) != Decimal(maximum) or ps != ps.to_integral_value()):
        raise ValueError("unexpected /RD endpoints or connection delay")
    return dict(source=origin, sink=dest, delay_ps=int(ps))


def audit(root, boot_trace, expected_trace_receipt):
    retained = trace_audit(root)
    if retained != expected_trace_receipt:
        raise ValueError("retained C1 TRACE/PAR archive differs from checked receipt")
    for rel, sha in INPUT_SHA.items():
        pinned(root / rel, sha)
    boot = site(pinned(boot_trace, BOOT_TRACE_SHA).decode(), Decimal("100"))
    if boot["delay_ps"] != LIMIT_PS:
        raise ValueError("booted TRACE does not reproduce original budget")
    routes = []
    for row in retained["routes"]:
        seed = row["seed"]
        s = site(pinned(root / f"route_async_seed{seed}/out/route.twr",
                        row["trace_sha256"]).decode(), Decimal("0.931"))
        passes = PREFERENCE not in row["net_violations_ns"]
        if passes != (s["delay_ps"] <= LIMIT_PS):
            raise ValueError("physical endpoint and scored budget disagree")
        routes.append(dict(seed=seed, **s, rd_pass=passes, net_pass=row["net_pass"],
                           fmax_mhz=row["fmax_mhz"], clock_setup_errors=row["clk_setup"],
                           reported_hold_errors=row["hold_total"]))
    control = next(r for r in routes if r["seed"] == 27)
    return dict(scope="retained TRACE physical sites; no placement legality, slack, or flash qualification",
                boot_trace_sha256=BOOT_TRACE_SHA, routing_inputs_sha256=INPUT_SHA, booted=boot,
                control=control, passing_rd_sites=[r for r in routes if r["rd_pass"]],
                booted_site_seen_on_c1=any(r["sink"] == boot["sink"] for r in routes),
                routes=routes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("boot_trace", type=Path)
    a = p.parse_args()
    receipt = json.loads(Path(__file__).with_name("retained_trace_audit.json").read_text())
    print(json.dumps(audit(a.root, a.boot_trace, receipt), indent=2, sort_keys=True))
