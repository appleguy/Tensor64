"""Join the retained /RD SDF endpoint to the logical PI synchronizer."""
import argparse
import json
from pathlib import Path
import re

from audit_retained_sdf import SDF_SHA, max_ps, parse_sdf, pinned

VO_SHA = {
    "booted": "3b920b55d82135c329377a7b4b14aeb25e67e6819f3005b40d98fccddd76896a",
    "failed": "4caa036aed53562c45d14a87d39124798687e774ed23d425b3a0591eb93c4141",
    "c1": "3e3f58e1820c9d2fcebde34a01a3382136e58cf18fd5f24430568cd11e1cdd02",
}
SOURCE = "n64_pi_read_MGIOL"
LIMIT_PS = 931  # Retained booted /RD NET budget; not an external limit.
PI = "n64_top_inst/n64_pi_inst"
LOGICAL = {
    "M0": r"\n64_top_inst.n64_pi_inst.n64_pi_read_ff[0]",
    "Q0": rf"\{PI}/n64_pi_read_ff[1]",
    "M1": rf"\{PI}/n64_pi_read_ff[1]",
    "Q1": rf"\{PI}/last_read",
    "F0": rf"\{PI}/read_opc_0",
    "CLK": "clk",
}


def join(row, netlist):
    normalized = {k.replace(r"\/", "/"): v for k, v in row["sinks"].items()}
    if len(row["sinks"]) != 1 or len(normalized) != 1:
        raise ValueError("expected a single /RD sink")
    sink, delays = next(iter(normalized.items()))
    instance, pin = sink.rsplit("/", 1)
    if pin != "M0" or not re.fullmatch(rf"{PI}/SLICE_[0-9]+", instance):
        raise ValueError("unexpected /RD SDF sink")
    cells = re.findall(rf"^[ \t]*\w+\s+\\{re.escape(instance)}\s+\((.*?)\);",
                       netlist, re.M | re.S)
    if len(cells) != 1:
        raise ValueError("missing or ambiguous /RD routed Verilog cell")
    for port, expect in LOGICAL.items():
        actual = [v.strip() for v in re.findall(rf"\.{port}\s*\(([^()]*)\)", cells[0])]
        if actual != [expect]:
            raise ValueError(f"routed endpoint is not the same PI path at port {port}")
    worst = max_ps(delays)
    return dict(routed_sink=sink, transition_corner_ps=delays, worst_ps=worst,
                delta_from_booted_budget_ps=worst-LIMIT_PS)


def audit(root):
    routes = {}
    for image, digest in SDF_SHA.items():
        data = root/"input"/image
        row = parse_sdf(pinned(data/"top.sdf", digest), {SOURCE}, include_sinks=True)[SOURCE]
        routes[image] = join(row, pinned(data/"top.vo", VO_SHA[image]))
    if routes["booted"]["worst_ps"] != LIMIT_PS:
        raise ValueError("retained booted NET budget changed")
    return dict(schema="sc64-retained-read-endpoint/v1", source=SOURCE,
                logical_ports=LOGICAL, route_budget_ps=LIMIT_PS, routes=routes,
                sdf_sha256=SDF_SHA, routed_verilog_sha256=VO_SHA,
                scope="named routed endpoint only; not external timing, boot causality, or flash approval")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(audit(p.parse_args().root), sort_keys=True, indent=2))
