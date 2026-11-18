"""Track the same /RD synchronizer's collateral routes before placement A/B."""
import argparse
import json
from pathlib import Path
import re

from audit_pi_read_endpoint import SOURCE, VO_SHA, join
from audit_retained_sdf import DELAY, SDF_SHA, corners, max_ps, parse_sdf, pinned

LOCAL = {"Q0": {"A0", "M1"}, "Q1": {"D0"}, "F0": set()}


def neighborhood(sdf, sink):
    instance = sink.removesuffix("/M0")
    escaped = instance.replace("/", r"\/")
    cell_blocks = re.split(r"^  \(CELL\s*$", sdf, flags=re.M)[1:]
    cell, = (s for s in cell_blocks if f"(INSTANCE {escaped})" in s)
    timing = {}
    for left, right in (("CLK", "Q0"), ("CLK", "Q1"), ("A0", "F0"), ("D0", "F0")):
        arc, = re.findall(rf"\(IOPATH\s+{left}\s+{right}\s+" + DELAY, cell)
        timing[f"{left}->{right}"] = corners(*arc)
    clock = {}
    clock_records = 0
    edges = {k: {} for k in LOCAL}
    root, = (s for s in cell_blocks if re.search(r"\(INSTANCE\s*\)", s))
    for m in re.finditer(r"\(INTERCONNECT\s+(\S+)\s+(\S+)\s+", root):
        src, dst = (v.replace(r"\/", "/") for v in m.groups())
        output = src.removeprefix(instance + "/")
        if output not in edges and dst != instance + "/CLK":
            continue
        delay = re.match(DELAY, root[m.end():m.end() + 120])
        if not delay:
            raise ValueError("missing /RD adjacent route delay")
        edge = corners(*delay.groups())
        table, key = (clock, src) if dst == instance + "/CLK" else (edges[output], dst)
        if table is clock:
            clock_records += 1
        if key in table and (table is not clock or table[key] != edge):
            raise ValueError("conflicting or duplicate non-clock /RD adjacent arc")
        table[key] = edge
    same_slice = {}
    fanouts = {}
    for pin, arc in edges.items():
        local = {k.removeprefix(instance + "/"): v for k, v in arc.items()
                 if k.startswith(instance + "/")}
        downstream = {k: v for k, v in arc.items() if k not in {instance + "/" + p for p in local}}
        if set(local) != LOCAL[pin] or len(downstream) != {"Q0": 0, "Q1": 2, "F0": 3}[pin]:
            raise ValueError("PI synchronizer adjacent topology changed")
        same_slice.update({f"{pin}->{p}": v for p, v in local.items()})
        fanouts[pin] = dict(sinks=downstream, max_ps=max(map(max_ps, downstream.values()), default=None))
    if len(clock) != 1:
        raise ValueError("unmatched annotated /RD clock arrivals")
    return dict(intraslice_interconnect_ps=same_slice, cell_iopath_ps=timing,
                clock_arrivals_ps=clock, clock_annotation_records=clock_records, external_fanout=fanouts)


def audit(root):
    routes = {}
    for name, digest in SDF_SHA.items():
        here = root / "input" / name
        sdf = pinned(here / "top.sdf", digest)
        route = join(parse_sdf(sdf, {SOURCE}, include_sinks=True)[SOURCE],
                     pinned(here / "top.vo", VO_SHA[name]))
        routes[name] = dict(input_worst_ps=route["worst_ps"], sink=route["routed_sink"],
                            **neighborhood(sdf, route["routed_sink"]))
    return dict(routes=routes, sdf_sha256=SDF_SHA, routed_verilog_sha256=VO_SHA,
                scope="named local arcs and fanout extrema; no end-to-end slack or release authorization")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root), sort_keys=True, indent=2))
