"""Decompose retained Diamond annotations; not external timing or flash authority."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from audit_retained_trace import LPF_SHA

SDF_SHA = {
    "booted": "f989495cf29b9f8abf9b257f916cb80eff084b986587752ecaad7a39a7d6d0a0",
    "failed": "66b066b252da1b405d6839fda85dead3a7e27a21b54aeb789e05903b1c541846",
    "c1": "55fae2c509b1f56bb9824326636a0fdbe3e2fdcc11d501b30add07aa5f49d243",
}
NET = r'^MAXDELAY NET "([^"]+)" (\d+\.\d{3}) ns; // source ([^,]+),'
DELAY = r"\((\d+:\d+:\d+)\)\s*\((\d+:\d+:\d+)\)\s*\)"
ENV = {"VENDOR": '"Lattice"', "PROGRAM": '"ldbanno"', "DIVIDER": "/",
       "PROCESS": '"default"', "TEMPERATURE": "-40:25:85",
       "VOLTAGE": "1.26:1.20:1.14", "TIMESCALE": "1ps"}


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"retained bytes changed: {path.name}")
    return raw.decode()


def corners(a, b):
    values = [list(map(int, t.split(":"))) for t in (a, b)]
    if any(v != sorted(v) for v in values):
        raise ValueError("nonmonotonic delay triplet")
    return values


def max_ps(edge):
    return max(v[-1] for v in edge)


def parse_sdf(sdf, sources, *, include_sinks=False):
    for key, val in ENV.items():
        if re.findall(rf"^  \({key} ([^\n]*)\)$", sdf, re.M) != [val]:
            raise ValueError(f"unexpected SDF {key}")
    sdf = sdf.replace(r"\[", "[").replace(r"\]", "]")
    pads = {s.removesuffix("_MGIOL") + "_I": s for s in sources}
    cells = re.split(r"^  \(CELL\s*$", sdf, flags=re.M)
    io, pad_arc = {}, {}
    fanout = {s: {} for s in sources}
    for cell in cells[1:]:
        inst = re.findall(r"^[ \t]+\(INSTANCE[ \t]*([^\s)]*)[ \t]*\)[ \t]*$", cell, re.M)
        if len(inst) != 1:
            raise ValueError("unbound cell instance")
        if inst[0] in pads:
            source = pads[inst[0]]
            signal = source.removesuffix("_MGIOL")
            # Diamond flattens the bidirectional physical AD pad port names.
            ad = re.fullmatch(r"n64_pi_ad\[(\d+)\]", signal)
            pin = "n64piad" + ad[1] if ad else signal
            arcs = re.findall(r"\(IOPATH\s+" + re.escape(pin) + r"\s+PADDI\s+" + DELAY, cell)
            if source in io or len(arcs) != 1:
                raise ValueError(f"missing or duplicate PADDI IOPATH: {source}")
            io[source] = corners(*arcs[0])
        if inst[0] != "":
            continue
        for m in re.finditer(r"\(INTERCONNECT\s+(\S+)\s+(\S+)\s+", cell):
            src, dest = m.groups()
            source = src.removesuffix("/IN")
            pad = dest.removesuffix("/DI")
            outgoing = src.endswith("/IN") and source in fanout
            incoming = dest.endswith("/DI") and pad in fanout
            if not (outgoing or incoming):
                continue
            match = re.match(DELAY, cell[m.end():m.end()+100])
            if not match:
                raise ValueError(f"malformed interconnect: {src} -> {dest}")
            edge = corners(*match.groups())
            if outgoing:
                if dest in fanout[source]:
                    raise ValueError(f"duplicate sink: {src} -> {dest}")
                fanout[source][dest] = edge
            if incoming:
                if src != pad.removesuffix("_MGIOL") + "_I/PADDI" or pad in pad_arc:
                    raise ValueError(f"unexpected or duplicate pad driver: {src} -> {dest}")
                pad_arc[pad] = edge
    if set(io) != sources or set(pad_arc) != sources or not all(fanout.values()):
        raise ValueError("incomplete pad or capture annotation")
    return {s: {"pad_iopath_ps": io[s], "paddi_to_di_ps": pad_arc[s],
                "sink_count": len(fanout[s]),
                "sink_arcs_sha256": hashlib.sha256(json.dumps(
                    fanout[s], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "max_in_to_sink_ps": max(map(max_ps, fanout[s].values())),
                **({"sinks": fanout[s]} if include_sinks else {})}
            for s in sorted(sources)}


def audit(root):
    lpf = pinned(root / "constraints/async_clean.sc64.lpf", LPF_SHA)
    pairs = re.findall(NET, lpf, re.M)
    sources = {s for _, _, s in pairs}
    if len(pairs) != 24 or len(sources) != 24 or len({n for n, _, _ in pairs}) != 24:
        raise ValueError("expected 24 distinct constraint bindings")
    runs = {v: parse_sdf(pinned(root / f"input/{v}/top.sdf", h), sources)
            for v, h in SDF_SHA.items()}
    rows = {}
    for net, ns, source in pairs:
        limit = int(ns.replace(".", ""))
        ref = runs["booted"][source]
        if ref["max_in_to_sink_ps"] != limit:
            raise ValueError(f"booted annotation does not reproduce constraint: {net}")
        observations = {v: r[source] for v, r in runs.items()}
        rows[net] = {"source": source, "booted_limit_ps": limit,
                     "images": observations, "deltas_from_booted_ps": {
                         v: o["max_in_to_sink_ps"] - limit
                         for v, o in observations.items() if v != "booted"}, "ingress_equal": all(
                             o[k] == ref[k] for o in observations.values()
                             for k in ("pad_iopath_ps", "paddi_to_di_ps"))}
    return {"schema": "retained-sc64-sdf/v1", "scope": "annotated arcs only; not setup/hold or boot causality",
            "corner_order": ["min", "typ", "max"], "transition_order": ["rise", "fall"],
            "lpf_sha256": LPF_SHA, "sdf_sha256": SDF_SHA, "nets": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), sort_keys=True, indent=2))
