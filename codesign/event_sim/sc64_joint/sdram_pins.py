"""Classify the setup and hold groups in native SDRAM TRACE + MAP reports.

Run with label=impl1 path arguments in the build workspace. Only the worst
listed paths can be examined individually. The scored group also includes
unlisted paths, so retain the native total and error count.
"""
import json
from pathlib import Path
import re
import sys

GROUP = re.compile(r'^Preference: (INPUT_SETUP|CLOCK_TO_OUT) GROUP "(sdram_output|sdram_bidir)"'
                   r'(.*)\n\s+(\d+) items scored, (\d+) timing errors detected\.', re.M)
RESULT = re.compile(r'^(Passed|Error):\s+The following path (?:meets|exceeds) requirements by '
                    r'([\d.]+)ns', re.M)


def endpoint(block, direction, margin):
    source = re.search(r"^ +Source:\s+(?:FF\s+Q|Port\s+Pad)\s+(\S+)", block, re.M)[1]
    dest = re.search(r"^ +Destination:\s+(?:FF\s+Data in|Port\s+Pad)\s+(\S+)", block, re.M)[1]
    data = re.search(r"Data Path Delay:\s+([\d.]+)ns", block)[1]
    clock = re.search(r"Clock Path Delay:\s+([\d.]+)ns", block)[1]
    arc = re.search(r"^(PADI|TDTS|TOTS|OP0PAD|DOPAD)_DEL\s+", block, re.M)
    if not arc:
        raise ValueError((source, dest, "missing terminal arc"))
    if direction == "input":
        if arc[1] != "PADI":
            raise ValueError("unexpected SDRAM input")
        function = "input"
    else:
        if arc[1] == "PADI":
            raise ValueError("unexpected SDRAM output")
        function = "enable" if arc[1] in ("TDTS", "TOTS") else "data"
    segment = re.search(r"^ +Data path [^\n]+:\s*\n(.*?)^ +--------", block, re.M | re.S)
    routes = re.findall(r"^ROUTE\s+(\d+)\s+([\d.]+)\s+", segment[1], re.M)
    if not routes:
        raise ValueError("missing terminal route")
    return dict(source=source, dest=dest, function=function, arc=arc[1]+"_DEL",
                slack_ns=margin, clk_ns=float(clock), data_ns=float(data),
                fanout=int(routes[-1][0]), route_ns=float(routes[-1][1]))


def groups(timing):
    result = {}
    for m in GROUP.finditer(timing):
        direction = "input" if m[1] == "INPUT_SETUP" else "output"
        family = "cmd" if m[2] == "sdram_output" else ("read" if direction == "input" else "dq")
        body = timing[m.end():].partition("\nPreference:")[0]
        phase = "setup" if "Setup Analysis" in m[3] else "hold"
        if phase == "hold" and "HOLD ANALYSIS" not in body.upper():
            raise ValueError("unexpected constraint")
        key = family+"_"+phase
        if key in result:
            raise ValueError("duplicate group")
        rows = list(RESULT.finditer(body))
        paths = []
        for i, row in enumerate(rows):
            block = body[row.end():rows[i+1].start() if i+1<len(rows) else len(body)]
            val = float(row[2]) * (-1 if row[1]=="Error" else 1)
            paths.append(endpoint(block, direction, val))
        n, errors = int(m[4]), int(m[5])
        if n != {"read": 16, "dq": 32, "cmd": 21}[family] or len(paths) != 10:
            raise ValueError(("unexpected path count", key, n, len(paths)))
        if sum(p["slack_ns"]<0 for p in paths) != min(10, errors):
            raise ValueError("timing errors do not match listed paths")
        result[key] = dict(scored=n, errors=errors, worst=min(paths, key=lambda x:x["slack_ns"]),
                           preference=m[0].splitlines()[0], listed=paths)
    if len(result) != 6:
        raise ValueError("missing SDRAM preference")
    return result


def analyze(root):
    p = Path(root)
    data = groups((p/"sc64_impl1.twr").read_text(errors="replace"))
    mapped = (p/"sc64_impl1.mrp").read_text(errors="replace")
    dqs = re.findall(r"^\| sdram_dq\[(\d+)\]\s+\| BIDIR\s+\| LVCMOS33\s+\|\s*(\S+)\s+\|",
                     mapped, re.M)
    if sorted(int(k) for k, _ in dqs) != list(range(16)):
        raise ValueError("expected sixteen DQ pins in MAP")
    return dict(dq_io={int(i): kind for i, kind in dqs}, groups=data)


def compare(args):
    designs, metrics = {}, {}
    for arg in args:
        name, root = arg.split("=", 1)
        design = designs[name] = analyze(root)
        key = name.replace("-", "_")
        for group, g in design["groups"].items():
            metrics[f"{key}_{group}_ns"] = g["worst"]["slack_ns"]
            metrics[f"{key}_{group}_errors"] = g["errors"]
        metrics[key+"_dq_worst_fanout"] = design["groups"]["dq_setup"]["worst"]["fanout"]
        metrics[key+"_dq_output_route_ns"] = design["groups"]["dq_setup"]["worst"]["route_ns"]
    return dict(designs=designs, metrics=metrics)


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1:]), separators=(",", ":")))
