"""Split Diamond TRACE port listings by terminal cell and actual launch net.

Run on the native host with design=path/to/sc64_impl1.twr operands. The report
can show only one worst path per launch and destination. It is not an input
timing specification for the external device.
"""
import json
from pathlib import Path
import re
import sys

TRI = {"TDTS_DEL", "TOTS_DEL"}
DATA = {"DOPAD_DEL", "OP0PAD_DEL"}
UNCONSTRAINED = re.compile(
    r'^\s+(INPUT_SETUP|CLOCK_TO_OUT) PORT "((?:sd_|n64_pi_)[^"]+)" CLK(?:NET|PORT) "([^"]+)"\s+'
    r'Report:\s+([-\d.]+)ns delay [^\n]+\n\n(.*?)^\s+--------', re.M | re.S)
CONSTRAINED = re.compile(
    r'^Preference: MAXDELAY FROM PORT "(n64_pi_read|n64_pi_aleh)" TO PORT '
    r'"(n64_pi_ad\[\d+\])" ([\d.]+) ns[^\n]*', re.M)


def path(port, kind, clock, delay, body):
    steps = [line.split() for line in body.splitlines() if re.match(r'^(?:ROUTE|\w+_DEL)\s', line)]
    routes = [step for step in steps if step[0] == "ROUTE"]
    terminal = steps[-1][0]
    if kind == "input":
        function = "input"
    elif terminal in TRI:
        function = "enable"
    elif terminal in DATA:
        function = "data"
    else:
        raise ValueError(f"unknown pad arc {terminal} to {port}")
    launch = routes[0][-1].split("/")[-1]
    return dict(pin=port, kind=kind, clock=clock, delay=delay, function=function, launch=launch,
                arc=terminal, route_ns=round(sum(float(step[2]) for step in routes), 3))


def parse(text):
    paths = [path(m[2], "input" if m[1] == "INPUT_SETUP" else "tco", m[3], float(m[4]), m[5])
             for m in UNCONSTRAINED.finditer(text)]
    seen = set()
    for m in CONSTRAINED.finditer(text):
        pair = m[1], m[2]
        if pair in seen:
            continue
        seen.add(pair)
        block = text[m.end():text.index("--------", text.index("Data path", m.end()))]
        delay = re.search(r'Delay:\s+([\d.]+)ns', block)
        if not delay or float(m[3]) != 15.0:
            raise ValueError(f"unknown MAXDELAY result {pair}")
        paths.append(path(m[2], "maxdelay", m[1], float(delay[1]), block))
    return paths


def reduce_paths(rows):
    groups = {}
    for p in rows:
        port = re.sub(r"\[\d+\]$", "", p["pin"])
        if port == "n64_pi_ad":
            if p["kind"] == "input":
                name = "pi_input"
            elif p["kind"] == "maxdelay":
                if p["function"] != "enable":
                    raise ValueError("MAXDELAY no longer ends at the tristate driver")
                name = p["clock"].removeprefix("n64_")+"_pad_enable"
            elif p["clock"] == "n64_pi_read":
                if p["function"] != "data":
                    raise ValueError("missing registered PI data")
                name = "pi_rd_"+re.sub(r"\[\d+\]$", "", p["launch"])
            else:
                name = "pi_core_"+p["function"]
        else:
            name = port+"_"+p["function"]
        groups.setdefault(name, []).append(p)
    if len(rows) != 196 or not all(len(groups.get(k, [])) == 16 for k in (
            "pi_input", "pi_read_pad_enable", "pi_aleh_pad_enable", "pi_rd_fast_first", "pi_rd_fast_q")):
        raise ValueError({k: len(x) for k, x in groups.items()})
    summary = {k: dict(n=len(v), maximum=max(v, key=lambda x: x["delay"]),
                       min_ns=min(p["delay"] for p in v)) for k, v in groups.items()}
    return dict(groups=summary, paths=rows)


def compare(projects):
    builds, metrics = {}, {}
    for entry in projects:
        name, filename = entry.split("=", 1)
        rows = parse(Path(filename).read_text(errors="replace"))
        case = builds[name] = reduce_paths(rows)
        for key, group in case["groups"].items():
            metrics[name.replace("-", "_")+"_"+key+"_max_ns"] = group["maximum"]["delay"]
    return dict(builds=builds, metrics=metrics)


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1:]), separators=(",", ":")))
