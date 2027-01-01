"""A forecast for any graph: operator rules -> planner file -> the live planner, with every missing kernel by name.

    python3 any_work.py GRAPH.json|GRAPH.onnx|scaled:S1|scaled:gdn2 MACHINE.json --prompt 16 --reply 10 [--work OUT.json]

Times come only from kernels/costs.json. A kernel it does not have costs nothing in the total, and the total then says
"incomplete"; the missing part is listed beside it and never added. Its weights still cross the bus, so bus time is whole.
Not in the total either: coding inputs, turning sums into floats, and starting launches on the CPU.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import operators

LIBRARY = HERE.parent / "kernels/costs.json"
ROWS, Q8 = 128, (136, 128)                       # rows a block, and bytes for so many Q8 values with their scales


def time_of(row):
    return next((row[s]["us"], s) for s in ("console", "event") if s in row)


def matrix_cost(library, rows, columns):
    """{"pass": once, "position": each} through the smallest and largest position count on record, or None."""
    found = {}
    for name, row in library.items():
        if m := re.fullmatch(rf"q8 matrix {rows}x{columns}, (\d+) positions", name):
            found[int(m[1])] = time_of(row)[0]
    if not found:
        return None
    low, high = min(found), max(found)
    each = (found[high] - found[low]) / (high - low) if high > low else found[low] / low
    return {"pass": max(0., found[low] - each * low), "position": each}


def planner_work(records, library, name="graph"):
    """(planner file, {missing kernel: uses a position, or a pass for the output scan})"""
    stages, missing, seen = [], {}, {}

    def lack(kernel):
        missing[kernel] = missing.get(kernel, 0) + 1
    for index, r in enumerate(records):
        stage = dict(op=f"{index} {r['name']}", phase="dense", pre_cpu=0., pre_rsp=0., blocks=[])
        scan = r["kind"] == "output scan" or (r is records[-1] and r["kind"] == "matrix")
        if r["matrices"]:
            (weight, rows, columns), = r["matrices"]
            if scan:
                stage.update(positions="last", phase="head")
                row = library.get(f"q8 word scan {ROWS}x{columns}, no exact sums")
                price = {"pass": time_of(row)[0] * rows / ROWS, "position": 0.} if row else None
            else:
                price = matrix_cost(library, rows, columns)
            if price is None:
                lack(f"q8 {'word scan' if scan else 'matrix'} {rows}x{columns}")
            parts = math.ceil(rows / ROWS)
            for k in range(parts):
                size = min(ROWS, rows - k * ROWS) * columns * Q8[0] // Q8[1]
                block = dict(name=f"{index}.{weight}.{k}", bytes=-(-size // 16) * 16, cpu=0.,
                             rsp={key: us / parts for key, us in price.items()} if price else 0.)
                stage["blocks"].append(block)
        elif r["kernel"]:
            row = library.get(r["kernel"])
            if row:
                stage["pre_rsp"] = time_of(row)[0]
            else:
                lack(r["kernel"])
        stages.append(stage)
    ram = [dict(name=s["name"], bytes=0, bytes_per_position=2 * s["values"]) if s["kind"] == "grows" else
           dict(name=s["name"], bytes=2 * s["values"]) for s in (r["state"] for r in records) if s]
    return dict(model=name, sd_clock_mhz=133, stages=[s for s in stages if s["blocks"] or s["pre_rsp"]],
                ram_fixed=ram, cart_fixed=[]), missing


def load(source):
    if source.startswith("scaled:"):
        from codesign.event_sim import scaled_graph
        if source == "scaled:gdn2":              # A small dense model whose second layer is Gated DeltaNet-2.
            return scaled_graph.graph("S1", 128, dense=scaled_graph.DenseShape(
                layers=4, ffn=1664, lexical=64, vocab_rows=2048, delta_sites=(1,)))
        return scaled_graph.graph(source.split(":")[1], 128)
    from codesign.event_sim.model_graph import load_graph
    return load_graph(Path(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graph")
    parser.add_argument("machine", type=Path)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--reply", type=int, required=True)
    parser.add_argument("--build", default="reply-133")
    parser.add_argument("--work", type=Path, required=True, help="where the planner file goes")
    args = parser.parse_args()
    records, unknown = operators.describe(load(args.graph))
    work, missing = planner_work(records, json.loads(LIBRARY.read_text()), args.graph)
    args.work.write_text(json.dumps(work))
    print("KNOWN PART (library kernels and all weight transfers)", flush=True)
    done = subprocess.run([sys.executable, "-B", str(HERE.parent / "planner/whole_token/whole_reply.py"), str(args.work),
                           str(args.machine), "--build", args.build, "--prompt", str(args.prompt), "--reply", str(args.reply)])
    print(f"\n{'INCOMPLETE: not in the total above' if missing or unknown else 'COMPLETE'}")
    for kernel, uses in sorted(missing.items(), key=lambda row: -row[1]):
        print(f"  missing kernel  {kernel}: {uses} a position, time unknown")
    for item in unknown:
        print(f"  no rule for     {item}")
    print("  not counted     CPU work around launches: coding inputs, sums to floats, starts")
    for state, size in operators.states(records, args.prompt + args.reply - 1).items():
        if state.endswith((".matrix", ".ring")):
            print(f"  fixed state     {state}: {size:,} B, read and written once a launch")
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
