"""A forecast for any graph: operator rules -> planner file -> the live planner, with the source of every price.

    python3 any_work.py SOURCE MACHINE.json --prompt 16 --reply 10 --work OUT.json [--formats FORMATS.json] [--only-list]

SOURCE is GRAPH.json, GRAPH.onnx, scaled:S1, scaled:gdn2, or BINDING:CONFIG.json for a reader in bindings/.
FORMATS.json says how weights are stored: {"default": "q6", "rules": [["*.w_down.weight", "q8"], ...]}, first match wins.
Its "stored" entry may change how a format is laid out: {"q8": [8, 32, 1]} is bits a value, values a scale, bytes a scale.
A kernel's time is the console's, else the event simulator's (kernels/costs.json), else a labelled formula
(kernels/formula.py). A kernel with none costs nothing and the total says "incomplete".
Not in the total: refills of the CPU caches, and CPU work between launches beyond one start each.
"""
import argparse
from fnmatch import fnmatch
import importlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parent / "kernels")]
import formula
import operators

LIBRARY = HERE.parent / "kernels/costs.json"
ROWS = 128                                       # rows a block
# How weights may be stored: bits a value, values that share a scale, bytes of that scale.
FORMATS = {"q8": (8, 32, 2), "q6": (6, 32, 1), "q5": (5, 32, 1), "q4": (4, 32, 1), "f16": (16, 1, 0)}
COARSE = (2, 256, 18)                            # first pass of a two-step word scan: top 2 bits and their scales
PICK_ROW = .33                                   # CPU us a row to keep the best candidates: V6's coarse scan, recorded
SCAN, ONE, CART, CARD = "word scan", "one pass", "two steps, other bits in the cartridge", "two steps, other bits on the card"
START = [10., 20., 70.]                          # CPU us to start a launch: queue work at best; V6's slowest handovers


def format_of(name, formats):
    for pattern, kind in formats.get("rules", ()):
        if fnmatch(name, pattern):
            return kind
    return formats.get("default", "q8")


def size_of(values, kind, formats=None):
    bits, block, scale = (formats or {}).get("stored", {}).get(kind) or FORMATS[kind]
    return math.ceil(values * bits / 8 + values / block * scale)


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


def price_of(library, kernel, positions, edge=1):
    """({"pass", "position", "past"} in us, standing, basis) from the best source there is, or (None, "none", why)."""
    if m := re.fullmatch(r"q8 matrix (\d+)x(\d+)", kernel):
        if found := matrix_cost(library, int(m[1]), int(m[2])):
            return found, "event", kernel
    if m := re.fullmatch(r"q8 word scan (\d+)x(\d+)", kernel):
        if row := library.get(f"q8 word scan {ROWS}x{m[2]}, no exact sums"):
            us, standing = time_of(row)
            return {"pass": us * int(m[1]) / ROWS, "position": 0.}, standing, f"{ROWS}-row blocks"
    if row := library.get(kernel):
        us, standing = time_of(row)
        return {"pass": 0., "position": us}, standing, kernel
    if row := formula.price(kernel, positions):
        return {key: row[key][edge] for key in ("pass", "position", "past") if key in row}, "formula", row["basis"]
    return None, "none", "no program, event price or formula"


def planner_work(records, library, name="graph", formats=None, positions=1, small=0, edge=1, candidates=0):
    """(planner file, coverage rows). Rows: kernel, uses, standing, basis, RSP ms of the first word and of a later one.

    candidates > 0 also offers the two-step scan of an output table: coarse bits of every row, then the other
    bits of that many rows, scattered. How many are needed for the right word is a question for quality tests."""
    stages, rows, formats, lookups, cart, options = [], {}, formats or {}, [], [], {}

    def add_row(kernel, price, standing, basis, count, option=None):
        row = rows.setdefault(kernel, dict(kernel=kernel, uses=0, standing=standing, basis=basis, first_ms=0., later_ms=0., option=option))
        row["uses"] += 1
        cost = price or {"pass": 0., "position": 0.}
        row["first_ms"] += (cost["pass"] + count * cost["position"] + cost.get("past", 0.) * count * (count - 1) / 2) / 1000
        row["later_ms"] += (cost["pass"] + cost["position"] + cost.get("past", 0.) * positions) / 1000
        return cost

    def two_steps(weight, high, wide, kind, op):
        """Stages and cartridge room of both two-step programs. All read the same coarse table."""
        options[SCAN] = [ONE, CART, CARD]
        coarse, fine = f"coarse word scan {high}x{wide}", f"{kind} matrix {candidates}x{wide}"
        first, second = (add_row(k, *price_of(library, k, 1, edge), 1, SCAN) for k in (coarse, fine))
        parts, both = math.ceil(high / ROWS), [CART, CARD]
        bits, block, scale = COARSE
        yield dict(op=f"{op} coarse", phase="head", positions="last", pre_cpu=0., pre_rsp=0., when={SCAN: both}, blocks=[
            dict(name=f"{weight}.coarse.{k}", bytes=math.ceil(min(ROWS, high - k * ROWS) * wide * (bits / 8 + scale / block) / 16) * 16,
                 kernel=coarse, cpu={"pass": START[edge] + ROWS * PICK_ROW}, rsp={"pass": first["pass"] / parts}) for k in range(parts)])
        # The second pass needs the whole value, so a candidate's coarse bits cross the bus again. Rows are scattered:
        # each is its own transfer, and its own card read.
        coarse_row = math.ceil(wide * (bits / 8 + scale / block) / 16) * 16
        rest = math.ceil((size_of(wide, kind, formats) - wide * bits // 8) / 16) * 16
        share, starts = (second["pass"] + second["position"]) / candidates, math.ceil(candidates / ROWS) * START[edge]
        for home, where in (("cart", CART), ("card", CARD)):
            size = math.ceil(rest / 512) * 512 if home == "card" else rest
            gate = dict(known_after=f"{op} coarse", joins=False)
            yield dict(op=f"{op} candidates, {home}", phase="head", positions="last", pre_cpu=starts, pre_rsp=0., when={SCAN: [where]}, blocks=[
                row for k in range(candidates) for row in (
                    dict(gate, name=f"{weight}.coarse bits again {k}", bytes=coarse_row, home="cart", cpu=0., rsp=0.),
                    dict(gate, name=f"{weight}.{home} candidate {k}", bytes=size, home=home, kernel=fine, cpu=0., rsp=share,
                         **(dict(lookup=True) if home == "card" else {})))])
        cart.append(dict(name=f"{weight}: other bits of every row", bytes=(high - candidates) * rest, when={SCAN: [CART]}))

    for index, r in enumerate(records):
        stage = dict(op=f"{index} {r['name']}", phase="dense", pre_cpu=0., pre_rsp=0., blocks=[])
        scan = r["kind"] == "output scan" or (r is records[-1] and r["kind"] == "matrix")
        kernel, last = r["kernel"], scan
        if r["matrices"]:
            (weight, high, wide), = r["matrices"]
            kind = format_of(weight, formats)
            kernel = f"{kind} {'word scan' if scan else 'matrix'} {high}x{wide}"
        if kernel:
            price, standing, basis = price_of(library, kernel, positions, edge)
            cost = add_row(kernel, price, standing, basis, 1 if last else positions)
        if r["matrices"]:
            if scan:
                stage.update(positions="last", phase="head")
            parts = math.ceil(high / ROWS)
            for k in range(parts):
                size = size_of(min(ROWS, high - k * ROWS) * wide, kind, formats)
                stage["blocks"].append(dict(name=f"{weight}.{k}", bytes=-(-size // 16) * 16, cpu={"pass": START[edge]},
                                            kernel=kernel, rsp={key: us / parts for key, us in cost.items()}))
        elif kernel and price:
            stage["pre_rsp"], stage["pre_cpu"] = price, {"pass": START[edge]}
        if "table" in r:
            table, _, wide = r["table"]
            size = size_of(wide, format_of(table, formats), formats) * r.get("rows", 1)
            lookups.append((stage["op"], dict(name=f"{index}.{table}.row", bytes=-(-size // 512) * 512)))
        stages.append(stage)
        if scan and candidates and r["matrices"]:
            stage["when"] = {SCAN: [ONE]}
            stages += two_steps(weight, high, wide, kind, stage["op"])
    ram = [dict(name=s["name"], bytes=0, bytes_per_position=2 * s["values"]) if s["kind"] == "grows" else
           dict(name=s["name"], bytes=2 * s["values"]) for s in (r["state"] for r in records) if s]
    if small:
        ram.append(dict(name="weights outside matrices and tables, 16 bits", bytes=2 * small))
    work = dict(model=name, sd_clock_mhz=133, stages=[s for s in stages if s["blocks"] or s["pre_rsp"]], ram_fixed=ram, cart_fixed=cart)
    if options:
        work["options"] = options
    if lookups:
        ops = [s["op"] for s in work["stages"]]
        work["small_read"] = [dict(row, needed_before=op if op in ops else ops[0]) for op, row in lookups]
    return work, sorted(rows.values(), key=lambda row: -row["first_ms"])


def other_weights(graph, records):
    """Stored values no matrix or table record owns: norms, convolutions, biases."""
    known = operators.weights(records)
    return sum(math.prod(d["shape"]) for n, d in graph.nodes(data=True)
               if d["op"] == "Initializer" and d.get("shape") and (d.get("tensor") or d.get("name") or n) not in known)


def load(source):
    if source.startswith("scaled:"):
        from codesign.event_sim import scaled_graph
        if source == "scaled:gdn2":              # A small dense model whose second layer is Gated DeltaNet-2.
            return scaled_graph.graph("S1", 128, dense=scaled_graph.DenseShape(
                layers=4, ffn=1664, lexical=64, vocab_rows=2048, delta_sites=(1,)))
        return scaled_graph.graph(source.split(":")[1], 128)
    binding, _, config = source.partition(":")
    if config:
        return importlib.import_module(f"bindings.{binding}").graph(config)
    from codesign.event_sim.model_graph import load_graph
    return load_graph(Path(source))


def table(rows):
    """The coverage list as text: every kernel, where its time comes from and its share of RSP time."""
    extra, rows = [row for row in rows if row["option"]], [row for row in rows if not row["option"]]
    first, later = (sum(row[key] for row in rows) or 1. for key in ("first_ms", "later_ms"))
    yield f"{'kernel':46} {'uses':>4}  {'price':8} {'first word ms':>13} {'share':>6} {'later ms':>9} {'share':>6}"
    for row in rows:
        yield (f"{row['kernel']:46} {row['uses']:4}  {row['standing']:8} {row['first_ms']:13,.1f} {row['first_ms']/first:6.1%} "
               f"{row['later_ms']:9,.1f} {row['later_ms']/later:6.1%}")
    for row in extra:
        yield f"{row['kernel']:46} {row['uses']:4}  {row['standing']:8} {row['first_ms']:13,.1f} {'':6} {row['later_ms']:9,.1f}   other program for: {row['option']}"
    for key, name in (("first_ms", "first word"), ("later_ms", "later word")):
        by = {}
        for row in rows:
            by[row["standing"]] = by.get(row["standing"], 0.) + row[key]
        yield f"RSP time of the {name}: " + ", ".join(f"{kind} {ms:,.0f} ms" for kind, ms in by.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graph")
    parser.add_argument("machine", type=Path)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--reply", type=int, required=True)
    parser.add_argument("--build", default="reply-133")
    parser.add_argument("--work", type=Path, required=True, help="where the planner file goes")
    parser.add_argument("--formats", type=Path, help="how each weight is stored; without it everything is q8")
    parser.add_argument("--edge", choices=("low", "middle", "high"), default="middle", help="which end of formula prices")
    parser.add_argument("--candidates", type=int, default=64, help="rows a two-step word scan scores again; 0: offer one pass only. An assumption")
    parser.add_argument("--only-list", action="store_true", help="write the planner file and the coverage list, no plan")
    args = parser.parse_args()
    graph = load(args.graph)
    records, unknown = operators.describe(graph)
    formats = json.loads(args.formats.read_text()) if args.formats else {}
    work, rows = planner_work(records, json.loads(LIBRARY.read_text()), args.graph, formats, args.prompt,
                              other_weights(graph, records), ("low", "middle", "high").index(args.edge), args.candidates)
    missing = {row["kernel"]: row["uses"] for row in rows if row["standing"] == "none"}
    args.work.write_text(json.dumps(work))
    print("\n".join(table(rows)), flush=True)
    if args.only_list:
        for item in unknown:
            print(f"no rule for {item}")
        return 0
    print("\nPLAN" + (" (known part)" if missing or unknown else ""), flush=True)
    done = subprocess.run([sys.executable, "-B", str(HERE.parent / "planner/whole_token/whole_reply.py"), str(args.work),
                           str(args.machine), "--build", args.build, "--prompt", str(args.prompt), "--reply", str(args.reply)])
    print(f"\n{'INCOMPLETE: not in the total above' if missing or unknown else 'every operator has a price'}")
    for kernel, uses in sorted(missing.items(), key=lambda row: -row[1]):
        print(f"  missing kernel  {kernel}: {uses} a position, time unknown")
    for item in unknown:
        print(f"  no rule for     {item}")
    print("  not counted     CPU cache refills; CPU work between launches beyond one start each")
    sizes = operators.states(records, args.prompt + args.reply - 1)
    grows = {r["state"]["name"] for r in records if r["state"] and r["state"]["kind"] == "grows"}
    print(f"  kept state      {sum(v for k, v in sizes.items() if k not in grows):,} B rewritten in place, "
          f"{sum(v for k, v in sizes.items() if k in grows):,} B of history at the end; all in RDRAM")
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
