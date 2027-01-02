"""Put prices on an imported work list: shapes and formats in, costs out. No model is named here.

    python price_join.py WORK.json OUT.json [--machine CONSOLE.json] [--start cold|preloaded] [--prompt-positions N] [--words N] [--picks PICKS.json]

Prices come from three places, in this order: the machine's measured prices (planner/inputs/console.json), the kernel library
(kernels/costs.json, matrix_launches.json) and the library's formulas. Every price used is listed with its source under
work["prices"]. A way to do a step that has no price is not offered, and is named in work["missing_prices"]; a step with no
priced way at all stops the join.

OUT.json is what planner/whole_token/solve_reply.py reads.
"""
import argparse
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kernels"))
import costs
import formula
import programs
from beside import lines, shares

CONSOLE = HERE.parent / "planner/inputs/console.json"
JOINT = {"q": "attention", "k": "attention", "v": "attention"}    # Matrices read at the same point of a pass.
PROGRAM = {8: "q8 matrix", 6: "q6", 4: "q4 single"}    # Bits a weight -> RSP program.
MOST = 16                                       # Positions of the largest timed launch.
ATTENTION = (("attention prepare", "attention append", "attention score"), ("attention weights", "attention values", "attention code"))
HEADS, SIZE = 4, 64                             # Shape the attention stages are timed in.


def bits(wire):
    """Bits a weight of a wire form, from its name: q8, q4k, q5_0, other-q6."""
    found = re.search(r"(?:^|-)q(\d+)", wire)
    if not found:
        raise ValueError(f"wire form {wire!r} does not say its bits")
    return int(found[1])


@lru_cache(None)
def launches():
    return json.loads((HERE.parent / "kernels/matrix_launches.json").read_text())


class Cost(float):
    """CPU microseconds, and what comes with them: `more` holds, in the order of BESIDE, how much longer they take beside a
    cartridge transfer, an RSP that moves data, and both at once; then the cache lines they read from RDRAM and write back."""
    def __new__(cls, us, more=()):
        new = float.__new__(cls, us)
        new.more = tuple(more) or (0.,) * len(BESIDE)
        return new

    def __add__(self, other):
        return Cost(float(self) + float(other), map(sum, zip(self.more, getattr(other, "more", (0.,) * len(BESIDE)))))
    __radd__ = __add__

    def __mul__(self, times):
        return Cost(float(self) * times, (part * times for part in self.more))
    __rmul__ = __mul__

    def __truediv__(self, parts):
        return self * (1 / parts)


BESIDE = ("cpu_beside", "cpu_beside_rsp", "cpu_beside_both", "cpu_refills", "cpu_writebacks")


def slowed(item):
    """Puts the extra time beside transfers next to each CPU cost of a step, a block or one of their options."""
    for key, names in (("pre_cpu", BESIDE), ("cpu", BESIDE), ("us", BESIDE), ("alone_cpu_us", ("alone_beside",))):
        price = item.get(key)
        parts = price if isinstance(price, dict) else {"position": price}
        for at, name in enumerate(names):
            found = {part: us.more[at] if isinstance(us, Cost) else 0. for part, us in parts.items()}
            if any(found.values()):
                item[name] = found


class Prices:
    def __init__(self, machine):
        self.table, self.used, self.missing = machine["unit_prices"], {}, Counter()
        self.transfer = machine["rsp"]["transfer beyond the event simulator"]
        beside = machine["beside"]
        table = json.loads((HERE.parent / "planner/inputs" / beside["table"]).read_text())
        self.pieces, self.lines = table["added"][beside["use"]], table["lines"]

    def note(self, name, us, source):
        self.used[name] = dict(us=us, source=source)
        return us

    def unit(self, name, per, count):
        """A measured price a unit, times how many units; None if nobody measured it. A wrong unit is a mistake and stops."""
        row = self.table.get(name)
        if row is None or row.get("us") is None:
            self.missing[name] += 1
            return None
        if row["per"] != per:
            raise ValueError(f"{name}: priced per {row['per']}, asked per {per}")
        self.note(name, row["us"], f"{row['standing']}: {row['source']}")
        like = row["beside"]["like"] if "beside" in row else {}
        return Cost(row["us"], (row["us"] * part for part in (*shares(like, self.pieces).values(), *lines(like, self.pieces, self.lines))) if like else ()) * count

    def need(self, name, per, count):
        value = self.unit(name, per, count)
        if value is None:
            raise KeyError(f"no price for {name!r}, and the step has no other way")
        return value

    def library(self, name, scaled_from=None, scale=1.):
        """RSP time of a program of this shape, or of the nearest timed shape by size."""
        if name in costs.table():
            us, standing = costs.cost(name)
            return [self.note(name, us, standing), standing]
        if scaled_from is None:
            self.missing[name] += 1
            return None
        us, standing = costs.cost(scaled_from)
        return [self.note(name, us * scale, f"{standing}, by size"), f"{standing}, by size"]

    def matrix(self, wire, rows, columns):
        """{positions: [us, source]} of one launch on a block of rows, and {positions: us} it spends moving data."""
        timed = {n: launches()[key] for n in range(1, MOST + 1) if (key := f"hand {rows}x{columns}x{n}") in launches()} if wire == "q8" else {}
        out, moves = {}, {}
        if 1 in timed:
            extra = self.transfer["us"] / 1000
            self.note("RSP transfers over event, 1,000 bytes", self.transfer["us"], f"console: {self.transfer['source']}")
            best = {0: (0., 0)}
            for n in range(1, MOST + 1):
                best[n] = min((best[n - k][0] + us + size * extra, best[n - k][1] + size) for k, (us, size, _) in timed.items() if k <= n)
                moves[str(n)] = best[n][1] * programs.LOAD_BYTE
                out[str(n)] = [best[n][0], "event, this shape, + console transfer price" + ("" if n in timed else "; sum of launches")]
        else:
            for n in range(1, MOST + 1):
                row = formula.price(f"q{bits(wire)} matrix {rows}x{columns}", n)
                out[str(n)] = [row["pass"][1] + n * row["position"][1], "formula: " + row["basis"]]
                moves[str(n)] = rows * columns * bits(wire) / 8 * programs.LOAD_BYTE      # One pass over the weights.
        self.note(f"{wire} matrix {rows}x{columns}, 1 position", *out["1"])
        return dict(rsp_measured=out, rsp_moves=moves)

    def attention(self, heads, kept_heads, size):
        """RSP attention from its six timed stages: (us a position, us more for each earlier position, launches)."""
        planes, wide = heads / HEADS, size / SIZE

        def line(name, tail=""):
            (a, x), (b, y) = ((n, costs.cost(f"{name}, {n} positions{tail}")[0]) for n in (24, 128))
            return x - a * (y - x) / (b - a), (y - x) / (b - a)
        score, soft, mix = line("attention score 4 queries"), line("attention softmax weights, 4 queries"), line("attention weighted values, 4 queries x 64 features")
        fixed = [costs.cost(n)[0] for n in ("attention query prepare, 4 heads x 64 features", "attention Q12 coding, 4 queries x 64 features")]
        append = costs.cost("attention K/V append, 64 features, capacity 128")[0]
        first = planes * (wide * (sum(fixed) + score[0] + mix[0]) + soft[0]) + kept_heads * wide * append
        past = planes * (wide * (score[1] + mix[1]) + soft[1])
        source = "event: six RSPL stages, straight line through 24 and 128 positions" + ("" if wide == 1 else ", by head size")
        self.note("attention math on the RSP, a position", first + past, source)
        self.note("attention math on the RSP, each earlier position", past, source)
        return first + past, past, int(-(-heads // HEADS)) * 5 + kept_heads


def with_programs(jobs):
    """Code size and load time of each job's program."""
    for job in jobs.values():
        if job["kernel"] == "attention stages":    # Two loads a run; it stands here as its larger half.
            halves = [sum(programs.program(p)["code"] for p in half) for half in ATTENTION]
            job.update(code_bytes=max(halves), load_us=[round(sum(programs.load(half[0])[0] - programs.moved(programs.program(half[0])["code"])
                                                                  + programs.moved(size) for half, size in zip(ATTENTION, halves)), 2), programs.LOADED])
        else:
            job.update(code_bytes=programs.program(job["kernel"])["code"], load_us=list(programs.load(job["kernel"])))
    return jobs


def join(work, machine):
    p = Prices(machine)
    out = json.loads(json.dumps(work))
    jobs = {}
    setup = p.need("launch set-up", "RSP launch", 1)
    start = {"launch set-up": [setup, p.used["launch set-up"]["source"]]}

    def job(name, kernel, rsp, *, alone=start, most=1, **more):
        """A program run; the same name always means the same run."""
        row = dict(kernel=kernel, most=most, **(dict(rsp={"launch": rsp}) if rsp is not None else {}), **more, **(dict(alone=alone) if alone else {}))
        if jobs.setdefault(name, row) != row:
            raise ValueError(f"{name}: two prices for one job")
        return dict(job=name, launches=1)

    width = {}                                  # Values of a layer's state, from the matrices that read it.
    for stage in out["stages"]:
        for block in stage["blocks"]:
            if block["kernel"].split("|")[0] in ("q", "k", "v", "gate/up", "word rows"):
                width.setdefault(stage["op"].split(" ")[0], block["shape"][1])
    layer_steps = Counter(stage["op"].split(" ")[0] for stage in out["stages"] if stage["op"][0].isdigit())

    for stage in out["stages"]:
        layer = stage["op"].split(" ")[0]
        before = {}

        def add(field, us):
            before[field] = before.get(field, 0.) + us

        if layer in layer_steps:                # Norms, additions and the rest, spread evenly over the steps of a layer.
            share = 1 / layer_steps[layer]
            add("pass", share * p.need("rest of a layer, each pass", "layer and pass", 1))
            add("position", share * p.need("norms, additions and mixing", "value of layer width", width[layer]))
            add("position", share * p.need("rest of a layer, each position", "value of layer width", width[layer]))
        entries = {c["input"]: c for c in stage["codes"]}
        own = {name for name, c in entries.items() if c["readers"] == 1 and list(c["either"]) == ["code"]}    # Coded where it stands.
        shared = {name for name in entries if name not in own}
        matrices = Counter(b["name"].rsplit(" ", 1)[0] for b in stage["blocks"])
        scan = False
        for b in stage["blocks"]:
            (unit, _), wire, (rows, columns), code = b.pop("kernel").split("|"), b.pop("wire"), b.pop("shape"), b.pop("code")
            b.update(rsp=0., cpu=0.)
            if unit in ("word rows", "first pass", "rows again"):
                scan = unit
                b["rsp_moves"] = b["bytes"] * programs.LOAD_BYTE
                if unit == "rows again":
                    b["rsp"] = p.library(f"scan second pass {rows}x{columns}", "scan second pass 128x512", rows * columns / (128 * 512))[0]
                    b["cpu"] = p.need("pack a chosen word row", "value", rows * columns)
                    continue
                if unit == "first pass":
                    us = p.library(f"scan first pass {rows}x{columns}", "scan first pass 256x512", rows * columns / (256 * 512))
                    b.update(job(f"first pass {rows}x{columns}", "scan first pass", us, alone=None))
                elif wire == "q8":
                    us = p.library(f"q8 word scan {rows}x{columns}, no exact sums", "q8 word scan 128x512, no exact sums", rows * columns / (128 * 512))
                    b.update(job(f"word scan {rows}x{columns}", "word scan, 8 bits", us, alone=None))
                else:
                    row = formula.price(f"q{bits(wire)} word scan {rows}x{columns}")
                    b.update(job(f"word scan {rows}x{columns}", "word scan, 6 bits", [p.note(f"{wire} word scan {rows}x{columns}", row["pass"][1], "formula: " + row["basis"]), "formula"], alone=None))
                b["cpu"] = p.need("word scan block, CPU part", "RSP launch", 1)
                continue
            b.update(job(f"{JOINT.get(unit, unit)} {wire} {rows}x{columns}", PROGRAM[bits(wire)], None, most=MOST, **p.matrix(wire, rows, columns)))
            cpu = p.need("clear a result slot", "result", rows) + p.need("convert a result", "result", rows)
            if code in shared:                  # Each block takes its share of the matrix's own copy of the shared code.
                cpu += p.need("copy a saved code", "value", columns) * len(unit.split("/")) / matrices[b["name"].rsplit(" ", 1)[0]]
            b["cpu"] = {"position": cpu}
            if b.get("kind") == "activation":   # It waits for the other two products, so the RSP stands still meanwhile.
                coding = p.need("code and pack a value in place", "value", columns)
                ways = {}
                for way, name in (("cpu, exact", "activation, exact"), ("cpu, table", "activation, table")):
                    us = p.unit(name, "output value", columns)
                    if us is not None:
                        ways[way] = dict(alone_cpu_us={"position": us + coding})
                us = p.unit("activation on the RSP", "output value", columns)
                if us is not None:
                    ways["rsp, tables"] = dict(alone_cpu_us={"position": coding}, **job(f"activation {columns}", "activation, V6 tables", [us, p.used["activation on the RSP"]["source"]]))
                us = p.library(f"gated SiLU and Q12 input, {columns} columns", "gated SiLU and Q12 input, 384 columns", columns / 384)
                ways["rsp, coded there too"] = job(f"activation and coding {columns}", "activation", us)
                b["either"] = ways
                own.discard(code)
        if scan:                                # Each pass codes the input in its own steps.
            add("pass", p.need("code the word scan input", "input value", width[""] if "" in width else columns))
        if scan == "word rows":
            stage["pre_rsp"] = p.need("word scan, likely rows summed exactly", "value of layer width", columns)
        if scan == "rows again":                # One launch for all of them, after the last has landed.
            stage.update(job("chosen rows", "scan second pass", [0., "its time is with the rows"]))
        stage["pre_rsp"] = stage["pre_rsp"] or 0.
        coding = sum(p.need("code and pack a value in place", "value", entries[name]["values"]) for name in sorted(own) if matrices and not any(
            b.get("kind") == "activation" for b in stage["blocks"]))
        if stage.get("kind") == "attention math":
            heads = stage.pop("heads")
            size = heads["query"] * heads["size"]
            first, past = (p.need(f"attention math, {n}", "value of layer width", size) for n in ("each position", "each earlier position"))
            rsp, more, runs = p.attention(**{"heads": heads["query"], "kept_heads": heads["kept"], "size": heads["size"]})
            stage["either"] = {
                "cpu": dict(pre_cpu={"position": first + coding, "past": past}),
                "rsp": dict(pre_rsp={"position": rsp, "past": more}, **job(f"attention math {heads['query']}x{heads['size']}", "attention stages", [0., "its time grows with the position"],
                            alone={"launch set-up": [runs * setup, start["launch set-up"][1]]}))}
        elif coding:
            add("position", coding)
        if stage.get("kind") == "router":
            rows, columns = stage.pop("weights")
            name = f"router {rows}x{columns}"
            ways = {"cpu": dict(pre_cpu={"position": p.need("router", "weight", rows * columns)})}
            us, around = p.library(name, "router 36x512", rows * columns / (36 * 512)), p.unit("work around an RSP router", "input value", columns)
            if around is not None:
                ways["rsp"] = dict(pre_cpu={"position": around}, **job(name, "router 36x512", us, alone=None))
            stage["either"] = ways
        codes = []
        for c in stage["codes"]:
            if c["input"] not in shared:
                continue
            if "norm_code" in c["either"]:
                p.missing["norm and code in one pass"] += 1
            codes.append(dict(input=c["input"], format=c["format"], us=p.need("code a value", "value", c["values"])))
        stage["codes"] = [] if scan else codes
        stage["pre_cpu"] = before or 0.

    for stage in out["stages"]:
        for item in (stage, *stage["blocks"], *stage["codes"]):
            for each in (item, *item.get("either", {}).values()):
                slowed(each)

    uses = {b["pool"]: out["choices"][b["choice"][0]] for s in out["stages"] for b in s["blocks"] if "choice" in b}
    out["pool"] = [dict(row, uses=uses[row["name"]]["take"] / uses[row["name"]]["items"] if row["name"] in uses else 1) for row in out["pool"]]
    fixed = machine["fixed_ram"]
    routed = any("rsp" in s["either"] for s in out["stages"] if s.get("kind") == "router")
    most = max(width.values())
    small = [w for w in out.pop("other_weights") if w.get("bytes")]
    out["ram_fixed"] = [
        dict(name="attention history", bytes=sum(s["bytes_per_position_16bit"] for s in out.pop("states")) * fixed["history"]["positions"]),
        dict(name="router and norm weights", bytes=sum(
            round(w["bytes"] / 4 * fixed["router weights"]["bytes_a_weight"]) if w.get("role") == "router" and routed else w["bytes"] for w in small)),
        dict(name="working areas", bytes=0, bytes_per_batch_position=round(fixed["working areas"]["bytes_a_value_and_position"] * most)),
        *(dict(name=name, bytes=row["bytes"]) for name, row in fixed.items() if "bytes" in row)]
    out.update(jobs=with_programs(jobs), imem_bytes=programs.IMEM, prices=dict(sorted(p.used.items())), missing_prices=dict(sorted(p.missing.items())))
    return out


def envelope(work, machine, *, start="cold", prompt_positions=16, words=10, picks=None, where=None):
    """What solve_reply.py reads."""
    return dict(work=join(work, machine), machine=machine, build=machine["build"], start=start, prompt_positions=prompt_positions, words=words,
                **(dict(picks=picks) if picks else {}), **(dict(where=where) if where else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path); parser.add_argument("out", type=Path)
    parser.add_argument("--machine", type=Path, default=CONSOLE)
    parser.add_argument("--start", choices=("cold", "preloaded"), default="cold")
    parser.add_argument("--prompt-positions", type=int, default=16); parser.add_argument("--words", type=int, default=10)
    parser.add_argument("--picks", type=Path)
    a = parser.parse_args()
    priced = envelope(json.loads(a.work.read_text()), json.loads(a.machine.read_text()), start=a.start, prompt_positions=a.prompt_positions,
                      words=a.words, picks=json.loads(a.picks.read_text()) if a.picks else None)
    a.out.write_text(json.dumps(priced))
    print("jobs:", ", ".join(priced["work"]["jobs"]))
    print("not priced, so not offered:", priced["work"]["missing_prices"] or "nothing")


if __name__ == "__main__":
    main()
