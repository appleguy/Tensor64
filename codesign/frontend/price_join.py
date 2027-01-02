"""Join the kernel library and the machine's measured prices to an imported work list.

    python price_join.py WORK.json PRICES.json OUT.json [--planner-today]

A price is found by operation, format and shape. Every price used is listed with its source label; one that has
no acceptable source stays out of the list and is named in missing_prices, and an alternative with no price is
not offered. --planner-today writes input codes the way the planner reads them now (one cost a code).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kernels"))
import costs

JOINT = {"q": "attention", "k": "attention", "v": "attention"}    # Matrices read at the same point of a pass.


class Prices:
    def __init__(self, spec):
        self.spec, self.used, self.missing = spec, {}, Counter()
        self.units = {name: row.get("per") for name, row in spec.get("unit_prices", {}).items()}
        self.table = {}
        if "unit_prices" in spec:
            for name, row in spec["unit_prices"].items():
                if row.get("us") is not None and row.get("source"):
                    self.table[name] = float(row["us"]), row["source"]
            self.launches = spec.get("launches", {})
        else:
            for line in Path(spec["table"]).read_text().splitlines():
                name, value, source = line.split("\t")
                if source.startswith(tuple(spec["accept"])) and "other numbers" not in source:
                    self.table[name] = float(value), source
            self.launches = json.loads(Path(spec["launch_times"]).read_text())

    def get(self, name, count=1):
        """The price of an operation, or None; count says how many items asked for a missing one."""
        if name in self.table:
            self.used[name] = self.table[name]
            return self.table[name][0]
        self.missing[name] += count
        return None

    def need(self, name):
        value = self.get(name)
        if value is None:
            raise KeyError(f"no price for {name!r}, and the list cannot be written without it")
        return value

    def for_count(self, name, unit, count):
        """Price a known number of units; never silently change the unit of a measurement."""
        if self.units.get(name) != unit:
            self.missing[f"{name} (per {unit})"] += 1
            return None
        value = self.get(name)
        return None if value is None else value * count

    def matrix(self, wire, rows, columns):
        """RSP microseconds by positions for one launch of a whole-matrix program, or None."""
        code = self.spec["matrix_program"].get(wire)

        def one(n):
            key = f"{code} {rows}x{columns}x{n}"
            if key not in self.launches:
                return None
            us, size, _ = self.launches[key]
            return us + size / 1000 * self.need("RSP transfers over event, 1,000 bytes")
        out = {}
        for n in range(1, self.spec["positions_a_launch"] + 1):
            direct = one(n)
            if direct is None:    # A count nobody timed: launches of three and a rest, each timed.
                parts = [one(3)] * (n // 3) + ([one(n % 3)] if n % 3 else [])
                if not parts or None in parts:
                    return None
                out[str(n)] = [sum(parts), "sum of event launches"]
            else:
                out[str(n)] = [direct, "event, this shape, + console transfer price a byte"]
        return out


def join(work, spec, today=False):
    p = Prices(spec)
    out = json.loads(json.dumps(work))
    jobs, packed, unpriced = {}, set(), set()
    for stage in out["stages"]:
        group = stage["op"].split(" ", 1)[1] if stage["op"][0].isdigit() else stage["op"]
        stage["pre_cpu"], stage["pre_rsp"] = {}, 0.0

        def add(field, value):
            stage["pre_cpu"][field] = stage["pre_cpu"].get(field, 0.0) + value

        if group in spec["unattributed_share"]:
            share = spec["unattributed_share"][group]
            for field in ("pass", "position"):
                value = p.get(f"rest, {field}")
                if value is not None:
                    add(field, share * value)
        entries = {c["input"]: c for c in stage["codes"]}
        in_place = {name for name, c in entries.items() if c["readers"] == 1 and list(c["either"]) == ["code"]}
        matrices = Counter(b["name"].rsplit(" ", 1)[0] for b in stage["blocks"])
        for b in stage["blocks"]:
            unit, wire, (rows, columns) = b["kernel"].split("|")[0], b.pop("wire"), b.pop("shape")
            code = b.pop("code")
            stem = b["name"].rsplit(" ", 1)[0]
            b.pop("kernel")
            if unit in ("first pass", "rows again"):
                name = f"word scan {unit}, {wire} {rows}x{columns}"
                kernel_name = f"scan first pass {rows}x{columns}"
                if unit == "first pass" and wire == "q8" and kernel_name in costs.table():
                    rsp, standing = costs.cost(kernel_name)
                    p.used[kernel_name] = (rsp, f"kernel library, {standing}")
                    cpu = p.get(f"CPU for one block of {rows} word rows")
                else:
                    rsp, cpu = p.get(f"{name}, RSP"), p.get(f"{name}, CPU")
                if rsp is None or cpu is None:
                    unpriced.add(stage["op"])
                else:
                    b.update(rsp=rsp, cpu=cpu)
                continue
            if unit == "word rows":
                name = f"{wire} word scan {rows}x{columns}, no exact sums"
                try:
                    us, standing = costs.cost(name)
                    b["rsp"], p.used[name] = us, (us, f"kernel library, {standing}")
                except KeyError:
                    p.missing[name] += 1
                cpu = p.get(f"CPU for one block of {rows} word rows")
                if cpu is not None:
                    b["cpu"] = cpu
                continue
            job = f"{JOINT.get(unit, unit)} {wire} {rows}x{columns}"
            if job not in jobs:
                times = p.matrix(wire, rows, columns)
                setup = p.get("launch set-up")
                jobs[job] = None if times is None or setup is None else dict(
                    kernel=f"{wire} matrix", most=len(times), rsp_measured=times,
                    alone={"launch set-up": [setup, p.used["launch set-up"][1]]})
            if jobs[job] is None:
                p.missing[f"matrix program {wire} {rows}x{columns}"] += 1
            else:
                b.update(job=job, launches=1, rsp=0.0)
            if p.units:
                clear = p.for_count("clear a result slot", "result", rows)
                convert = p.for_count("convert a result", "result", rows)
                cpu = None if clear is None or convert is None else clear + convert
            else:
                cpu = p.need("launch set-up, position") + rows * p.need("convert a result")
            if cpu is None:
                raise KeyError("missing price for clear a result slot or convert a result")
            if code in entries and entries[code]["readers"] > 1:    # Each block takes its own copy of the shared code.
                per_matrix = matrices[stem] / len(unit.split("/"))
                cpu += columns * p.need("copy a saved code") / per_matrix
            b["cpu"] = {"position": cpu}
            if "either" in b:    # The activation, and with it the code of the product, waits for the other results.
                if code in in_place:
                    b["alone_cpu_us"] = {"position": columns * p.need("code and pack a value in place")}
                    packed.add(code)
                exact, fast = p.get("activation on the CPU, exact"), p.get("activation on the RSP")
                b["either"] = {way: cost for way, cost in (
                    ("cpu", exact is not None and {"alone_cpu_us": {"position": exact}}),
                    ("rsp", fast is not None and {"rsp": {"position": fast}})) if cost}
                if not b["either"]:
                    del b["either"], b["kind"]
        if stage.get("kind") == "attention math":
            first, grows = p.get("attention math, position"), p.get("attention math, each earlier position")
            rsp = p.get("attention math on the RSP")
            stage["either"] = {way: cost for way, cost in (
                ("cpu", first is not None and grows is not None and {"pre_cpu": {"position": first, "past": grows}}),
                ("rsp", rsp is not None and {"pre_rsp": rsp})) if cost}
        if stage.get("kind") == "router":
            cpu, rsp, around = (p.get(n) for n in ("router on the CPU", "router on the RSP", "CPU around the RSP router"))
            stage["either"] = {way: cost for way, cost in (
                ("cpu", cpu is not None and {"pre_cpu": cpu}),
                ("rsp", rsp is not None and around is not None and {"pre_cpu": around, "pre_rsp": rsp})) if cost}
        if "either" in stage and not stage["either"]:
            del stage["either"], stage["kind"]
        if any(b["name"].startswith("word rows") for b in stage["blocks"]):
            again = p.get("word scan, rows checked again")
            if again is not None:
                stage["pre_rsp"] = again
        kept = []
        for c in stage["codes"]:
            if c["input"] in in_place:
                if c["input"] not in packed and not any(b.get("kind") == "activation" for b in stage["blocks"]):
                    add("position", c["values"] * p.need("code and pack a value in place"))
                    packed.add(c["input"])
                continue
            either = {}
            for way, operation in (("code", "code a value"), ("norm_code", "code and normalize a value")):
                if way in c["either"]:
                    value = p.get(operation)
                    if value is not None:
                        either[way] = {"us": c["values"] * value}
            c.pop("readers"), c.pop("values")
            c["either"] = either
            if today:    # The planner reads one cost a code and none of the alternatives.
                if "code" in either:
                    kept.append(dict(input=c["input"], format=c["format"], us=either["code"]["us"]))
            else:
                kept.append(c)
        stage["codes"] = kept
        if not stage["pre_cpu"]:
            stage["pre_cpu"] = 0.0
    if unpriced:    # A program with no price would count as free: do not offer it, and say so.
        gone = {name for s in out["stages"] if s["op"] in unpriced for name in s["when"]["word scan"]}
        ways = [w for w in out["options"]["word scan"] if w not in gone]
        out["not_offered"] = {"word scan": sorted(gone), "words": "unchecked", "stages": [
            s for s in out["stages"] if s["op"] in unpriced]}
        out["options"]["word scan"] = ways
        out["stages"] = [s for s in out["stages"] if s["op"] not in unpriced]
        dropped = {b["pool"] for s in out["not_offered"]["stages"] for b in s["blocks"]}
        out["pool"] = [row for row in out["pool"] if row["name"] not in dropped]
        out["cart_fixed"] = [row for row in out["cart_fixed"] if set(row["when"]["word scan"]) & set(ways)]
    uses = {}
    for stage in out["stages"]:
        for b in stage["blocks"]:
            if "choice" in b:
                chosen = out["choices"][b["choice"][0]]
                uses[b["pool"]] = chosen["take"] / chosen["items"]
    out["pool"] = [dict(row, uses=uses.get(row["name"], 1)) for row in out["pool"]]
    out.update(spec["machine"])
    out["jobs"] = {name: job for name, job in jobs.items() if job}
    out["prices"] = {name: {"us": value, "source": source} for name, (value, source) in sorted(p.used.items())}
    out["missing_prices"] = dict(sorted(p.missing.items()))
    return out


if __name__ == "__main__":
    work, spec = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
    priced = join(work, spec, today="--planner-today" in sys.argv)
    Path(sys.argv[3]).write_text(json.dumps(priced))
    print("jobs", list(priced["jobs"]))
    print("missing", priced["missing_prices"])
