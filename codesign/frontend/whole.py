"""Public definition + config + weight header -> the work list, with the speedups the graph allows as open choices.

Usage: whole.py inputs/MODEL.json OUT.json
Nothing here knows a model's name or size. Roles come from how values flow in the exported graph, sizes from the
config and header, formats from the header. No price is written: prices are the price part's job.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from math import ceil, prod
from pathlib import Path

import export_whole

HERE = Path(__file__).resolve().parent
PASS = ("view", "reshape", "unsqueeze", "to", "_assert_tensor_metadata", "contiguous", "clone", "transpose")
# llama.cpp's standard GGUF tensor names for each structural role: a property of the file format, not of a model.
GGUF = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output", "router": "ffn_gate_inp",
        "gate": "ffn_gate", "up": "ffn_up", "down": "ffn_down", "table": "token_embd", "output": "output",
        "attention norm": "attn_norm", "ffn norm": "ffn_norm", "final norm": "output_norm"}
NONE, LAST, ALL = 0, 1, 2


def kind(node):
    """Short name of a call: 't64.norm', 'add', 'view', ..."""
    name = str(node.target).removeprefix("aten.")
    return name.removesuffix(".default") if name.startswith("t64.") else name.split(".")[0]


def tensors(args):
    for a in args:
        if hasattr(a, "op"):
            yield a
        elif isinstance(a, (list, tuple)):
            yield from tensors(a)


def shape(node):
    return list(node.meta["val"].shape)


def uses_of(node):
    """The operations that read this value, looking through views."""
    for u in node.users:
        if u.op == "call_function" and kind(u) in PASS:
            yield from uses_of(u)
        else:
            yield u


def source(node):
    while node.op == "call_function" and kind(node) in PASS:
        node = node.args[0]
    return node


def value_numbers(nodes, target):
    """Equal computations get equal numbers; views keep their input's number."""
    seen, number = {}, {}
    for n in nodes:
        if n.op == "placeholder":
            number[n] = seen.setdefault(("in", target.get(n.name, n.name)), len(seen))
        elif n.op == "call_function":
            if kind(n) in PASS and kind(n) != "transpose":
                number[n] = number[n.args[0]]
                continue
            def key(a):
                if hasattr(a, "op"):
                    return number[a]
                return tuple(map(key, a)) if isinstance(a, (list, tuple)) else repr(a)
            number[n] = seen.setdefault((str(n.target), key(n.args), repr(sorted(n.kwargs.items()))), len(seen))
    return number


def demand(nodes, positions):
    """Which positions of each value anything later needs. Every op is position by position except two:
    a slice that shortens the position axis asks only for the last, and attention needs all earlier keys and values."""
    need = {n: NONE for n in nodes}
    for n in reversed(nodes):
        if n.op == "output":
            for a in tensors(n.args):
                need[a] = ALL
            continue
        if n.op != "call_function":
            continue
        for i, a in enumerate(tensors(n.args)):
            want = need[n]
            if kind(n) == "slice" and want:
                dim = n.args[1]
                if shape(a)[dim] == positions and shape(n)[dim] == 1:
                    want = LAST
            if kind(n) == "t64.attend" and want and i > 0:
                want = ALL
            need[a] = max(need[a], want)
    return need


def position_only(nodes, target):
    """Values that depend on the position and the model's constants alone."""
    only = {}
    for n in nodes:
        if n.op == "placeholder":
            only[n] = n.name == "position_ids" or n.name in target
        elif n.op == "call_function":
            only[n] = all(only[a] for a in tensors((*n.args, *n.kwargs.values())))
    return only


def role_of(node):
    """A matrix's role, from where its input comes and where its result goes."""
    x, users = source(node.args[0]), list(uses_of(node))
    def reaches(name, start, depth=3):
        return any(kind(u) == name if u.op == "call_function" else False for u in start) or (
            depth > 0 and any(reaches(name, list(uses_of(u)), depth - 1) for u in start if u.op == "call_function"))
    for u in users:    # Queries and keys pass through the rotation on the way.
        for a in uses_of(u) if u.op == "call_function" and kind(u) == "t64.rotate" else [u]:
            if a.op == "call_function" and kind(a) == "t64.attend":
                return "qkv"[[source(source(x).args[0] if kind(source(x)) == "t64.rotate" else x) for x in a.args[:3]].index(node)]
    if x.op == "call_function" and kind(x) == "t64.attend":
        return "o"
    if any(u.op == "call_function" and kind(u) == "t64.activate" for u in users):
        return "gate"
    if x.op == "call_function" and kind(x) == "mul" and any(kind(a) == "t64.activate" for a in tensors(x.args)):
        return "down"
    if any(u.op == "call_function" and kind(u) == "mul" and any(kind(a) == "t64.activate" for a in tensors(u.args) if a.op == "call_function") for u in users):
        return "up"
    if reaches("topk", users):
        return "router"
    if any(u.op == "output" for u in users) or reaches("output", users, 1):
        return "output"
    raise NotImplementedError(f"no rule for the role of matrix {node.name}")


def parse(program):
    """Every matrix, norm and table of the graph with its role and layer."""
    target = {s.arg.name: s.target for s in program.graph_signature.input_specs if s.target}
    nodes = list(program.graph.nodes)
    found, layer = [], 0
    def index(path):
        m = re.search(r"\.(\d+)\.", path)
        return int(m.group(1)) if m else None
    for n in nodes:
        if n.op != "call_function":
            continue
        k = kind(n)
        if k in ("t64.block_matmul", "linear"):
            weight = n.args[1]
            path = target[weight.name]
            rows, columns = shape(weight)
            item = n.args[5] if k == "t64.block_matmul" and n.args[5] >= 0 else None
            found.append(dict(node=n, role=role_of(n), layer=index(path), item=item, rows=rows, columns=columns,
                              coded=k == "t64.block_matmul"))
        elif k == "t64.norm":
            users = {u for u in uses_of(n)}
            readers = [m for u in users if u.op == "call_function" and kind(u) in ("t64.block_matmul", "linear")
                       for m in [role_of(u)]]
            path = target[n.args[1].name]
            where = "attention norm" if set(readers) & set("qkv") else "ffn norm" if readers and set(readers) <= {"router", "gate", "up"} else None
            if where is None and any(u.op == "call_function" and kind(u) == "t64.when_chosen" for u in users):
                where = "ffn norm"
            found.append(dict(node=n, role=where or "final norm", layer=index(path), item=None,
                              rows=shape(n.args[1])[0], columns=None, coded=False))
        elif k == "t64.table_rows":
            rows, columns = shape(n.args[1])
            found.append(dict(node=n, role="table", layer=None, item=None, rows=rows, columns=columns, coded=True))
    return nodes, target, found


class Formats:
    """Wire form of each matrix: from the GGUF header by standard name, or from a by-role file when the header
    holds the source weights only. Either way every header tensor's shape is checked against the graph."""
    def __init__(self, spec, target):
        header = spec["header"] if isinstance(spec["header"], dict) else json.loads((HERE / "inputs" / spec["header"]).read_text())
        self.tensors = {t["name"]: t for t in header["tensors"]}
        self.by_role = json.loads(Path(spec["formats_by_role"]).read_text()) if "formats_by_role" in spec else None
        self.wire = {enc: (wire, size, values) for enc, (wire, size, values) in target["formats"].items()}
        if "wire_forms" in spec:
            for name, w in json.loads(Path(spec["wire_forms"]).read_text())["wire"].items():
                self.wire[name] = (name, w["bytes"], w["per"])
        self.code = target["input_code"]
        self.word_table = spec.get("word_table")
        self.used = Counter()
        self.shapes = Counter(tuple(t["shape"]) for t in self.tensors.values())

    def of(self, m):
        """(header name or None, encoding)"""
        role, layer, item = m["role"], m["layer"], m["item"]
        want = [m["rows"]] if m["columns"] is None else [m["rows"], m["columns"]]
        if self.by_role is not None:
            if self.shapes[tuple(want)] == 0:
                raise ValueError(f"header has no tensor of shape {want} for role {role}")
            if not m["coded"]:
                return None, "F32"
            key = ("ffn." if role in ("gate", "up", "down") else "attn.") + role
            if role in ("table", "output"):
                return None, self.word_table["encoding"] if self.word_table else None
            per_layer = self.by_role.get("by_role_layers", {}).get(key, {})
            return None, per_layer["wire"] if layer in per_layer.get("layers", []) else self.by_role["by_role"][key]
        stem = GGUF[role] + ("_exps" if item is not None else "")
        name = f"blk.{layer}.{stem}.weight" if layer is not None else f"{stem}.weight"
        if role == "output" and name not in self.tensors:
            name = f"{GGUF['table']}.weight"    # Tied: the table is also the output matrix.
        t = self.tensors[name]
        have = t["shape"][1:] if item is not None or (role == "router" and len(t["shape"]) == 3) else t["shape"]
        if list(have) != want:
            raise ValueError(f"{name}: header shape {t['shape']}, graph {want}")
        self.used[name] += 1
        return name, t["encoding"]


def build(spec, model_name=None):
    """spec: a dict, or the path of a JSON file holding it."""
    if not isinstance(spec, dict):
        model_name, spec = Path(spec).stem, json.loads(Path(spec).read_text())
    target = json.loads((HERE / "inputs/target.json").read_text())
    positions = 7    # Any length above one; only "last" against "all" depends on it.
    config, program = export_whole.export(spec["config"], positions)
    nodes, names, found = parse(program)
    formats = Formats(spec, target)
    number, need, fixed = value_numbers(nodes, names), demand(nodes, positions), position_only(nodes, names)
    layers = config.num_hidden_layers

    code_of, codes = {}, {}    # node -> code key; key -> facts
    for m in found:
        n = m["node"]
        if not m["coded"] or m["role"] == "table":
            continue
        x = source(n.args[0])
        key = code_of[n] = number[x]
        while x.op == "call_function" and kind(x) == "slice":    # Dropping positions does not change the others.
            x = source(x.args[0])
        c = codes.setdefault(key, dict(layer=m["layer"], item=m["item"], role=m["role"], readers=0, values=m["columns"],
                                       either=["code", "norm_code"] if x.op == "call_function" and kind(x) == "t64.norm" else ["code"]))
        c["readers"] += 1

    def code_name(c):
        group = "attention input" if c["role"] in "qkv" else "expert input" if c["role"] in ("gate", "up") else f"{c['role']} input"
        item = f" expert {c['item']}" if c["role"] == "down" and c["item"] is not None else ""
        return f"{c['layer']}{item} {group}" if c["layer"] is not None else group

    stages, pool, other = {}, [], []
    def stage(layer, group):
        return stages.setdefault((layer, group), {"op": f"{layer} {group}", "positions": None, "pre_cpu": None,
                                                  "pre_rsp": None, "blocks": [], "codes": []})
    def positions_of(m):
        # Only the last position: nothing later needs more, or the input has already been cut to it.
        return "last" if need[m["node"]] == LAST or shape(m["node"].args[0])[-2] == 1 else "all"

    matrices = [m for m in found if m["columns"] is not None and m["role"] != "table"]
    group_of = {"q": "attention", "k": "attention", "v": "attention", "o": "attention output", "router": "router"}
    def group(m):
        return group_of.get(m["role"], "experts" if m["item"] is not None else "feed-forward")
    later = {"attention": "attention output"}
    mixed = {(m["layer"], group(m)) for m in matrices if positions_of(m) == "all"}

    # Matrices of one chosen item that read the same code and have the same shape share a job name.
    joint = defaultdict(list)
    for m in matrices:
        if m["item"] is not None:
            joint[(m["layer"], m["item"], code_of.get(m["node"]), m["rows"], m["columns"])].append(m["role"])
    count = Counter()
    for m in matrices:
        role, layer, item, n = m["role"], m["layer"], m["item"], m["node"]
        name, encoding = formats.of(m)
        where = "output" if role == "output" else group(m)
        if positions_of(m) == "last" and (layer, where) in mixed:
            where = later[where]    # A stage has one set of positions.
        s = stage("" if role == "output" else layer, where)
        s["positions"] = positions_of(m)
        if not m["coded"]:
            other.append(dict(name=name or f"{layer} {role}", stage=s["op"], bytes=prod((m["rows"], m["columns"])) * 4, format="F32", role=role))
            if role == "router":
                s["weights"] = [m["rows"], m["columns"]]
            continue
        if role == "output":
            form = formats.wire[encoding] if encoding else None
            height, stem, unit = target["table_row_group"], target["table_job"], "word rows"
        else:
            form = formats.wire[encoding]
            height = target["row_group"]
            unit = "/".join(joint[(layer, item, code_of[n], m["rows"], m["columns"])]) if item is not None else role
            stem = f"{layer} {unit}" if item is None else f"{layer} expert {item} {unit}"
        c = codes[code_of[n]]
        if form is None:    # By-role files say nothing about the word table.
            if not any(o["stage"] == s["op"] for o in other):
                other.append(dict(name="word table", stage=s["op"], rows=m["rows"], columns=m["columns"], format=None))
        else:
            wire, size, values = form
            padded = ceil(m["columns"] / values) * values
            groups = [(min(height, m["rows"] - start) * padded * size // values, min(height, m["rows"] - start))
                      for start in range(0, m["rows"], height)]
            read = (formats.word_table or {}).get("recorded_read") if role == "output" else None
            if read:    # A measured amount of the table, in the place of every row.
                rows_read = json.loads(Path(read["file"]).read_text())["reads"]
                total = sum(r["bytes"] for r in rows_read if r["pass"] == read["pass"] and r["operator"] == read["operator"])
                groups = [(read["block_bytes"], round(read["block_bytes"] * values / (padded * size)))] * (total // read["block_bytes"])
            for start, (bytes_, block_rows) in enumerate(groups):
                block = f"{stem} {count[stem]}"
                count[stem] += 1
                b = dict(name=block, pool=block, bytes=bytes_, kernel=f"{unit}|{wire}", wire=wire,
                         shape=[block_rows, padded], code=code_name(c))
                if item is not None:
                    b["choice"] = [str(layer), item]
                if role == "down" and start == 0:    # The activation runs where the product it scales is first read.
                    b.update(kind="activation", either={"cpu": {}, "rsp": {}})
                s["blocks"].append(b)
                row = dict(name=block, bytes=bytes_)
                if item is not None:    # One picked item's blocks: the card may start on the rest while the cartridge sends the first.
                    row["group"] = f"{layer} {item}"
                pool.append(row)
        entry = dict(input=code_name(c), format=formats.code.get(form[0] if form else None, "q8 blocks"), kind="input coding",
                     readers=c["readers"], values=c["values"],
                     either={way: {} for way in c["either"]})
        if entry not in s["codes"]:
            s["codes"].append(entry)

    for m in found:
        if m["role"] == "table" or m["columns"] is None:
            name, encoding = formats.of(m)
            stage_name = "embedding" if m["role"] == "table" else "output" if m["layer"] is None else \
                f"{m['layer']} {'attention' if m['role'] == 'attention norm' else 'router'}"
            if m["role"] == "table":
                other.append(dict(name=name or "word table", stage=stage_name, read="one row a position", format=encoding))
            else:
                other.append(dict(name=name or f"{m['layer']} {m['role']}", stage=stage_name, bytes=m["rows"] * 4, format="F32"))

    choices = {}
    topk = [n for n in nodes if n.op == "call_function" and kind(n) == "topk"]
    for (layer, g), s in stages.items():
        items = {b["choice"][1] for b in s["blocks"] if "choice" in b}
        if items:
            choices[str(layer)] = {"items": len(items), "take": topk[layer].args[1]}
            s["known_after"] = f"{layer} router"

    order = ["attention", "attention output", "router", "experts", "feed-forward", "output"]
    out = [stages[k] for k in sorted(stages, key=lambda k: (layers if k[0] == "" else k[0], order.index(k[1])))]
    for s in out:
        s["op"] = s["op"].strip()

    for (layer, g), s in stages.items():
        work = {"attention output": "attention math", "router": "router"}.get(g)
        if work:
            s.update(kind=work, either={"cpu": {}, "rsp": {}})

    options, cart_fixed = {}, []
    split_output(out, pool, target.get("word_splits", {}), options, cart_fixed)
    states = []
    for i, n in enumerate([n for n in nodes if n.op == "call_function" and kind(n) == "t64.attend"]):
        q, k, v = (shape(a) for a in n.args[:3])
        stages[i, "attention output"]["heads"] = {"query": q[1], "kept": k[1], "size": k[3]}
        states.append({"name": f"{i}.history", "kind": "grows", "order": "prompt",
                       "bytes_per_position_16bit": 2 * (k[1] * k[3] + v[1] * v[3])})

    trig = [n for n in nodes if n.op == "call_function" and kind(n) in ("cos", "sin")]
    once = {number[n] for n in trig if fixed[n]}
    ops = Counter(kind(n) for n in nodes if n.op == "call_function")
    unused = sorted(set(formats.tensors) - set(formats.used)) if formats.by_role is None else []
    return {"model": model_name, "stages": out, "choices": choices, "states": states, "pool": pool,
            "other_weights": other, "options": options, "cart_fixed": cart_fixed,
            "once_per_position": {"sine and cosine in graph": len(trig), "position only": sum(fixed[n] for n in trig),
                                  "computed once a position": len(once)},
            "codes_summary": {"matrices coded": sum(c["readers"] for c in codes.values()), "codes": len(codes),
                              "with norm_code": sum("norm_code" in c["either"] for c in codes.values())},
            "operators": dict(sorted(ops.items())), "header_tensors": len(formats.tensors), "header_unused": unused,
            "prices": "absent"}


def split_output(stages, pool, splits, options, cart_fixed):
    """Offer an output scan in two steps: every row by its top bits, then the best rows again with the other bits.

    Sizes follow from the number format. The first pass ranks only, so its words are unchecked until the quality
    lane passes them. A format with no split listed gets no offer.
    """
    for at, whole in list(enumerate(stages)):
        scan = [b for b in whole["blocks"] if b["kernel"].startswith("word rows|")]
        split = splits.get(scan[0]["wire"]) if scan else None
        if not split:
            continue
        rows, values = sum(b["shape"][0] for b in scan), scan[0]["shape"][1]
        scales = values // split["values_a_scale"]
        top = values * split["top_bits"] // 8 + scales * split["top_scale_bytes"]
        rest = values * (split["bits"] - split["top_bits"]) // 8 + scales * split["rest_scale_bytes"]
        again = min(split["rows_again"], rows)
        ways = ["one pass", "two steps, other bits in the cartridge", "two steps, other bits on the card"]
        options["word scan"] = ways
        cart_fixed.append({"name": "other bits of every word row", "bytes": (rows - again) * rest, "when": {"word scan": [ways[1]]}})
        for row in pool:
            if row["name"] in {b["pool"] for b in scan}:
                row["when"] = {"word scan": [ways[0]]}
        head = {k: v for k, v in whole.items() if k not in ("op", "blocks", "codes")}

        def step(op, sizes, when, kernel, **more):
            blocks = []
            for k, (count, size) in enumerate(sizes):
                name = f"{op} {k}"
                pool.append(dict(name=name, bytes=size, when={"word scan": when}, **({"home": more["home"]} if "home" in more else {})))
                blocks.append(dict(name=name, pool=name, bytes=size, kernel=f"{kernel}|{scan[0]['wire']}", wire=scan[0]["wire"],
                                   shape=[count, values], code=scan[0]["code"], **more))
            return dict(head, op=op, blocks=blocks, codes=whole["codes"], when={"word scan": when}, words="unchecked")

        added = [step("coarse output", [(b["shape"][0], b["shape"][0] * top) for b in scan], ways[1:], "first pass")]
        for home, way, size in (("cart", ways[1], rest), ("card", ways[2], -(-rest // split["card_sector"]) * split["card_sector"])):
            added.append(step(f"chosen rows, {home}", [(1, size)] * again, [way], "rows again",
                              home=home, known_after="coarse output", joins=False))
        stages[at] = dict(whole, when={"word scan": [ways[0]]})
        stages[at + 1:at + 1] = added


def totals(work):
    stages = [s for s in work["stages"] if "one pass" in s.get("when", {}).get("word scan", ["one pass"])]
    blocks = [b for s in stages for b in s["blocks"]]
    return len(stages), len(blocks), sum(b["bytes"] for b in blocks)


if __name__ == "__main__":
    work = build(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(work, indent=1))
    print("stages %d blocks %d bytes %d (one pass)" % totals(work))
    print({k: work[k] for k in ("once_per_position", "codes_summary", "header_tensors", "header_unused")})
