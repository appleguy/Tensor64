#!/usr/bin/env python3
"""Keras graph (structure) + encodings (joined by layer name) + routes + catalogue -> work-only description.
generate.py GRAPH.keras.json ENCODINGS.json ROUTES.json OUT.work.json [--allow-scaled]
The work file holds kernels, shapes, counts, bytes and order. No times (kernels.json has clocks, price() joins them).
No model name and no model size appears here."""
import json, math, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/Volumes/sNVM/workspaces/Tensor64/repo")
from pathlib import Path
H = os.path.dirname(os.path.abspath(__file__))
WORK = str(Path(H).resolve().parents[2] / "work" / "general-model")
CAT = globals().get("CAT") or json.load(open(WORK + "/kernels.json"))

def structure(model):
    """What the planner's stages need from any graph. Each operator is described by its rule (operators.py); this only
    sorts the results into regions: everything between one residual add and the next is a region."""
    from codesign.event_sim.model_graph import keras_graph, load_graph      # the shared readers
    import operators
    g = keras_graph(model) if isinstance(model, dict) else model
    records, unknown = operators.describe(g)
    near = lambda node, step: {g.nodes[p]["op"] for p in step(node)}
    layers, vocab, tied, width = [], None, None, None
    for r in records:
        kind, node = r["kind"], r["node"]
        if kind == "table row":
            vocab, width = r["table"][1:]
        elif kind == "output scan":
            tied = r["tied"]
        elif kind == "attention":
            pass                                    # its four matrices carry the blocks
        elif kind == "matrix" and g.nodes[node]["op"] == "GroupedQueryAttention":
            name, out, cols = r["matrices"][0]
            part = name.rsplit(".", 1)[1]
            if part == "q":
                layers.append(dict(attn=[], kv_width=0, dense=[], experts={}, top_k=0, router=0))
            layers[-1]["attn"].append(("attn." + part, name.rsplit(".", 1)[0], out, cols))
            if part == "k":
                layers[-1]["kv_width"] = out
        elif kind == "matrix":
            name, out, cols = r["matrices"][0]
            if r["activation"] == "silu": role = "ffn.gate"
            elif "Multiply" in near(node, g.successors): role = "ffn.up"
            elif "Multiply" in near(node, g.predecessors): role = "ffn.down"
            elif "ExpertMix" in near(node, g.successors):
                layers[-1]["router"] = out; continue
            else:
                unknown.append(f"Dense ({name})"); continue
            layers[-1]["dense"].append((role, name, out, cols))
        elif kind == "expert choice":
            layers[-1]["top_k"] = r["top_k"]
        elif kind not in ("add", "multiply", "norm"):
            unknown.append(f"{g.nodes[node]['op']} ({r['name']})")
    for layer in layers:
        if layer["top_k"]:
            downs = [x for x in layer["dense"] if x[0] == "ffn.down"]
            for e, down in enumerate(downs):
                gate, up = [next(x for x in layer["dense"] if x[1] == down[1].replace("down", r)) for r in ("gate", "up")]
                layer["experts"][e] = [gate, up, down]
            layer["router"] = len(downs)
            layer["dense"] = []
    return dict(layers=layers, vocab=vocab, tied=tied, width=width, unknown=unknown)

def shared_inputs(model, group=lambda layer: "any"):
    """Every vector that matrices read, with its readers. Readers in one group (number format) can share one coding.

    once: codings needed, one a group. each: codings if every matrix codes its own. All counts are per position, with
    every expert; a guest that codes more than `once` repeats work."""
    from codesign.event_sim.model_graph import keras_graph
    g, rows = keras_graph(model), {}
    for node in g:
        d = g.nodes[node]
        uses = {"Dense": [d["layer"]], "GroupedQueryAttention": [d["layer"] + "." + part for part in ("q", "k", "v")]}.get(d["op"])
        for source, _, edge in g.in_edges(node, data=True) if uses else ():
            row = rows.setdefault(source, dict(input=source, values=edge["shape"][-1], readers={}))
            for name in uses:
                readers = row["readers"].setdefault(group(name), [])
                if name not in readers:
                    readers.append(name)
    for row in rows.values():
        row.update(once=len(row["readers"]), each=sum(map(len, row["readers"].values())))
    return list(rows.values())

def encoding_for(enc, role, name, i):
    """Wire form of one tensor: per-layer-name override, then role (optionally per layer), then source encoding."""
    if name in enc.get("by_name", {}):
        return enc["by_name"][name]
    if i in enc.get("by_role_layers", {}).get(role, {}).get("layers", []):
        return enc["by_role_layers"][role]["wire"]
    return enc["by_role"][role]

def work(struct, enc, routes, allow):
    if not struct["layers"]:
        raise SystemExit("\n".join(f"MISSING no kernel for graph operation {u}" for u in struct["unknown"]) + "\nrefused: nothing to describe")
    missing, scaled = [], []
    def note(lst, item):
        if item not in lst: lst.append(item)
    for u in struct["unknown"]:
        note(missing, "no kernel for graph operation " + u)
    T = CAT["tile_rows"]
    def tiles(role, name, out, cols, i, prefix):
        wire = encoding_for(enc, role, name, i)
        form = CAT["wire"][wire]
        padded = math.ceil(cols / form["col_group"]) * form["col_group"]
        if out % T:
            note(missing, f"{role}: {out} output rows is not a multiple of {T}")
        if padded != cols:
            note(missing, f"{role} {wire}: {cols} columns is not a multiple of {form['col_group']}" + (f" (padded to {padded})" if allow else ""))
        if padded not in form["kernel_cols"]:
            note(scaled, f"no kernel yet, scaled estimate: {role} {wire} {T} rows x {padded} columns")
        prof = CAT["tile"].get(f"{role}|{wire}") or CAT["tile"][f"{role}|{form['as']}"]
        if f"{role}|{wire}" not in CAT["tile"]:
            note(scaled, f"{role} {wire}: clocks taken from {form['as']}")
        if padded != prof["cols"]:
            note(scaled, f"{role} {wire}: clocks x {padded}/{prof['cols']} columns")
        n = math.ceil(out / T)
        size = T * padded * form["bytes"] // form["per"]
        return [dict(name=f"{prefix}.{k}", pool=f"{prefix}.{k}", bytes=size, kernel=f"{role}|{wire}",
                     cols=padded, pos=k, of=n) for k in range(n)]
    stages, uses, group = [], {}, {}
    prev = None
    for i, layer in enumerate(struct["layers"]):
        dense_op = f"{2*i} dense" if layer["top_k"] else f"{i} attention"
        blocks = []
        for role, name, out, cols in layer["attn"]:
            blocks += tiles(role, name, out, cols, i, f"{i}.{role}")
        for b in blocks: uses[b["pool"]] = 1.0
        stages.append(dict(op=dense_op, kind="attention_first" if i == 0 else "attention", phase="dense", blocks=blocks))
        if not layer["top_k"]:
            blocks = []
            for role, name, out, cols in layer["dense"]:
                blocks += tiles(role, name, out, cols, i, f"{i}.{role}")
            for b in blocks: uses[b["pool"]] = 1.0
            op = f"{i} feed-forward"
            stages.append(dict(op=op, kind="ffn", phase="expert", blocks=blocks))
            note(missing, "stage overhead of a dense feed-forward (only router + chosen experts were measured)")
            prev = op
            continue
        e_n, k = len(layer["experts"]), layer["top_k"]
        if f"{e_n}x{struct['width']}" != CAT["router_measured_at"]:
            note(scaled, f"no kernel yet, scaled estimate: router {e_n} experts x {struct['width']}, kernel only at {CAT['router_measured_at']}")
        stages.append(dict(op=f"{2*i} dense router", kind="router", phase="dense", blocks=[]))
        stages.append(dict(op=f"{2*i} dense route-ready", kind="route_ready", phase="expert", blocks=[]))
        chosen = routes["layers"][i]["experts"]
        if len(chosen) != k:
            raise ValueError(f"route file gives {len(chosen)} experts, graph chooses {k}")
        op = f"{2*i+1} experts {i}"
        blocks = []
        for rank, e in enumerate(chosen):
            mine = []
            for role, name, out, cols in layer["experts"][e]:
                mine += tiles(role, name, out, cols, i, f"{i}.e{e}.{role}")
            for j, b in enumerate(mine):
                b["joins"] = j > 0
                when = routes["layers"][i]["release"][rank]
                if when == "route": b["known_after"] = f"{2*i} dense route-ready"
                elif when == "previous": b["known_after"] = prev or f"{2*i} dense route-ready"
                else: b["known_after"] = when            # "input": the catalogue says when
            blocks += mine
        for e, parts in layer["experts"].items():
            for role, name, out, cols in parts:
                for b in tiles(role, name, out, cols, i, f"{i}.e{e}.{role}"):
                    uses[b["pool"]] = routes["uses"].get(f"{i}.{e}", 0.0)
                    group[b["pool"]] = f"{i}.{e}"                 # blocks read together
        stages.append(dict(op=op, kind="experts", phase="expert", route_layer=op, blocks=blocks))
        prev = op
    stages.append(dict(op=f"{2*len(struct['layers'])} output prior norms", kind="final_norm", phase="dense", blocks=[]))
    stages.append(dict(op="recorded output", kind="output", phase="head", blocks=[], program="output"))
    head = CAT["head"]
    if struct["vocab"] != head["vocab"] or struct["width"] != head["width"]:
        note(scaled, f"no kernel yet, scaled estimate: output head vocabulary {struct['vocab']} x width {struct['width']}, measured at {head['vocab']} x {head['width']}")
    if not struct["tied"]:
        note(missing, "untied output matrix")
    sizes = {b["pool"]: b["bytes"] for s in stages for b in s["blocks"]}
    for i, layer in enumerate(struct["layers"]):          # unchosen experts are stored too
        for e, parts in layer["experts"].items():
            for role, name, out, cols in parts:
                for b in tiles(role, name, out, cols, i, f"{i}.e{e}.{role}"):
                    sizes[b["pool"]] = b["bytes"]
    shape = dict(layers=len(struct["layers"]), width=struct["width"], vocab=struct["vocab"],
                 kv_width=[l["kv_width"] for l in struct["layers"]],
                 experts=max(len(l["experts"]) for l in struct["layers"]),
                 top_k=max(l["top_k"] for l in struct["layers"]))
    return dict(shape=shape, stages=stages, pool=[dict(name=n, bytes=z, uses=uses.get(n, 0.0), **({"group": group[n]} if n in group else {})) for n, z in sizes.items()],
                missing=missing, scaled=scaled)

def price(w, allow_missing=False):
    """Join a work description with the catalogue's clocks: the form plan.py reads today."""
    s = w["shape"]
    out, wr = [], s["width"] / CAT["head"]["width"]
    for st in w["stages"]:
        pre = dict(CAT["stage"][st["kind"] if st["kind"] != "ffn" else "experts"])
        if st["kind"] == "router":
            ratio = s["experts"] * s["width"] / CAT["router_product"]
        else:
            ratio = wr
        blocks = []
        for b in st["blocks"]:
            role, wire = b["kernel"].split("|")
            prof = CAT["tile"].get(b["kernel"]) or CAT["tile"][f"{role}|{CAT['wire'][wire]['as']}"]
            n, k, ref = b["of"], b["pos"], prof["tiles"]
            if k == 0: t = ref[0]
            elif k == n - 1: t = ref[-1]
            else:
                mid = ref[1:-1] or ref
                t = {f: sum(x[f] for x in mid) / len(mid) for f in mid[0]}
            f = b["cols"] / prof["cols"]
            row = {q: v for q, v in b.items() if q not in ("kernel", "cols", "pos", "of")}
            row.update(rsp=t["rsp"] * f, cpu=t["cpu"] * f, pi_class="weights")
            row["parallel_cpu_us"] = min(row["rsp"], t["parallel_cpu_us"] * f)
            if row.get("known_after") == "input":
                del row["known_after"]; row["known_at"] = CAT["input_ready_us"]
            blocks.append(row)
        new = dict(op=st["op"], phase=st["phase"], pre_cpu=pre["pre_cpu"] * ratio, pre_rsp=pre["pre_rsp"] * ratio, blocks=blocks, parallel_cpu_us=pre.get("parallel_cpu_us", 0.0) * ratio)
        if "route_layer" in st: new["route_layer"] = st["route_layer"]
        if st.get("program"):
            new["program"] = program(s)
        out.append(new)
    return out

def program(s):
    """The output head's job graph, measured once, with byte counts recomputed from width and vocabulary."""
    h = CAT["head"]
    rows = math.ceil((s["vocab"] - h["reserved_rows"]) / h["chunks"])
    ref_rows = math.ceil((h["vocab"] - h["reserved_rows"]) / h["chunks"])
    w = s["width"]
    chunk = -(-rows * w // h["chunk_divisor"] // 16) * 16
    exact, short = w * h["exact_row"][0] // h["exact_row"][1] + h["exact_row"][2], w * h["short_row"][0] // h["short_row"][1] + h["short_row"][2]
    jobs = []
    for job in h["jobs"]:
        j = dict(job)
        if j["resource"] == "RSP":
            j["work_us"] *= (w * s["vocab"]) / (h["width"] * h["vocab"])
        elif j["id"].startswith("preview"):
            j["bytes"] = chunk
        else:
            j["bytes"] = (exact if j["id"].startswith("exact") else short) * j["starts"]
        jobs.append(j)
    return jobs

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--allow-scaled"]
    allow = "--allow-scaled" in sys.argv
    graph, enc, routes, dest = args
    w = work(structure(json.load(open(graph))), json.load(open(enc)), json.load(open(routes)), allow)
    for m in w["missing"]: print("MISSING", m)
    for m in w["scaled"]: print("SCALED", m)
    if (w["missing"] or w["scaled"]) and not allow:
        sys.exit("refused: pass --allow-scaled to estimate (every scaled item is listed above)")
    json.dump(w, open(dest, "w"))
