"""One rule per operator kind: what it reads, its work per position, the state it keeps, and what may run together.

describe(graph) visits a Keras or ONNX graph in order and applies the rules. Nothing here knows a model's name or size,
and nothing here is a time. Design: work/general-model/OPERATOR-RULES.md

A record has:  name, kind, node
  matrices     [(weight name, rows, columns)], each read whole for every position
  kernel       what the library is asked for, without number format or position count; None when it is part of a neighbour
  work         multiplies or values handled for each position
  order        "any": prompt positions may run together in any order; "prompt": results follow prompt order
  parts        pieces that never touch each other, so each may run over all positions before the next one starts
  state        None, or dict(name, kind "grows" | "fixed", values, start, reset, parts, kept)
               grows: `values` are added for every position; fixed: `values` in all, rewritten in place
"""
from math import prod

RULES, SILENT = {}, {"InputLayer", "Input", "Initializer"}


def rule(*ops):
    def keep(function):
        RULES.update(dict.fromkeys(ops, function))
        return function
    return keep


class Node:
    """The same view of a Keras layer call and an ONNX node."""
    def __init__(self, g, node):
        data = g.nodes[node]
        self.g, self.node, self.op = g, node, data["op"]
        self.name = data.get("layer") or data.get("name") or node
        self.conf = g.graph["layers"][data["layer"]] if "layer" in data else data.get("attrs", {})
        edges = sorted(g.in_edges(node, data=True), key=lambda e: str(e[2]["slot"]))
        self.inputs = [e[2]["shape"] for e in edges if g.nodes[e[0]]["op"] != "Initializer"]
        self.weights = [(e[2].get("tensor"), e[2]["shape"]) for e in edges if g.nodes[e[0]]["op"] == "Initializer"]
        self.width = next((s[-1] for s in self.inputs if s and isinstance(s[-1], int)), None)
        self.call = data.get("kwargs", {})


def record(n, kind, kernel, work, matrices=(), order="any", parts=1, state=None, name=None, **more):
    return dict(name=name or n.name, node=n.node, kind=kind, kernel=kernel, work=work, matrices=list(matrices),
                order=order, parts=parts, state=state, **more)


def kept(name, kind, values, parts=1):
    """State starts at zero and a new chat resets it; after a prompt only the last position's state is needed again."""
    return dict(name=name, kind=kind, values=values, start=0, reset="new chat", parts=parts,
                kept="every position" if kind == "grows" else "last position")


def matrix(n, name, rows, columns):
    return record(n, "matrix", f"matrix {rows}x{columns}", rows * columns, [(name, rows, columns)], name=name)


@rule("Dense", "Gemm")
def _(n):
    name, (rows, columns) = n.weights[0] if n.weights else (n.name, (n.conf["units"], n.width))
    return [dict(matrix(n, name, rows, columns), activation=n.conf.get("activation"))]


@rule("ReversibleEmbedding", "Gather")
def _(n):
    rows, width = n.weights[0][1] if n.weights else (n.conf["input_dim"], n.conf["output_dim"])
    name = n.weights[0][0] if n.weights else n.name
    if n.call.get("reverse"):    # The same weight as the input table, read whole.
        return [dict(matrix(n, name, rows, width), kind="output scan", kernel=f"word scan {rows}x{width}", tied=n.conf["tie_weights"])]
    return [record(n, "table row", f"table row {width}", width, table=(name, rows, width))]


@rule("GroupedQueryAttention")
def _(n):
    c = n.conf
    heads, pairs, size = c["num_query_heads"], c["num_key_value_heads"], c["head_dim"]
    q, kv, w = heads * size, pairs * size, n.width
    return [*(matrix(n, f"{n.name}.{part}", *shape) for part, shape in
              (("q", (q, w)), ("k", (kv, w)), ("v", (kv, w)))), attention(n, heads, pairs, size),
            matrix(n, f"{n.name}.o", w, q)]


def attention(n, heads, pairs, size):
    return record(n, "attention", f"attention {heads} heads, {pairs} history heads, {size} wide", 2 * heads * size, parts=pairs,
                  state=kept(n.name + ".history", "grows", 2 * pairs * size, pairs), work_grows="history length")


@rule("GroupedCausalAttention")
def _(n):
    return [attention(n, n.conf["heads"], n.conf["kv_heads"], n.conf["head_dim"])]


@rule("ShortCausalConvSiLU", "CausalProjection", "CausalLexicalFilter")
def _(n):    # Earlier raw inputs are at hand, so prompt positions run together; only the last rows are saved.
    taps, width = n.conf["taps"], n.width
    return [record(n, "short convolution", f"short convolution {width}, {taps} taps", taps * width, parts=width,
                   state=kept(n.name + ".ring", "fixed", (taps - 1) * width, width))]


@rule("GDN2RecurrentStep")
def _(n):    # Value columns are independent within a head too: gdn2_tick.fixed_update works in groups of 8.
    heads, size = n.conf["heads"], n.conf["head_dim"]
    parts = heads * size // 8
    return [record(n, "recurrent step", f"gdn2 step {heads}x{size}", 4 * heads * size * size, order="prompt", parts=parts,
                   state=kept(n.name + ".matrix", "fixed", heads * size * size, parts))]


@rule("ExpertMix")
def _(n):
    return [record(n, "expert choice", f"top {n.conf['top_k']} of {len(n.inputs) - 1}", len(n.inputs) - 1, top_k=n.conf["top_k"])]


@rule("RMSNormalization", "RMSNorm", "GatedOutputRMSNorm")
def _(n):
    gate = ", gated by head" if n.op == "GatedOutputRMSNorm" else ""
    return [record(n, "norm", f"norm {n.width}{gate}", n.width)]


@rule("Add", "Multiply", "SwiGLU")
def _(n):
    name = {"Add": "add", "Multiply": "multiply", "SwiGLU": "silu and multiply"}[n.op]
    return [record(n, name, f"{name} {n.width}", n.width)]


@rule("Slice", "Split", "Reshape")
def _(n):    # A view: the kernel that reads the values is told where they start.
    return []


@rule("QKNormRoPE", "HeadGate", "SigmoidGate", "ReusedValue", "LexicalGatedResidual")
def _(n):
    name = {"QKNormRoPE": "norm and rotate", "HeadGate": "gate by head", "SigmoidGate": "sigmoid gate",
            "ReusedValue": "add first value", "LexicalGatedResidual": "gated table residual"}[n.op]
    return [record(n, name, f"{name} {n.width}", n.width)]


@rule("HashedLexicalRows")
def _(n):
    (name, (rows, width)), banks = n.weights[0], n.conf["banks"]
    return [record(n, "table row", f"{banks} table rows {width}", banks * width, table=(name, rows, width), rows=banks)]


@rule("KVAppend", "ShortConvAppend", "CanonAppend", "LexicalAppend")
def _(n):    # The store of a state whose reader already declares it.
    return [record(n, "save state", None, sum(s[-1] for s in n.inputs[1:] if s and isinstance(s[-1], int)))]


def describe(g):
    """Records in graph order, and the operators nobody has described, by name."""
    import networkx as nx
    records, unknown = [], []
    for node in nx.lexicographical_topological_sort(g):
        op = g.nodes[node]["op"]
        if op in RULES:
            records += RULES[op](Node(g, node))
        elif op not in SILENT:
            unknown.append(f"{op} ({Node(g, node).name})")
    return records, unknown


def states(records, positions, bytes_=2):
    """Bytes of every kept state after `positions`, at `bytes_` a value."""
    return {s["name"]: s["values"] * bytes_ * (positions if s["kind"] == "grows" else 1)
            for s in (r["state"] for r in records) if s}


def weights(records):
    """Every stored weight once, however many operators read it: name -> values."""
    found = {}
    for r in records:
        for name, *shape in (*r["matrices"], *([r["table"]] if "table" in r else [])):
            found[name] = prod(shape)
    return found
