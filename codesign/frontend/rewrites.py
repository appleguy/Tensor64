"""Three speedups as rules over the imported graph. The old and new forms stay in one e-graph class each.

1. code once: every matrix reads a coded form of its input; equal codes are one object.
2. position only: values that depend on the position and constants alone are computed once a position.
3. fused norm: "normalize, then code" may be one kernel.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from egglog import EGraph, Expr, String, StringLike, relation, rewrite, rule, ruleset, union, vars_

import frontend as f


class V(Expr):
    @classmethod
    def input(cls, name: StringLike) -> V: ...
    @classmethod
    def position(cls, name: StringLike) -> V: ...
    @classmethod
    def lit(cls, name: StringLike) -> V: ...
    @classmethod
    def op1(cls, op: StringLike, a: V) -> V: ...
    @classmethod
    def op2(cls, op: StringLike, a: V, b: V) -> V: ...
    @classmethod
    def matmul(cls, w: StringLike, code_as: StringLike, x: V) -> V: ...
    @classmethod
    def coded(cls, w: StringLike, code: V) -> V: ...
    @classmethod
    def code(cls, code_as: StringLike, x: V) -> V: ...
    @classmethod
    def rms(cls, x: V) -> V: ...
    @classmethod
    def norm(cls, x: V, gain: V) -> V: ...
    @classmethod
    def norm_code(cls, code_as: StringLike, x: V, gain: V) -> V: ...


posonly = relation("posonly", V)


@ruleset
def rules(a: V, b: V, x: V, g: V, w: String, c: String, o: String, e: String):
    yield rewrite(V.matmul(w, c, x)).to(V.coded(w, V.code(c, x)))
    # RMS norm, from its arithmetic; a second spelling of the product covers the other argument order.
    yield rewrite(V.op2("mul", x, V.op1("rsqrt", V.op2("add", V.op1("mean", V.op2("pow", x, a)), b)))).to(V.rms(x))
    yield rewrite(V.op2("mul", g, V.rms(x))).to(V.norm(x, g))
    yield rewrite(V.op2("mul", V.rms(x), g)).to(V.norm(x, g))
    yield rewrite(V.code(c, V.norm(x, g))).to(V.norm_code(c, x, g))
    yield rule(V.position(o)).then(posonly(V.position(o)))
    yield rule(V.lit(o)).then(posonly(V.lit(o)))
    yield rule(a == V.op1(o, b), posonly(b)).then(posonly(a))
    yield rule(a == V.op2(o, b, x), posonly(b), posonly(x)).then(posonly(a))


TRANSPARENT = ("view", "reshape", "unsqueeze", "to", "_assert_tensor_metadata")


def terms(program, prefix, table_code):
    """Every node of the exported graph as a term. Returns the terms of matrices and of sines and cosines."""
    spec = program.graph_signature
    names = {s.arg.name: s.target for s in spec.input_specs if s.target}
    value, matrices, angles = {}, [], []

    def term(arg):
        if hasattr(arg, "op"):
            return value[arg]
        return V.lit(repr(arg))

    for node in program.graph.nodes:
        if node.op == "placeholder":
            target = names.get(node.name)
            if node.name == "position_ids":
                value[node] = V.position(node.name)
            elif target and not target.startswith("block."):
                value[node] = V.lit(target)    # Held outside the layer: one object for all layers.
            else:
                value[node] = V.input(f"{prefix}.{target or node.name}")
            continue
        if node.op != "call_function":
            continue
        name = str(node.target).replace("aten.", "").replace(".default", "")
        if name == "t64.block_matmul":
            x, values, _, _, fmt, _ = node.args
            weight = f"{prefix}.{names[values.name].removesuffix('.values')}"
            value[node] = V.matmul(weight, table_code[fmt], term(x))
            matrices.append(weight)
            continue
        if name.split(".")[0] in TRANSPARENT:
            value[node] = term(node.args[0])
            continue
        tensors = [a for a in node.args if hasattr(a, "op")]
        for a in node.args:
            if isinstance(a, (list, tuple)):
                tensors += [y for y in a if hasattr(y, "op")]
        rest = [repr(a) for a in (*node.args, *sorted(node.kwargs.items())) if not hasattr(a, "op") and not (
            isinstance(a, (list, tuple)) and any(hasattr(y, "op") for y in a))]
        label = " ".join([name.split(".")[0] if name.split(".")[0] in ("add", "mul", "pow", "mean", "rsqrt", "cos", "sin") else name,
                          *([] if name.split(".")[0] in ("mean",) else rest)])
        if not tensors:
            value[node] = V.lit(f"{label}")
        elif len(tensors) == 1:
            scalar = [a for a in node.args if not hasattr(a, "op")]
            if label.split()[0] in ("add", "pow") and scalar:
                value[node] = V.op2(label.split()[0], term(tensors[0]), V.lit(repr(scalar[0])))
            else:
                value[node] = V.op1(label, term(tensors[0]))
        else:
            out = term(tensors[0])
            for other in tensors[1:]:
                out = V.op2(label, out, term(other))
            value[node] = out
        if name in ("cos", "sin"):
            angles.append((name, prefix, value[node]))
    outputs = [value[n] for n in program.graph.output_node().args[0] if n in value]
    return matrices, angles, outputs


def run(path, layers):
    spec, model = f.build(path)
    target = json.loads((f.HERE / "inputs/target.json").read_text())
    table_code = {enc: target["input_code"][wire] for enc, (wire, _, _) in target["formats"].items()}
    egraph, matrices, angles = EGraph(), [], []
    for layer in range(layers):
        m, a, outputs = terms(f.export_layer(model, layer), f"L{layer}", table_code)
        for i, out in enumerate(outputs):
            egraph.let(f"out{layer}_{i}", out)
        matrices += m
        angles += a
    egraph.run(rules * 12)
    return egraph, matrices, angles


def report(egraph, matrices, angles, out=None):
    graph = json.loads(egraph._serialize(n_inline_leaves=0).to_json())    # Private call: the public API extracts one form only.
    nodes = graph["nodes"]
    cls = {k: n["eclass"] for k, n in nodes.items()}
    members = defaultdict(list)
    for k, n in nodes.items():
        members[n["eclass"]].append(n)
    def kind(n):
        return n["op"].split(".")[-1]
    def text(k):
        return json.loads(nodes[k]["op"]) if nodes[k]["op"].startswith('"') else nodes[k]["op"]
    readers = defaultdict(set)
    for n in nodes.values():
        if kind(n) == "coded":
            readers[cls[n["children"][1]]].add(text(n["children"][0]))
    codes = []
    for c, users in readers.items():
        ways = sorted({kind(n) for n in members[c] if kind(n) in ("code", "norm_code")})
        codes.append({"format": next(text(n["children"][0]) for n in members[c] if kind(n) == "code"), "readers": sorted(users), "either": ways})
    trig = defaultdict(int)
    for c, group in members.items():
        for n in group:
            if kind(n) == "op1" and text(n["children"][0]) in ("cos", "sin"):
                trig[c] += 1
    once = sum(1 for name, _, term in angles if egraph.check_bool(posonly(term)))
    distinct = len({(name, c) for c, group in members.items() for n in group if kind(n) == "op1"
                    for name in [text(n["children"][0])] if name in ("cos", "sin")})
    if out:    # For the solver: one code job a class; where two ways are listed, it picks.
        Path(out).write_text(json.dumps({"codes": sorted(codes, key=lambda c: c["readers"])}, indent=1))
    both = sum({"matmul", "coded"} <= {kind(n) for n in group} for group in members.values())
    return {"matrices": len(matrices), "coded inputs": len(codes), "codes saved": len(matrices) - len(codes),
            "matrices keeping both forms": both,
            "codes with a fused-norm form": sum("norm_code" in c["either"] for c in codes),
            "readers per code": sorted((len(c["readers"]) for c in codes), reverse=True)[:6],
            "sine and cosine in layer graphs": len(angles), "of them position only": once,
            "distinct after merging": distinct}


if __name__ == "__main__":
    import time
    for path in sys.argv[1:]:
        t = time.time()
        egraph, matrices, angles = run(path, 2)
        print(Path(path).name, json.dumps(report(egraph, matrices, angles, f.HERE.parents[2] / f"../codes-{Path(path).stem}.json")), f"{time.time()-t:.1f}s")
