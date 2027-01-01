"""The same three findings in plain Python on the ONNX graph, with no e-graph."""
import json
import sys

VIEWS = {"Reshape", "Cast", "Unsqueeze", "Identity"}
CODES = {"Q4_K": "q8 blocks", "Q6_K": "q8 blocks", "Q8_0": "q8 blocks", "Q5_0": "q8 blocks"}


def find(model):
    made = {o: n for n in model.graph.node for o in n.output}
    fixed = {i.name for i in model.graph.initializer}

    def source(name):    # Follow the values back through views: they do not change them.
        while name in made and made[name].op_type in VIEWS:
            name = made[name].input[0]
        return name

    def is_norm(name):    # x * rsqrt(mean(x^2) + eps) * gain, in either argument order.
        def op(value, kind):
            node = made.get(source(value))
            return node if node is not None and node.op_type == kind else None
        outer = op(name, "Mul")
        for inner in outer.input if outer else ():
            mul = op(inner, "Mul")
            for scale in mul.input if mul else ():
                root = op(scale, "Reciprocal") or op(scale, "Sqrt")
                while root is not None and root.op_type in ("Reciprocal", "Sqrt"):
                    inner_value = source(root.input[0])
                    root = made.get(inner_value)
                if root is not None and root.op_type == "Add" and any(op(v, "ReduceMean") for v in root.input):
                    return True
        return False

    codes = {}
    for node in model.graph.node:
        if node.op_type == "BlockMatMul":
            fmt = next(a.s.decode() for a in node.attribute if a.name == "fmt")
            codes.setdefault((source(node.input[0]), CODES[fmt]), []).append(node.name)
    position = {i.name for i in model.graph.input if "position" in i.name} | fixed
    for node in model.graph.node:    # ONNX nodes are in dependency order.
        if node.op_type == "Constant" or (node.input and all(i in position or i == "" for i in node.input)):
            position.update(node.output)
    trig = [n for n in model.graph.node if n.op_type in ("Cos", "Sin")]
    return {"codes": codes, "fused": [k for k in codes if is_norm(k[0])],
            "trig": len(trig), "trig position only": sum(n.output[0] in position for n in trig)}


def distinct_trig(models):
    """Sines and cosines left after equal computations of several layer graphs are counted once (value numbering)."""
    seen, found = {}, set()
    for model in models:
        number = {i.name: seen.setdefault(("input", i.name if "position" in i.name else id(i)), len(seen))
                  for i in model.graph.input}
        for t in model.graph.initializer:
            number[t.name] = seen.setdefault(("weight", t.SerializeToString()), len(seen))
        for n in model.graph.node:
            key = (n.op_type, tuple(a.SerializeToString() for a in n.attribute), tuple(number.get(i, i) for i in n.input))
            for slot, out in enumerate(n.output):
                number[out] = seen.setdefault((*key, slot), len(seen))
            if n.op_type in ("Cos", "Sin"):
                found.add(number[n.output[0]])
    return len(found)


if __name__ == "__main__":
    import onnx
    for path in sys.argv[1:]:
        r = find(onnx.load(path))
        print(path.split("/")[-1], json.dumps({"matrices": sum(map(len, r["codes"].values())), "coded inputs": len(r["codes"]),
              "codes with a fused-norm form": len(r["fused"]), "readers per code": sorted(map(len, r["codes"].values()), reverse=True)[:4],
              "sine and cosine": r["trig"], "of them position only": r["trig position only"]}))
