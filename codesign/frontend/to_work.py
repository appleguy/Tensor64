"""torch.export graph -> our work list. Reads only operators, shapes and the constants on the block operations."""
import json
import sys
from collections import Counter
from math import ceil, prod
from pathlib import Path

import frontend as f

CHECKS = {"aten._assert_tensor_metadata.default", "getitem"}


def op_name(node):
    return getattr(node.target, "__name__", None) if not str(node.target).startswith(("aten.", "t64.")) else str(node.target)


def shape(value):
    return list(value.meta["val"].shape)


def tiles(target, layer, role, choice, fmt, rows, columns):
    """Row groups, each its own card object: the smallest unit the planner may move."""
    wire, size, values = target["formats"][fmt]
    stem = f"{layer}.{role}" if choice < 0 else f"{layer}.e{choice}.{role}"
    for t, start in enumerate(range(0, rows, target["row_group"])):
        height = min(target["row_group"], rows - start)
        blocks = height * ceil(columns / values) if columns % values else height * columns // values
        yield {"name": f"{stem}.{t}", "pool": f"{stem}.{t}", "bytes": blocks * size, "kernel": f"{role}|{wire}"}


def work_list(program, layer, target):
    stages, choices, states, constants = {}, {}, [], {}
    def stage(kind):
        return stages.setdefault(kind, {"op": kind, "blocks": [], "cpu_ops": Counter()})
    take, here = None, "dense"
    for node in program.graph.nodes:
        if node.op != "call_function":
            continue
        name = str(node.target)
        if name == "t64.block_matmul.default":
            x, values, scales, role, fmt, choice = node.args
            rows, columns = shape(values)
            here = "dense" if choice < 0 else "experts"
            new = list(tiles(target, layer, role, choice, fmt, rows, columns))
            if choice >= 0:
                for b in new:
                    b.update(choice=[str(layer), choice], known_after=f"{layer} router")
            stage(here)["blocks"] += new
            continue
        if name == "t64.attend.default":
            q, k, v = (shape(a) for a in node.args[:3])
            states.append({"name": f"{layer}.history", "kind": "grows", "order": "prompt",
                           "bytes_per_position_16bit": 2 * (k[1] * k[3] + v[1] * v[3])})
            here = "dense"
        if name == "aten.linear.default":    # An unquantized matrix that feeds a run-time choice.
            users = {str(u.target) for n in node.users for u in [n, *n.users, *(x for m in n.users for x in m.users)]}
            if "aten.topk.default" in users:
                here = "router"
                stage(here)["weights_f32"] = prod(shape(node.args[1])) * 4
        if name == "aten.topk.default":
            take = node.args[1]
        short = name.replace("aten.", "").replace(".default", "")
        if short in ("_assert_tensor_metadata", "view", "reshape", "transpose.int", "unsqueeze", "slice.Tensor", "to.dtype",
                     "to.device") or "getitem" in name:
            continue
        stage("experts" if name.startswith("t64.when") else here)["cpu_ops"][short] += 1
    items = {b["choice"][1] for s in stages.values() for b in s["blocks"] if "choice" in b}
    if items:
        choices[str(layer)] = {"items": len(items), "take": take}
    out = [dict(s, op=f"{layer} {s['op']}", cpu_ops=dict(s["cpu_ops"])) for s in stages.values()]
    return {"stages": out, "choices": choices, "states": states,
            "pool": [{"name": b["pool"], "bytes": b["bytes"]} for s in out for b in s["blocks"]]}


def main(path, out, layers=(0,), positions=1):
    spec, model = f.build(path)
    target = json.loads((f.HERE / "inputs/target.json").read_text())
    merged = {"stages": [], "choices": {}, "states": [], "pool": []}
    for layer in layers:
        one = work_list(f.export_layer(model, layer, positions), layer, target)
        for key in ("stages", "states", "pool"):
            merged[key] += one[key]
        merged["choices"].update(one["choices"])
    Path(out).write_text(json.dumps(merged, indent=1))
    for s in merged["stages"]:
        print(s["op"], "blocks", len(s["blocks"]), "bytes", sum(b["bytes"] for b in s["blocks"]), "other ops", s["cpu_ops"])
    print("choices", merged["choices"], "states", merged["states"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], range(int(sys.argv[3]) if len(sys.argv) > 3 else 1))
