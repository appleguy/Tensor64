"""The same exported layer as ONNX, block operations kept as operators of our own domain `t64`."""
import sys

import onnx
import torch
from onnxscript import opset18

import frontend as f

T64 = __import__("onnxscript").values.Opset("t64", 1)


def declare(name, inputs, attributes):
    """ONNX needs a schema before it accepts an operator of a new domain."""
    S = onnx.defs.OpSchema
    kinds = {str: S.AttrType.STRING, int: S.AttrType.INT, float: S.AttrType.FLOAT}
    onnx.defs.register_schema(S(name, "t64", 1, inputs=[S.FormalParameter(i, "T") for i in inputs],
        outputs=[S.FormalParameter("y", "F")], type_constraints=[("T", ["tensor(float)", "tensor(int8)", "tensor(int64)"], ""),
        ("F", ["tensor(float)"], "")], attributes=[S.Attribute(k, kinds[v], "") for k, v in attributes.items()]))


declare("BlockMatMul", ["x", "values", "scales"], {"role": str, "fmt": str, "choice": int})
declare("Attend", ["q", "k", "v"], {"scaling": float})
declare("WhenChosen", ["y", "ids", "weights"], {"item": int})


def block_matmul(x, values, scales, role: str, fmt: str, choice: int):
    return T64.BlockMatMul(x, values, scales, role=role, fmt=fmt, choice=choice)


def attend(q, k, v, scaling: float):
    return T64.Attend(q, k, v, scaling=scaling)


def when_chosen(y, ids, weights, item: int):
    return T64.WhenChosen(y, ids, weights, item=item)


TABLE = {torch.ops.t64.block_matmul.default: block_matmul, torch.ops.t64.attend.default: attend,
         torch.ops.t64.when_chosen.default: when_chosen}


def export(path, layer, out):
    _, model = f.build(path)
    program = torch.onnx.export(f.export_layer(model, layer), custom_translation_table=TABLE, dynamo=True, verbose=False)
    program.save(out, external_data=False)
    return onnx.load(out)


if __name__ == "__main__":
    m = export(sys.argv[1], 0, sys.argv[2])
    from collections import Counter
    print(len(m.graph.node), dict(Counter(f"{n.domain}.{n.op_type}" for n in m.graph.node).most_common()))
