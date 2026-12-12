"""Check the pinned R1 export and extract its execution contract without torch.

A check of the specific emitter, not a general ONNX interpreter. The runtime
conformance test validates numerical behavior separately. No model code is
needed to price the program in Tick.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .architecture import (CONTEXT, EXPERTS, HEAD, KV_HEADS, Q_HEADS, SITES,
                           TOP_K, VOCAB, R1Architecture)

OPSET = 23
INPUTS = ("ids", "segment", "pos")
OUTPUTS = ("logits", "loads", "pairs")
GRAPH = "r1.onnx"
DATA = GRAPH + ".data"


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _require(ok, detail):
    if not ok:
        raise ValueError("R1 ONNX contract: " + detail)


def check_graph(proto, source_hash):
    """Decode the closed R1 document and verify its concrete ONNX lowering."""
    import onnx
    graph = proto.graph
    _require([(x.domain, x.version) for x in proto.opset_import] == [("", OPSET)]
             and not proto.functions and all(n.domain == "" for n in graph.node), "operator set")
    fields = {x.key: x.value for x in proto.metadata_props}
    _require(len(fields) == len(proto.metadata_props), "duplicate metadata")
    document = json.loads(fields.get("tensor64.architecture", "{}"))
    spec = R1Architecture.from_document(document)
    _require(fields.get("tensor64.architecture_sha256") == spec.digest, "program identity")
    _require(re.fullmatch(r"[0-9a-f]{64}", source_hash or "") and
             fields.get("tensor64.checkpoint_sha256") == source_hash, "checkpoint identity")

    def types(values):
        return {x.name: (x.type.tensor_type.elem_type,
                         tuple(d.dim_value for d in x.type.tensor_type.shape.dim)) for x in values}

    f32, i64, boolean = onnx.TensorProto.FLOAT, onnx.TensorProto.INT64, onnx.TensorProto.BOOL
    _require(types(graph.input) == {name: (i64, (1, CONTEXT)) for name in INPUTS}, "inputs")
    _require(types(graph.output) == dict(logits=(f32, (1, CONTEXT, VOCAB)),
             loads=(i64, (SITES, EXPERTS)), pairs=(i64, (SITES, 1, CONTEXT, TOP_K))), "outputs")
    info = types(graph.value_info)
    reads = [n for n in graph.node if n.op_type == "Attention"]
    _require(len(reads) == spec.reads, "read count")
    used, mask, idx = [set() for _ in range(3)], set(), 0
    for visit in spec.visits:
        for subread in range(visit.reads):
            op = reads[idx]
            idx += 1
            _require(len(op.input) == 4, "expected explicit GQA mask")
            q, k, v, m = op.input
            mask.add(m)
            _require(info.get(m) == (boolean, (1, 1, CONTEXT, CONTEXT)), "mask shape")
            for tensor, heads in ((q, Q_HEADS), (k, KV_HEADS), (v, KV_HEADS)):
                _require(info.get(tensor) == (f32, (1, heads, CONTEXT, HEAD)), "GQA shape")
            _require(q not in used[0], "query reused at " + visit.tag)
            used[0].add(q)
            if not subread:
                _require(k not in used[1] and v not in used[2], "history alias at " + visit.tag)
                used[1].add(k)
                used[2].add(v)
                first = (k, v)
            else:
                _require(first == (k, v), "wrong reread at " + visit.tag)
    _require(len(mask) == 1, "multiple mask sources")
    route = [n for n in graph.node if n.op_type == "TopK"]
    _require(len(route) == SITES, "route count")
    for op in route:
        attrs = {a.name:a.i for a in op.attribute}
        _require(attrs.get("largest", 1) == attrs.get("sorted", 1) == 1 and
                 attrs.get("axis", -1) in (-1, 1), "route order")
        _require(info.get(op.output[1]) == (i64, (CONTEXT, TOP_K)), "selected shape")

    uses = Counter(x for node in graph.node for x in node.input)
    initial = {i.name for i in graph.initializer}

    def check_weight(suffix, n):
        name = "model." + suffix
        _require(name in initial and uses[name] == n, "weight sharing " + suffix)

    check_weight("embedding.weight", 2)
    check_weight("engram.rows.weight", 1)
    for letter in {v.weight for v in spec.visits}:
        instances = [v for v in spec.visits if v.weight == letter]
        for projection in "qkvo":
            uses_here = len(instances) if projection in "kv" else sum(v.reads for v in instances)
            check_weight(f"{letter}.attention.{projection}.weight", uses_here)
        if instances[0].route_site is not None:
            check_weight(f"{letter}.router.weight", len(instances))
            for name in ("gate", "up", "down"):
                check_weight(f"{letter}.{name}", len(instances))
    for name in ("gate", "up", "down"):
        check_weight(f"wide.{name}.weight", 2 * len(spec.core))
    return spec


def read_bundle(root, *, checkpoint_sha256):
    """Bind a locally generated FP graph to the expected parent and asset digests."""
    import onnx

    root = Path(root)
    receipt = json.loads((root / "manifest.json").read_text())
    _require(receipt["checkpoint_sha256"] == checkpoint_sha256, "parent digest")
    _require(set(receipt["files"]) == {GRAPH, DATA}, "bundle inventory")
    for name, record in receipt["files"].items():
        path = root / name
        _require(path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
                 "file digest " + name)
    proto = onnx.load(root / GRAPH, load_external_data=False)
    for tensor in proto.graph.initializer:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            meta = {entry.key: entry.value for entry in tensor.external_data}
            _require(meta.get("location") == DATA and
                     0 <= int(meta["offset"]) < int(meta["offset"]) + int(meta["length"])
                     <= receipt["files"][DATA]["bytes"], "weight range")
    spec = check_graph(proto, checkpoint_sha256)
    _require(receipt["architecture_sha256"] == spec.digest, "receipt identity")
    return spec
