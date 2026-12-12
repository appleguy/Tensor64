"""Portable FP32 R1 graph, generated from the trainer's forward.

The graph is for interchange and conformance. It accepts one packed row,
exports the 15 ordered pairs for every position (padding = -1), and keeps
the data-dependent gathers out of the optimizer and backward graph.
Training and physical integer execution have dedicated lowerings.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .architecture import CONTEXT, EXPERTS, TOP_K, R1Architecture, canonical
from .model import R1
from .onnx_contract import GRAPH, OPSET, INPUTS, OUTPUTS, check_graph, digest


class PortableR1(nn.Module):
    """Suppress training-only sparsity mechanics while retaining the same model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @staticmethod
    def lookup(rows, keys, present):
        # A zero embedding is required BEFORE the delay taps as well as after.
        return rows(keys).masked_fill(~present.unsqueeze(-1), 0).flatten(-2)

    @staticmethod
    def select(ranked):
        # ONNX TopK explicitly breaks equal scores by lower index. PyTorch
        # topk does not promise this, so use stable sort outside export.
        if torch.onnx.is_in_onnx_export():
            return torch.topk(ranked, TOP_K, dim=-1, largest=True, sorted=True).indices
        return ranked.argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]

    @staticmethod
    def route(core, u1, u2, expert, mix, segment):
        def project(weight, inputs):
            return torch.matmul(weight[expert], inputs.unsqueeze(-1)).squeeze(-1)

        g = project(core.gate, u1.unsqueeze(1))
        u = project(core.up, u2.unsqueeze(1))
        outputs = project(core.down, F.silu(g) * u)
        change = (outputs * mix.unsqueeze(-1)).sum(1)
        pairs = expert.masked_fill((segment < 0).reshape(-1, 1), -1)
        counts = (pairs.flatten()[:, None] == torch.arange(EXPERTS, device=u1.device)).sum(0)
        return change, counts, pairs.reshape(*segment.shape, TOP_K)

    def forward(self, ids, segment, pos):
        return self.model._run(ids, segment, pos, lowering=self)


def load_model(path):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    spec = R1Architecture(state["identity"]["refinement"])
    spec.check_identity(state["identity"], allow_legacy=True)
    with torch.device("meta"):
        model = R1(spec.refinement, gqa=True)
    model.load_state_dict(state["model"], strict=True, assign=True)
    return model.eval()


def sample():
    pos = torch.arange(CONTEXT, dtype=torch.int64).unsqueeze(0)
    return pos.clone(), torch.zeros_like(pos), pos


def write_graph(model, destination, source_hash):
    """Create a fresh bundle. A checked manifest is written last."""
    import onnx

    if model.training or not model.gqa or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("R1 interchange requires eval-mode FP32 and native grouped-query attention")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    graph = root / GRAPH
    portable, spec = PortableR1(model).eval(), model.program
    program = torch.onnx.export(
        portable, sample(), dynamo=True, opset_version=OPSET,
        # Preserve public weight IDs, their consumers, and the exact KV bindings.
        input_names=INPUTS, output_names=OUTPUTS, external_data=True, optimize=False,
    )
    metadata = program.model.metadata_props
    metadata["tensor64.architecture"] = canonical(spec.document()).decode()
    metadata["tensor64.architecture_sha256"] = spec.digest
    metadata["tensor64.checkpoint_sha256"] = source_hash
    program.save(graph, external_data=True)
    onnx.checker.check_model(str(graph), full_check=True)
    proto = onnx.load(graph, load_external_data=False)
    check_graph(proto, source_hash)
    files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
             for p in sorted(root.iterdir()) if p.is_file()}
    receipt = dict(checkpoint_sha256=source_hash, architecture_sha256=spec.digest,
                   torch=str(torch.__version__), onnx=onnx.__version__,
                   opset=OPSET, nodes=len(proto.graph.node), files=files)
    (root / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    options = parser.parse_args()
    actual = digest(options.checkpoint)
    if actual != options.sha256:
        raise SystemExit("wrong checkpoint digest")
    print(json.dumps(write_graph(load_model(options.checkpoint), options.output, actual)))
