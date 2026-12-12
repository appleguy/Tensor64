"""Portable route semantics and optional checks on a concrete exported graph."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from trainer_core.l1.architecture import EXPERTS, TOP_K
from trainer_core.l1.interchange import PortableR1
from trainer_core.l1.model import reference_experts
from trainer_core.l1.onnx_contract import check_graph, read_bundle


def test_portable_engram_zeros_invalid_taps():
    rows = nn.Embedding(12, 4)
    ids = torch.tensor([[[0, 1], [3, 7], [2, 2]]])
    mask = torch.tensor([[[False, False], [True, False], [True, True]]])
    with torch.no_grad():
        rows.weight[1].fill_(float("nan"))
    raw = PortableR1.lookup(rows, ids, mask)
    assert raw.shape == (1, 3, 8)
    assert not raw[0, 0].any() and not raw[0, 1, 4:].any()
    torch.testing.assert_close(raw[0, 2, 4:], rows.weight[2])


@pytest.mark.parametrize("all_pad", [False, True])
def test_hot_pair_preserves_order_counts_and_padding(all_pad):
    gen = torch.Generator().manual_seed(93)
    def rand(*shape):
        return torch.randn(*shape, generator=gen)
    layer = SimpleNamespace(gate=rand(EXPERTS, 4, 8), up=rand(EXPERTS, 4, 8),
                            down=rand(EXPERTS, 8, 4))
    segment = torch.tensor([[2, 2, -1], [3, -1, -1]])
    if all_pad:
        segment.fill_(-1)
    n = segment.numel()
    u1, u2 = rand(n, 8), rand(n, 8)
    ids = PortableR1.select(torch.ones(n, EXPERTS))
    mix = torch.tensor([.75, .25]).expand(n, TOP_K)
    actual, loads, pairs = PortableR1.route(layer, u1, u2, ids, mix, segment)
    expected = reference_experts(u1.repeat_interleave(2, 0), u2.repeat_interleave(2, 0),
                                 ids.flatten(), layer.gate, layer.up, layer.down)
    torch.testing.assert_close(actual, (expected.reshape(n, 2, 8)*mix.unsqueeze(-1)).sum(1))
    assert torch.all(pairs[segment < 0] == -1)
    assert torch.all(pairs[segment >= 0] == torch.tensor([0, 1]))
    assert loads.tolist() == [int((segment >= 0).sum())] * TOP_K + [0] * (EXPERTS-TOP_K)


@pytest.fixture(scope="module")
def bundle():
    if "T64_L1_ONNX" not in os.environ:
        pytest.skip("set T64_L1_ONNX for serialized graph checks")
    onnx = pytest.importorskip("onnx")
    root = Path(os.environ["T64_L1_ONNX"])
    sha = json.loads((root / "manifest.json").read_text())["checkpoint_sha256"]
    return root, sha, onnx.load(root / "r1.onnx", load_external_data=False)


def test_read_graph_and_reject_wrong_parent(bundle):
    root, sha, graph = bundle
    assert read_bundle(root, checkpoint_sha256=sha) == check_graph(graph, sha)
    with pytest.raises(ValueError, match="parent digest"):
        read_bundle(root, checkpoint_sha256="0"*64)


@pytest.mark.parametrize("case", ["alias", "reread", "foreign_op", "argmin", "untie"])
def test_reject_graph_drift_even_with_unchanged_metadata(bundle, case):
    from copy import deepcopy
    _, sha, original = bundle
    graph = deepcopy(original)
    reads = [x for x in graph.graph.node if x.op_type == "Attention"]
    if case == "alias":
        reads[8].input[1] = reads[2].input[1]
    elif case == "reread":
        reads[13].input[2] = reads[6].input[2]
    elif case == "foreign_op":
        reads[-1].domain = "unregistered"
    elif case == "argmin":
        op = next(x for x in graph.graph.node if x.op_type == "TopK")
        next(a for a in op.attribute if a.name == "largest").i = 0
    else:
        op = next(x for x in graph.graph.node if "model.embedding.weight" in x.input)
        op.input[list(op.input).index("model.embedding.weight")] = "untied"
    with pytest.raises(ValueError, match="R1 ONNX contract"):
        check_graph(graph, sha)


def test_ort_against_eager_held_out_row(bundle, monkeypatch):
    if not all(os.environ.get(k) for k in ("T64_L1_STATE", "T64_L1_TUNE")):
        pytest.skip("set T64_L1_STATE and T64_L1_TUNE for the cross-runtime test")
    import numpy as np
    from trainer_core.l1 import model
    from trainer_core.l1.interchange import INPUTS, OUTPUTS, digest, load_model
    ort = pytest.importorskip("onnxruntime")
    root, sha, _ = bundle
    assert digest(os.environ["T64_L1_STATE"]) == sha
    net = load_model(os.environ["T64_L1_STATE"])
    row = np.load(os.environ["T64_L1_TUNE"], allow_pickle=False)[0]
    feed = dict(zip(INPUTS, row[[0, 2, 3], None, :].astype(np.int64)))
    live = feed["segment"] >= 0
    feed["segment"][:, -2:] = -1
    feed["pos"][:, -2:] = -1
    live[:, -2:] = False
    seen = []

    def trace(gate, up, expert, *args, **kwargs):
        pairs = np.full(live.shape + (TOP_K,), -1, dtype=np.int64)
        pairs[live] = expert.numpy().reshape(-1, TOP_K)
        seen.append(pairs)
        return reference_experts(gate, up, expert, *args, **kwargs)

    monkeypatch.setattr(model, "reference_experts", trace)
    with torch.inference_mode():
        logits, loads = net(*[torch.from_numpy(feed[k]) for k in INPUTS])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(root / "r1.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    out, counts, routed = session.run(list(OUTPUTS), feed)
    np.testing.assert_array_equal(routed, np.stack(seen))
    np.testing.assert_array_equal(counts, loads.numpy())
    np.testing.assert_allclose(logits.numpy(), out, atol=1e-4, rtol=0, equal_nan=False)
