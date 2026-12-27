"""Shared loader, segmented forward, optimizer and checkpoint smoke for the native dense arms."""
import os
import subprocess
import sys

import pytest

from training.longrun import L1, PACKAGE


@pytest.mark.parametrize("arch", ["h1", "k1", "s1", "s2", "s3", "s4"])
def test_dense_arch(arch):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-B", __file__, arch, str(L1), "cpu"],
                   cwd=PACKAGE, check=True, env=env)


if __name__ == "__main__":
    import contextlib
    import math
    from pathlib import Path
    from types import ModuleType
    from unittest.mock import patch

    import numpy as np
    import torch
    from training.fit import execution_path, load_trainer

    arch, l1, device_name = sys.argv[1:]
    device = torch.device(device_name)
    torch.set_num_threads(1)
    torch.manual_seed(73)
    env = dict(T64_DENSE_ARCH=arch, T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh",
               T64_QK_NORM="1", T64_FUSED_ATTN="0", T64_ENGRAM_WIDTH="32",
               T64_ENGRAM_O3_BITS="16", T64_ENGRAM_O4_BITS="15", T64_OPT="muon")
    gqa = arch in ("s1", "s3", "s4")
    if gqa:
        env.update(T64_ENGRAM_WIDTH="64", T64_ENGRAM_O3_BITS="15", T64_ENGRAM_O4_BITS="14",
                   T64_CONTEXT="512", T64_TOPK="0")
    if arch == "s2":
        env.update(T64_ENGRAM_O3_BITS="15", T64_ENGRAM_O4_BITS="14", T64_EXPERTS="8",
                   T64_EXPERT_HIDDEN="384", T64_TOPK="2", T64_EXPERT_FORM="std", T64_TILE="256")

    class PrefixFixture(torch.nn.Module):
        # Only tests how the trainer passes segments to the mixer and reassembles the output.
        def __init__(self, hidden_size, **kwargs):
            super().__init__()
            self.projection = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, x, *, cu_seqlens, use_cache):
            assert x.shape[0] == 1 and not use_cache
            offsets = cu_seqlens.tolist()
            assert offsets[0] == 0 and offsets[-1] == x.size(1)
            spans = [x[:, start:end].cumsum(1) for start, end in zip(offsets, offsets[1:])]
            return self.projection(torch.cat(spans, dim=1)) * .01, None, None

    lib = load_trainer(Path(l1), env, cpu=device.type == "cpu")
    assert execution_path(lib, "keras")[0] == "native" and "train.py" in lib.pins
    fixture = ModuleType("fla.layers.gdn2")
    fixture.GatedDeltaNet2 = PrefixFixture
    override = (patch.dict(sys.modules, {"fla.layers.gdn2": fixture})
                if arch in ("h1", "s2") and device.type == "cpu" else contextlib.nullcontext())
    with override:
        net = lib.model.R1(gqa=True, grouped=True).to(device)
    assert not hasattr(net, "core") and ("route_ema" in net.state_dict()) == (arch == "s2")
    bank_shape = (294912, 64) if gqa else (294912, 32) if arch == "s2" else (458752, 32)
    assert net.engram.rows.weight.shape == bank_shape
    if arch == "h1":
        assert [i for i, block in enumerate(net.dense)
                if isinstance(block, lib.model.Dense)] == [3, 7, 11]
    elif arch == "k1":
        assert len(net.dense) == 6
        assert net.k1_pass_gate.shape == net.k1_pass_embed.shape == (3, 512)
    elif gqa:
        stored = 40 if arch == "s4" else 24
        assert len(net.dense) == len({id(block) for block in net.dense}) == stored
        order = (*range(4), *range(4, 20), *range(4, 20), *range(20, 24)) if arch == "s3" else tuple(range(stored))
        assert net.block_order == order
        assert net.attention_gain.shape == net.ffn_gain.shape == (len(order), 512)
        if arch != "s1":
            assert len(net.pass_vectors) == 2
            assert all(p.shape == (512,) and not p.count_nonzero() for p in net.pass_vectors)
        for i, block in enumerate(net.dense):
            assert block.attention.k.out_features == block.attention.v.out_features == 128
            for taps in block.attention.canon:
                assert torch.all(taps[0] == 1) and torch.count_nonzero(taps[1:]) == 0
            assert hasattr(block.attention, "value_gain") == (i > 0)
            if i:
                assert torch.count_nonzero(block.attention.value_gain) == 0
        extent = torch.arange(100, device=device)[None]
        local, *_ = lib.model.histories(torch.zeros_like(extent), extent, 96)
        assert local[0, 0, 96, 1] and not local[0, 0, 96, 0] and not local[0, 0, 96, 97]
        with torch.no_grad():
            net.dense[0].attention.canon[0][1:].fill_(.125)
            net.dense[1].attention.value_gain.fill_(.125)
    else:
        assert len(net.dense) == 20 and len({id(block) for block in net.dense}) == 20
        assert [i for i, b in enumerate(net.dense) if isinstance(b, lib.model.DeltaDense)] == [2, 7, 12, 17]
        assert [i for i, b in enumerate(net.dense) if isinstance(b.ffn, lib.model.ScaledMoE)] == [3, 4, 8, 9, 13, 14, 18, 19]
        assert net.dense[3].ffn.up.shape == (8, 384, 512)
        assert not hasattr(net.dense[3].attention, "canon") and not hasattr(net.dense[3].attention, "value_gain")

    tensor = lambda values: torch.tensor(values, device=device)
    ids = tensor([[1, 2, 3, 4, 5, 0], [6, 7, 8, 9, 0, 10]])
    seg = tensor([[0, 0, 0, 1, 1, -1], [1, 1, 1, 1, -1, 1]])
    pos = tensor([[0, 1, 2, 0, 1, 0], [0, 1, 2, 3, 0, 0]])
    indexes, offsets = lib.model.packed_segments(seg)
    assert indexes.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9, 11]
    assert offsets.tolist() == [0, 3, 5, 9, 10]
    pair, valid = lib.model.ngram_keys(ids, pos)
    assert pair.min() >= 0 and pair.max() < bank_shape[0] and not valid[0, 3].any()

    def forward(tokens, segments=seg, positions=pos):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return net(tokens, segments, positions)

    separate = ids[0:1, 3:5]
    with torch.no_grad():
        if gqa:
            visits, windows, lexical = [], [], []
            def observe(layer, args):
                visits.append(layer)
                windows.append(args[1][0])
                assert (args[3] is None) == (len(visits) == 1)
            handles = [block.attention.register_forward_pre_hook(observe) for block in net.dense]
            handles.append(net.engram.register_forward_pre_hook(lambda *_: lexical.append(len(visits))))
        logits, loads = forward(ids)
        if gqa:
            for handle in handles:
                handle.remove()
            assert visits == [net.dense[i].attention for i in order] and lexical == [2]
            assert windows[0] is not windows[3]
            assert all(w is windows[3 if (i + 1) % 4 == 0 else 0] for i, w in enumerate(windows))
        independently, _ = forward(separate, torch.zeros_like(separate), pos[0:1, 3:5])
        changed = ids.clone()
        changed[0, :3] = 12
        changed[1, 3] = 12
        alternate, _ = forward(changed)
    tol = .035 if device.type == "cuda" else 1e-4
    assert loads.shape == ((8, 8) if arch == "s2" else (0, 0))
    if arch == "s2":
        assert loads.sum(1).tolist() == [2 * len(indexes)] * 8
    torch.testing.assert_close(logits[0, 3:5], independently[0], rtol=tol, atol=tol)
    torch.testing.assert_close(logits[0, 3:5], alternate[0, 3:5], rtol=tol, atol=tol)
    torch.testing.assert_close(logits[1, :3], alternate[1, :3], rtol=tol, atol=tol)

    dense, sparse, params = lib.train.optimizers(net)
    assert len(params) == len({id(p) for p in params}) == len(list(net.parameters())) - 1
    if arch == "k1":
        for p in (net.k1_pass_gate, net.k1_pass_embed):
            assert any(any(q is p for q in g["params"]) and not g["weight_decay"]
                       for g in dense.adamw.param_groups)
    rows = np.stack([a.cpu().numpy() for a in (ids, ids.roll(-1, 1), seg, pos, seg.ge(0))], axis=1)
    stats = lib.distributed.ranked_step(net, dense, sparse, params, rows, 1, 1, device, 0, 1, lr=.0001)
    assert math.isfinite(stats["loss"])
    assert stats["routed_slots_by_site"] == ([2 * len(indexes)] * 8 if arch == "s2" else [])
    assert net.engram.rows.weight.grad.is_sparse
    gate = net.k1_pass_gate if arch == "k1" else net.dense[3].attention.gate_weight
    assert gate.grad.isfinite().all() and gate.grad.abs().sum() > 0
    if gqa:
        assert net.dense[0].attention.canon[0].grad[1:].abs().sum() > 0
        assert net.dense[1].attention.value_gain.grad.abs().sum() > 0
    if arch in ("s3", "s4"):
        for p in net.pass_vectors:
            assert p.grad.isfinite().all() and p.grad.abs().sum() > 0 and p.count_nonzero()
            assert any(any(q is p for q in g["params"]) and not g["weight_decay"]
                       for g in dense.adamw.param_groups)
        assert not torch.equal(*net.pass_vectors)
    if arch == "s2":
        assert net.route_offset.abs().sum() > 0
        assert net.dense[3].ffn.router.weight.grad.abs().sum() > 0
    with override:
        restored = lib.model.R1(gqa=True, grouped=True).to(device)
    restored.load_state_dict(net.state_dict(), strict=True)
    restored_dense, restored_sparse, _ = lib.train.optimizers(restored)
    restored_dense.load_state_dict(dense.state_dict())
    restored_sparse.load_state_dict(sparse.state_dict())
