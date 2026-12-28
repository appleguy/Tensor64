"""Six S5 mixer substitutions. CPU tests probe packing, --cuda exercises FLA."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from training.longrun import L1, PACKAGE


def test_s5_hybrid():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, "-B", __file__], check=True, env=env, cwd=PACKAGE)


def check(args):
    import torch
    from training.fit import load_trainer

    torch.set_num_threads(1)
    use_cuda = args.cuda
    env = dict(T64_DENSE_ARCH="s1", T64_CONTEXT="512", T64_TOPK="0", T64_VOCAB_SIZE="4100",
               T64_S1_REFINEMENT="s5-gdn2", T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh",
               T64_QK_NORM="1", T64_FUSED_ATTN="0", T64_ENGRAM_WIDTH="32",
               T64_ENGRAM_O3_BITS="15", T64_ENGRAM_O4_BITS="14", T64_OPT="muon",
               T64_FLEX_ATTN="1" if use_cuda else "0", T64_MUON_FAST="1" if use_cuda else "0")
    lib = load_trainer(args.l1, env, cpu=not use_cuda)
    model = lib.model
    sites = (2, 6, 10, 14, 18, 22)

    if not (use_cuda or args.construct):
        class PackedProbe(torch.nn.Module):
            """Make a wrong reset observable without a CUDA dependency."""
            def __init__(self, **settings):
                super().__init__()
                assert settings == dict(hidden_size=512, head_dim=64, num_heads=8, expand_v=1.0,
                                        mode="chunk", conv_size=4, layer_idx=settings["layer_idx"])
                self.layer_idx = settings["layer_idx"]
                self.o_proj = torch.nn.Linear(512, 512, bias=False)

            def forward(self, x, *, cu_seqlens, use_cache):
                assert not use_cache and cu_seqlens.tolist() == [0, 40, 119, 151, 200]
                parts = x.split(cu_seqlens.diff().tolist(), dim=1)
                return self.o_proj(torch.cat([p.cumsum(1) for p in parts], dim=1) / 16), None, None
        sys.modules["fla.layers.gdn2"] = SimpleNamespace(GatedDeltaNet2=PackedProbe)

    torch.manual_seed(73)
    net = model.R1(gqa=True, grouped=True)
    model.S1_REFINEMENT = "s5-lex32"
    torch.manual_seed(73)
    control = model.R1(gqa=True, grouped=True)
    model.S1_REFINEMENT = "s5-gdn2"
    assert net.block_order == control.block_order == tuple(range(24))
    assert tuple(i for i, b in enumerate(net.dense) if isinstance(b, model.DeltaDense)) == sites
    assert all(net.dense[i].mixer.layer_idx == i for i in sites)
    a, b = net.state_dict(), control.state_dict()
    assert {k for k in a if ".mixer." not in k} == {
        k for k in b if not any(k.startswith(f"dense.{s}.attention.") for s in sites)}
    assert all(torch.equal(v, b[k]) for k, v in a.items() if ".mixer." not in k)
    print("parameter counts", sum(p.numel() for p in control.parameters()),
          sum(p.numel() for p in net.parameters()), "sites", sites, flush=True)
    del a, b, control
    if args.construct:
        return
    device = torch.device("cuda" if use_cuda else "cpu")
    net.to(device)
    optimizer, _, params = lib.train.optimizers(net)
    assert {id(p) for p in params} == {id(p) for p in net.parameters() if p is not net.engram.rows.weight}
    ids = torch.randint(3, 4100, (2, 128), device=device)
    seg = torch.full_like(ids, -1)
    pos = torch.zeros_like(ids)
    for row, number, start, size in [(0, 0, 0, 40), (0, 1, 41, 79), (1, 0, 0, 32), (1, 1, 32, 49)]:
        seg[row, start:start + size] = number
        pos[row, start:start + size] = torch.arange(size, device=device)
    ids[seg < 0] = 0
    changed = ids.clone()
    changed[seg == 0] = 4099 - changed[seg == 0] + 3
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        logits = net(ids, seg, pos)[0]
        with torch.no_grad():
            altered = net(changed, seg, pos)[0]
        assert not logits[seg == 0].equal(altered[seg == 0])
        torch.testing.assert_close(logits[seg == 1], altered[seg == 1], rtol=2e-5, atol=2e-5)
        loss = torch.nn.functional.cross_entropy(logits[seg == 1], ids[seg == 1])
    loss.backward()
    probes = [net.dense[i].mixer.o_proj.weight for i in sites]
    assert all(p.grad.isfinite().all() and p.grad.any() for p in probes)
    assert all(b.ffn.down.weight.grad.isfinite().all() and b.ffn.down.weight.grad.any() for b in net.dense)
    before = [p.detach().clone() for p in probes]
    for group in optimizer.param_groups:
        group["lr"] = .0016 / 256
    optimizer.step()
    assert all(p.isfinite().all() and not p.equal(prev) for p, prev in zip(probes, before))
    print("packed document isolation and update passed", "FLA CUDA" if use_cuda else "CPU packing probe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", action="store_true")
    mode.add_argument("--construct", action="store_true", help="Instantiate real FLA without inference")
    parser.add_argument("--l1", type=Path, default=L1)
    check(parser.parse_args())
