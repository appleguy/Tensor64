"""Run each real S1 configuration in a fresh CPU process on invented tokens."""
import os
import subprocess
import sys
from types import SimpleNamespace

from n1data.matched import VOCABS
from training.longrun import L1, PACKAGE


def test_matched_s1_initialization_and_loss():
    digests = []
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")]))
    for key in VOCABS:
        runs = {}
        for refinement in ("", "lexical-v13", "block-attnres"):
            out = subprocess.check_output([sys.executable, "-B", __file__, key, refinement],
                                          env=env, cwd=PACKAGE, text=True)
            body, runs[refinement] = out.splitlines()[-1].split()
            digests.append(body)
        assert runs["lexical-v13"] == runs[""] != runs["block-attnres"]
    assert len(set(digests)) == 1 and len(digests[0]) == 64


def test_compact_klm_matched_draws():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")]))
    runs = {}
    for variant in ("", "s5-lex32", "s6-deep32", "s5-kv4", "s5-channel"):
        out = subprocess.check_output([sys.executable, "-B", __file__, "klm4k", variant, "compact"],
                                      env=env, cwd=PACKAGE, text=True)
        runs[variant] = out.splitlines()[-1].split()
    # S5 keeps all body weights. S6 keeps the common 24 attention blocks,
    # the first 1,152 SwiGLU channels, and the same reduced lexical rows.
    assert runs[""][0] == runs["s5-lex32"][0]
    assert len({runs[v][1] for v in ("", "s5-lex32", "s6-deep32")}) == 1
    assert len({runs[v][2] for v in ("", "s5-lex32", "s6-deep32")}) == 3
    for variant in ("s5-kv4", "s5-channel"):
        assert runs["s5-lex32"][3] == runs[variant][3]


if __name__ == "__main__":
    import torch
    from training.fit import load_trainer
    from training.module import state_digest

    v, refinement = VOCABS[sys.argv[1]], sys.argv[2] if len(sys.argv) > 2 else ""
    env = dict(T64_DENSE_ARCH="s1", T64_CONTEXT="512", T64_TOPK="0", T64_VOCAB_SIZE=str(v.size),
               T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh", T64_QK_NORM="1", T64_FUSED_ATTN="0",
               T64_ENGRAM_WIDTH="64", T64_ENGRAM_O3_BITS="15", T64_ENGRAM_O4_BITS="14", T64_OPT="muon")
    torch.set_num_threads(1)
    if refinement:
        env["T64_S1_REFINEMENT"] = refinement
    if refinement.startswith(("s5-", "s6-")):
        env["T64_ENGRAM_WIDTH"] = "32"
    lib = load_trainer(L1, env, cpu=True)
    torch.manual_seed(73)
    net = lib.model.R1(gqa=True, grouped=True)
    assert net.embedding.num_embeddings == (v.size + 63) // 64 * 64
    ids = torch.tensor([[18, 2057, v.eos, 19, 9, v.size - 1, v.eos, 0]])
    seg = torch.tensor([[0, 0, -1, 1, 1, 1, -1, -1]])
    pos = torch.tensor([[0, 1, 0, 0, 1, 2, 0, 0]])
    keys, active = lib.model.ngram_keys(ids, pos)
    # The old 2048 stride aliases (18, 2057) with (19, 9) before hashing.
    assert keys[0, 1, 0] != keys[0, 4, 0] and not active[0, 3].any()
    lookups = []
    net.engram.register_forward_hook(lambda *_: lookups.append(1))
    logits = net(ids, seg, pos)[0][0]
    assert len(lookups) == 1
    with torch.no_grad():
        prob = logits.softmax(-1)
        assert not prob[:, :v.eos].any() and not prob[:, v.size:].any() and prob[:, v.eos].all()
        alone = net(ids[:, 3:6], seg[:, 3:6], pos[:, 3:6])[0][0]
        torch.testing.assert_close(logits[3:6], alone, atol=2e-5, rtol=2e-5)
    targets = torch.tensor([2057, v.eos, 0, 9, v.size - 1, v.eos, 0, 0])
    live = seg[0] >= 0
    loss = lib.distributed.masked_ce(logits, targets, live.long())
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits[live], targets[live], reduction="sum"))
    loss.backward()
    grad = net.embedding.weight.grad
    assert grad.isfinite().all() and not grad[:v.eos].any() and not grad[v.size:].any() and grad[v.eos].any()
    body = {k: t for k, t in net.state_dict().items()
            if k != "embedding.weight" and not k.startswith(("depth_queries.", "dense.12.attention.lexical_"))}
    def digest(state):
        return state_digest(SimpleNamespace(state_dict=lambda: state), SimpleNamespace(state_dict=dict))
    if sys.argv[-1] == "compact":
        layers, channels = (32, 1152) if refinement.startswith("s6-") else (24, 1664)
        kv = 4 if refinement == "s5-kv4" else 2
        gates = 512 if refinement == "s5-channel" else 8
        width = int(env["T64_ENGRAM_WIDTH"])
        assert net.block_order == tuple(range(layers))
        assert net.engram.rows.weight.shape == (294912, width)
        assert net.engram.rows.weight.grad.coalesce().values().isfinite().all()
        assert net.engram.rows.weight.grad.coalesce().values().any()
        for i, block in enumerate(net.dense):
            att = block.attention
            assert att.q.out_features == att.o.in_features == 512
            assert att.canon[0].shape == (3, 512)
            assert att.k.out_features == att.v.out_features == kv * 64
            assert att.canon[1].shape == att.canon[2].shape == (3, kv * 64)
            if i:
                assert att.value_gain.shape == (kv,)
            assert att.gate_weight.shape == (gates, 512) and att.gate_bias.shape == (gates,)
            for p in (att.q.weight, att.o.weight, att.gate_weight, att.gate_bias, att.canon[0]):
                assert p.grad.isfinite().all() and p.grad.any()
            assert block.ffn.gate.weight.shape == block.ffn.up.weight.shape == (channels, 512)
            assert block.ffn.down.weight.shape == (512, channels)
            assert block.ffn.down.weight.grad.isfinite().all() and block.ffn.down.weight.grad.any()
        opt, _, optimized = lib.train.optimizers(net)
        assert {id(p) for p in optimized} == {id(p) for p in net.parameters() if p is not net.engram.rows.weight}

        # Recover the control's state by taking one member from each identical group.
        retained = {}
        for k, t in net.state_dict().items():
            if kv == 4 and k.endswith(("attention.k.weight", "attention.v.weight")):
                t = t.reshape(2, 2, 64, 512)[:, 0].reshape(128, 512)
            elif kv == 4 and k.endswith(("attention.canon.1", "attention.canon.2")):
                t = t.reshape(3, 2, 2, 64)[:, :, 0].reshape(3, 128)
            elif kv == 4 and k.endswith("attention.value_gain"):
                t = t[::2]
            elif gates == 512 and k.endswith(("attention.gate_weight", "attention.gate_bias")):
                t = t[::64]
            retained[k] = t
        common = {}
        for k, t in net.state_dict().items():
            if k.startswith("dense.") and int(k.split(".")[1]) >= 24:
                continue
            if k in ("attention_gain", "ffn_gain"):
                t = t[:24]
            elif k == "engram.rows.weight":
                t = t[:, :32]
            elif k.startswith("engram."):
                t = t.unflatten(-1, (8, width))[..., :32]
            elif ".ffn." in k:
                t = t[:1152, :1152]
            common[k] = t
        initial = (digest({k:t for k,t in body.items() if not k.startswith("engram.")}),
                   digest(common), digest({"logits": logits}), digest(retained))
        if kv == 4 or gates == 512:
            lib.model.S1_REFINEMENT = "s5-lex32"
            torch.manual_seed(73)
            with torch.no_grad():
                control = lib.model.R1(gqa=True, grouped=True)
                torch.testing.assert_close(control(ids, seg, pos)[0][0], logits, atol=2e-5, rtol=2e-5)
                del control
            def apart(t):
                groups = t.reshape(2, 2, 64, 512) if kv == 4 else t.reshape(8, 64, 1, 512)
                return (groups[:, 1:] - groups[:, :1]).abs().amax(dim=(1, 2, 3)) > 0
            matrices = [p for b in net.dense for p in (
                (b.attention.k.weight, b.attention.v.weight) if kv == 4 else (b.attention.gate_weight,))]
            assert all(not apart(p).any() and apart(p.grad).all() for p in matrices)
            for group in opt.param_groups:
                group["lr"] = .0016 / 256
            opt.step()
            assert all(apart(p).all() and p.isfinite().all() for p in matrices)
            if gates == 512:
                import runpy
                from experiments.stream_klm import round_channel_gates
                qat = SimpleNamespace(**runpy.run_path(str(L1 / "qat.py")))
                pack = SimpleNamespace(**runpy.run_path(str(L1 / "quant.py")))
                before = {k: p._version for k, p in net.named_parameters()}
                reference = [torch.from_numpy(pack.dequant_w4(pack.quantize_w4(w.detach().numpy())))
                             for w in matrices]
                assert all(not torch.equal(w, r) for w, r in zip(matrices, reference))
                round_channel_gates(net, qat)
                changed = {k for k, p in net.named_parameters() if p._version != before[k]}
                assert changed == {f"dense.{i}.attention.gate_weight" for i in range(24)}
                assert all(torch.equal(w, r) for w, r in zip(matrices, reference))
                with torch.no_grad():
                    assert net(ids, seg, pos)[0][0][..., 2:v.size].isfinite().all()
        print(*initial)
        sys.exit()
    original = digest(body)
    if refinement:
        opt, _, _ = lib.train.optimizers(net)
        new = [p for k, p in net.named_parameters() if k not in body and k != "embedding.weight"]
        for p in new:
            assert p.grad is not None and p.grad.isfinite().all()
            groups = (opt.muon if p.ndim == 2 else opt.adamw).param_groups
            assert sum(q is p for group in groups for q in group["params"]) == 1
        if refinement == "lexical-v13":
            assert sum(p.numel() for p in new) == 66048
            layer = net.dense[12].attention
            assert layer.lexical_value.grad.any() and not layer.lexical_gate.grad.any()
            # Isolate the later path through the same sparse lookup, even with the first value off.
            with torch.no_grad():
                layer.lexical_value.normal_(std=.01)
                net.engram.value.weight.zero_()
            net.zero_grad(set_to_none=True)
            after = net(ids, seg, pos)[0][0]
            after[live, 9].sum().backward()
            assert layer.lexical_gate.grad.any() and net.engram.filter.grad.any()
            assert net.engram.rows.weight.grad.coalesce().values().any()
            with torch.no_grad():
                alone = net(ids[:, 3:6], seg[:, 3:6], pos[:, 3:6])[0][0]
                torch.testing.assert_close(after[3:6], alone, atol=2e-5, rtol=2e-5)
        else:
            assert len(new) == 48 and all(p.grad.any() for p in new)
            # Compare every slot, including the next attention or final readout (-1).
            sources = torch.randn(2, 3, 7, 512, requires_grad=True)
            queries = (torch.randn(8, 512) * .03).requires_grad_()
            *history, active = sources.unbind(-2)
            bank = lib.model.depth_bank(history, queries.unbind())
            actual = torch.stack([lib.model.depth_mix(bank, active, i) for i in (*range(7), -1)])
            normed = lib.model.rms(sources)
            expected = torch.stack([((normed @ q).softmax(-1)[..., None] * sources).sum(-2)
                                    for q in queries])
            torch.testing.assert_close(actual, expected)
            upstream = torch.randn_like(expected)
            gradients = [torch.autograd.grad(x, (sources, queries), upstream) for x in (actual, expected)]
            torch.testing.assert_close(*gradients, rtol=3e-5, atol=3e-5)
    print(original, digest({"logits": logits}))
