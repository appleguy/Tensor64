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
    for variant in ("", "s5-lex32", "s6-deep32"):
        out = subprocess.check_output([sys.executable, "-B", __file__, "klm4k", variant, "compact"],
                                      env=env, cwd=PACKAGE, text=True)
        runs[variant] = out.splitlines()[-1].split()
    # S5 keeps all body weights. S6 keeps the common 24 attention blocks,
    # the first 1,152 SwiGLU channels, and the same reduced lexical rows.
    assert runs[""][0] == runs["s5-lex32"][0]
    assert len({r[1] for r in runs.values()}) == 1
    assert len({r[2] for r in runs.values()}) == 3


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
    if refinement in ("s5-lex32", "s6-deep32"):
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
        layers, channels = (32, 1152) if refinement == "s6-deep32" else (24, 1664)
        width = int(env["T64_ENGRAM_WIDTH"])
        assert net.block_order == tuple(range(layers))
        assert net.engram.rows.weight.shape == (294912, width)
        assert net.engram.rows.weight.grad.coalesce().values().isfinite().all()
        assert net.engram.rows.weight.grad.coalesce().values().any()
        for block in net.dense:
            assert block.ffn.gate.weight.shape == block.ffn.up.weight.shape == (channels, 512)
            assert block.ffn.down.weight.shape == (512, channels)
            assert block.ffn.down.weight.grad.isfinite().all() and block.ffn.down.weight.grad.any()
        lib.train.optimizers(net)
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
        print(digest({k:t for k,t in body.items() if not k.startswith("engram.")}),
              digest(common), digest({"logits": logits}))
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
