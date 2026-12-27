"""Run each real S1 configuration in a fresh CPU process on invented tokens."""
import os
import subprocess
import sys
from types import SimpleNamespace

from n1data.matched import VOCABS
from training.longrun import L1, PACKAGE


def test_matched_s1_initialization_and_loss():
    digests = []
    for key in VOCABS:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(PACKAGE), os.environ.get("PYTHONPATH", "")]))
        out = subprocess.check_output([sys.executable, "-B", __file__, key], env=env, cwd=PACKAGE, text=True)
        digests.append(out.splitlines()[-1])
    assert len(set(digests)) == 1 and len(digests[0]) == 64


if __name__ == "__main__":
    import torch
    from training.fit import load_trainer
    from training.module import state_digest

    v = VOCABS[sys.argv[1]]
    env = dict(T64_DENSE_ARCH="s1", T64_CONTEXT="512", T64_TOPK="0", T64_VOCAB_SIZE=str(v.size),
               T64_ATTN_GATE="head", T64_ATTN_GATE_START="fresh", T64_QK_NORM="1", T64_FUSED_ATTN="0",
               T64_ENGRAM_WIDTH="64", T64_ENGRAM_O3_BITS="15", T64_ENGRAM_O4_BITS="14", T64_OPT="muon")
    torch.set_num_threads(1)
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
    logits = net(ids, seg, pos)[0][0]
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
    body = {k: t for k, t in net.state_dict().items() if k != "embedding.weight"}
    print(state_digest(SimpleNamespace(state_dict=lambda: body), SimpleNamespace(state_dict=dict)))
