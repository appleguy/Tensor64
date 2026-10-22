import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import TEXT
import subset_exact_scorer as sx
import kd_cache_v1 as kd
from tt_common import bytes_to_token_str

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "t64_quality"))
import kd_loss_v1 as kl  # noqa: E402


def _student_with_extras(toks, tmp_path):
    teacher, student, tp, sp = toks
    d = json.loads(student.to_str())
    d["model"]["vocab"][bytes_to_token_str(b"qxzjvk")] = 400
    d["model"]["vocab"]["<|pad|>"] = 401
    d["added_tokens"].append({"id": 401, "content": "<|pad|>", "single_word": False, "lstrip": False, "rstrip": False,
                              "normalized": False, "special": True})
    p = tmp_path / "student2.json"
    p.write_text(json.dumps(d))
    return sx.build_map(p, tp, teacher)


def test_tables_expand_matches_expand_ids(toks, tmp_path):
    m = _student_with_extras(toks, tmp_path)
    tab = kd.Tables(m)
    x = [5, 400, 401, 7, 9, 400]
    ref, _, _, _, _ = sx.expand_ids(m, x)
    tids, bound = tab.expand(np.array(x))
    assert tids.tolist() == ref
    assert bound[-1] == len(ref) and bound[2] == bound[1]          # the dropped token consumes nothing
    assert tab.slice_teacher.tolist() == m.mapped_teacher_ids
    assert all(m.exact[s] == t for s, t in zip(tab.slice_student, tab.slice_teacher))


def test_teacher_topk_matches_manual(toks, tiny_lm, tmp_path):
    teacher, student, tp, sp = toks
    m = _student_with_extras(toks, tmp_path)
    tab = kd.Tables(m)
    bos = teacher.token_to_id("<|endoftext|>")
    ids = np.array(student.encode(TEXT[:400], add_special_tokens=False).ids[:24])
    w2 = np.concatenate([ids[:10], [400, 401], ids[10:20]])      # expansion + dropped
    res = kd.teacher_topk(tiny_lm, tab, [ids, w2], bos, k=8)
    for w, (topi, topl, valid) in zip((ids, w2), res):
        tids, bound = tab.expand(w)
        inp = torch.tensor([[bos] + tids.tolist()])
        with torch.no_grad():
            lg = tiny_lm(input_ids=inp).logits[0]
        for j in range(len(w)):
            lp = torch.log_softmax(lg[bound[j]][torch.from_numpy(tab.slice_teacher)], -1)
            v, ix = torch.topk(lp, 8)
            assert topl[j].astype(np.float32) == pytest.approx(v.numpy(), abs=2e-3)
            assert topi[j].tolist() == tab.slice_student[ix.numpy()].tolist()
        assert valid.tolist() == [bool(tab.counts[t] > 0) for t in w]
    assert bool(res[1][2][10]) and not bool(res[1][2][11])      # 400 expanded stays valid, 401 (dropped) is invalid


def test_kd_term_and_cache_replay(tmp_path):
    torch.manual_seed(0)
    B, S, V, K = 2, 6, 50, 4
    x = torch.randint(0, V, (B, S))
    y = torch.randint(0, V, (B, S)); y[0, -1] = -100
    topi = torch.randint(0, V, (B, S, K)); topl = torch.log_softmax(torch.randn(B, S, K), -1)
    valid = torch.ones(B, S, dtype=torch.bool); valid[1, 0] = False
    d = tmp_path / "c"; d.mkdir()
    np.save(d / "sha.npy", np.frombuffer(kl.micro_sha(x.numpy().astype(np.uint16)), dtype=np.uint8)[None])
    np.save(d / "topi.npy", topi.numpy().astype(np.uint16)[None]); np.save(d / "topl.npy", topl.numpy().astype(np.float16)[None])
    np.save(d / "valid.npy", valid.numpy().astype(np.uint8)[None])
    (d / "meta.json").write_text(json.dumps({"B": B, "S": S}))
    cache = kl.KDCache(d, B, S)
    ti, q, v = cache.get(0, x)
    assert torch.allclose(q.sum(-1), torch.ones(B, S), atol=1e-5)
    logits = torch.randn(B, S, V, requires_grad=True)
    loss = kl.kd_term(logits, y, ti, q, v)
    lp = torch.log_softmax(logits, -1)
    manual = [-(q[b, s] * lp[b, s].gather(0, ti[b, s])).sum() for b in range(B) for s in range(S) if v[b, s] and y[b, s] != -100]
    assert loss.item() == pytest.approx(torch.stack(manual).mean().item(), rel=1e-5)
    loss.backward(); assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError, match="replay mismatch"):
        cache.get(0, (x + 1) % V)
    with pytest.raises(ValueError):
        kl.KDCache(d, B + 1, S)
