import json
import sys
from types import SimpleNamespace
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


class _MassTable:
    counts = np.ones(20, dtype=np.int64)
    counts[12] = 0

    def expand(self, window):
        counts = self.counts[window]
        return np.repeat(window.astype(np.int64), counts), np.cumsum(counts)


class _MassModel:
    def __call__(self, input_ids):
        logits = torch.full((*input_ids.shape, 3), -20.0)
        for b in range(input_ids.shape[0]):
            for s, token in enumerate(input_ids[b].tolist()):
                if token == 10:  # tiny but nonzero projectable mass
                    logits[b, s, 0], logits[b, s, 1] = -12.0, 0.0
                else:  # nearly all mass is projectable
                    logits[b, s, 0], logits[b, s, 1] = 0.0, -12.0
        return SimpleNamespace(logits=logits)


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


def test_projection_first_piece(toks, tmp_path):
    from tokenizers import Tokenizer
    teacher, _, tp, _ = toks
    d = json.loads(teacher.to_str())
    small = json.loads(teacher.to_str())                               # a student with only 40 merges (vocab 297)
    small["model"]["vocab"] = {t: i for t, i in d["model"]["vocab"].items() if i < 297}
    small["model"]["merges"] = d["model"]["merges"][:40]
    small["added_tokens"] = [a for a in small["added_tokens"] if a["id"] < 297]
    sp = tmp_path / "small.json"
    sp.write_text(json.dumps(small))
    student = Tokenizer.from_str(json.dumps(small))
    m = sx.build_map(sp, tp, teacher)
    tv = d["model"]["vocab"]
    sv = small["model"]["vocab"]
    proj = kd.build_projection(m, tp, sp, 720)
    assert (proj[700:] == -1).all()                                  # padded logits dim
    n_non = 0
    for s_, t_ in tv.items():
        if s_ in sv:
            assert proj[t_] == sv[s_]
        elif sx.token_bytes(s_) is not None:
            first = student.model.tokenize(s_)[0].id
            assert proj[t_] == first
            n_non += 1
    assert n_non > 20 and proj[tv["<|endoftext|>"]] == sv["<|endoftext|>"]


def test_teacher_topk_matches_manual(toks, tiny_lm, tmp_path):
    teacher, student, tp, sp = toks
    m = _student_with_extras(toks, tmp_path)
    tab = kd.Tables(m)
    bos = teacher.token_to_id("<|endoftext|>")
    proj = kd.build_projection(m, tp, tmp_path / "student2.json", 700)
    V = m.vocab_size
    ids = np.array(student.encode(TEXT[:400], add_special_tokens=False).ids[:24])
    w2 = np.concatenate([ids[:10], [400, 401], ids[10:20]])      # expansion + dropped
    stats = {}
    res = kd.teacher_topk(tiny_lm, tab, [ids, w2], bos, 8, proj, V, stats=stats)
    for w, (topi, topl, tail, valid) in zip((ids, w2), res):
        tids, bound = tab.expand(w)
        inp = torch.tensor([[bos] + tids.tolist()])
        with torch.no_grad():
            lg = tiny_lm(input_ids=inp).logits[0]
        for j in range(len(w)):
            pr = torch.softmax(lg[bound[j]], -1).numpy()
            tgt = np.zeros(V)
            for t_, p_ in enumerate(pr):
                if proj[t_] >= 0:
                    tgt[proj[t_]] += p_
            tgt /= tgt.sum()
            order = np.argsort(-tgt)[:8]
            assert topi[j].tolist() == order.tolist()
            assert np.exp(topl[j].astype(np.float32)) == pytest.approx(tgt[order], abs=2e-3)
            assert float(tail[j]) == pytest.approx(1 - tgt[order].sum(), abs=2e-3)
        assert valid.tolist() == [bool(tab.counts[t] > 0) for t in w]
    assert bool(res[1][3][10]) and not bool(res[1][3][11])      # 400 expanded stays valid, 401 (dropped) is invalid
    assert 0.0 < stats["mass_in_proj_sum"] / stats["pos"] <= 1.0 + 1e-6


def test_teacher_topk_mass_floor_drops_low_mass_and_counts_reason():
    stats = {}
    result, no_student = kd.teacher_topk(_MassModel(), _MassTable(), [np.array([10]), np.array([12])], 19, 2,
                                         np.array([0, -1, -1]), 2,
                                         stats=stats)
    assert result[3].tolist() == [False]
    assert no_student[3].tolist() == [False]
    assert stats["dropped_low_mass"] == 1
    assert stats["dropped_no_student_count"] == 1
    assert stats["kept"] == 0


def test_teacher_topk_normal_row_matches_old_formula_bit_for_bit():
    model, tab = _MassModel(), _MassTable()
    proj = np.array([0, -1, -1])
    window = np.array([11])
    result = kd.teacher_topk(model, tab, [window], 19, 2, proj, 2)[0]
    row = model(input_ids=torch.tensor([[19, 11]])).logits[0, 1].float()
    pr = torch.softmax(row, dim=-1)[torch.from_numpy(proj) >= 0]
    tgt = torch.zeros(2).index_add_(0, torch.from_numpy(proj[proj >= 0]), pr)
    tgt = tgt / tgt.sum().clamp_min(1e-12)
    old_top = torch.topk(tgt, 2)
    assert np.array_equal(result[0][0], old_top.indices.numpy().astype(np.uint16))
    assert np.array_equal(result[1][0], torch.log(old_top.values.clamp_min(1e-30)).clamp(min=-1e4).half().numpy())
    assert np.array_equal(result[2][0], (1 - old_top.values.sum()).clamp_min(0).half().numpy())
    assert result[3].tolist() == [True]


def test_mass_summary_reports_ordered_percentiles():
    stats = {"mass_in_proj_samples": [0.001, 0.1, 0.2, 0.4, 0.8]}
    summary = kd.mass_summary(stats)
    assert summary["mass_in_proj_min"] <= summary["mass_in_proj_p01"] <= summary["mass_in_proj_p05"]
    assert summary["mass_in_proj_p05"] <= summary["mass_in_proj_p50"]
    assert summary["mass_in_proj_p50"] == pytest.approx(0.2)


def test_mass_floor_zero_preserves_positive_mass_formula_but_rejects_exact_zero():
    model, tab = _MassModel(), _MassTable()
    positive = kd.teacher_topk(model, tab, [np.array([10])], 19, 2, np.array([0, -1, -1]), 2,
                               mass_floor=0.0)[0]
    assert positive[3].tolist() == [True]
    empty_projection = kd.teacher_topk(model, tab, [np.array([11])], 19, 2, np.array([-1, -1, -1]), 2,
                                       mass_floor=0.0)[0]
    assert empty_projection[3].tolist() == [False]


def test_kd_term_and_cache_replay(tmp_path):
    torch.manual_seed(0)
    B, S, V, K = 2, 6, 50, 4
    x = torch.randint(0, V, (B, S))
    y = torch.randint(0, V, (B, S)); y[0, -1] = -100
    topi = torch.stack([torch.randperm(V)[:K] for _ in range(B * S)]).reshape(B, S, K)
    full = torch.softmax(torch.randn(B, S, K + 3), -1)
    topl = torch.log(full[..., :K]); tail = full[..., K:].sum(-1)
    valid = torch.ones(B, S, dtype=torch.bool); valid[1, 0] = False
    d = tmp_path / "c"; d.mkdir()
    np.save(d / "sha.npy", np.frombuffer(kl.micro_sha(x.numpy().astype(np.uint16)), dtype=np.uint8)[None])
    np.save(d / "topi.npy", topi.numpy().astype(np.uint16)[None]); np.save(d / "topl.npy", topl.numpy().astype(np.float16)[None])
    np.save(d / "valid.npy", valid.numpy().astype(np.uint8)[None]); np.save(d / "tail.npy", tail.numpy().astype(np.float16)[None])
    (d / "meta.json").write_text(json.dumps({"B": B, "S": S}))
    cache = kl.KDCache(d, B, S)
    ti, q, tl, v = cache.get(0, x)
    assert torch.allclose((q.sum(-1) + tl)[v], torch.ones(B, S)[v], atol=2e-3)
    logits = torch.randn(B, S, V, requires_grad=True)
    loss = kl.kd_term(logits, y, ti, q, tl, v)
    lp = torch.log_softmax(logits, -1)
    manual = [-(q[b, s] * lp[b, s].gather(0, ti[b, s])).sum() - tl[b, s] * torch.log(1 - lp[b, s].gather(0, ti[b, s]).exp().sum())
              for b in range(B) for s in range(S) if v[b, s] and y[b, s] != -100]
    assert loss.item() == pytest.approx(torch.stack(manual).mean().item(), rel=1e-5)
    loss.backward(); assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError, match="replay mismatch"):
        cache.get(0, (x + 1) % V)
    with pytest.raises(ValueError):
        kl.KDCache(d, B + 1, S)
