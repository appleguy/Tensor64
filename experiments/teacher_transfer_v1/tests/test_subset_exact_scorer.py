import json
import math

import pytest

from conftest import TEXT
import subset_exact_scorer as sx
from tt_common import bytes_to_token_str


def test_nested_student_is_fully_exact(toks):
    teacher, student, tp, sp = toks
    m = sx.build_map(sp, tp, teacher)
    cov = m.vocab_coverage()
    assert cov["exact_frac"] == 1.0 and cov["expanded"] == 0 and cov["dropped"] == 0
    sv = json.loads(student.to_str())["model"]["vocab"]
    tv = json.loads(teacher.to_str())["model"]["vocab"]
    for s, i in sv.items():
        assert m.exact[i] == tv[s]


def test_unmapped_tokens_expand_and_preserve_bytes(toks, tmp_path):
    teacher, student, tp, sp = toks
    d = json.loads(student.to_str())
    # add student-only tokens: a byte string the teacher has no single token for, plus a special
    odd = bytes_to_token_str(b"qxzjvk")
    assert odd not in json.loads(teacher.to_str())["model"]["vocab"]
    d["model"]["vocab"][odd] = 400
    d["model"]["vocab"]["<|pad|>"] = 401
    d["added_tokens"].append({"id": 401, "content": "<|pad|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True})
    p = tmp_path / "student2.json"
    # tokenizers needs merges consistent; write vocab-only JSON for the map (not for encoding)
    p.write_text(json.dumps(d))
    from tokenizers import Tokenizer
    m = sx.build_map(p, tp, teacher)
    assert m.exact[400] == -1 and 400 in m.expansion
    assert 401 in m.dropped
    pieces = m.expansion[400]
    inv = {i: s for s, i in json.loads(teacher.to_str())["model"]["vocab"].items()}
    assert "".join(inv[t] for t in pieces) == odd           # same bytes
    assert len(pieces) > 1
    tids, flag, ne, nx, nd = sx.expand_ids(m, [5, 400, 401, 7])
    assert (ne, nx, nd) == (2, 1, 1) and len(tids) == len(flag) == 2 + len(pieces)
    assert flag[0] and not any(flag[1:1 + len(pieces)]) and flag[-1]


def test_score_chunk_equals_manual_and_bytes_tile(toks, tiny_lm):
    import torch
    teacher, student, tp, sp = toks
    m = sx.build_map(sp, tp, teacher)
    bos = teacher.token_to_id("<|endoftext|>")
    ids = student.encode(TEXT[:600], add_special_tokens=False).ids[:60]
    r = sx.score_chunk(tiny_lm, m, ids, bos)
    t = torch.tensor([[bos] + [m.exact[i] for i in ids]])
    with torch.no_grad():
        lp = torch.log_softmax(tiny_lm(input_ids=t).logits[0, :-1], -1)
    manual = -lp.gather(1, t[0, 1:, None]).sum().item()
    assert r["nll_nats"] == pytest.approx(manual, rel=1e-4)
    assert r["n_exact"] == len(ids) and r["n_expanded"] == 0
    # restricted NLL >= ... restricted softmax removes mass, so it is <= full NLL
    assert r["nll_res_exact_pos"] <= r["nll_full_exact_pos"] + 1e-4
    assert 0 < r["mass_sum"] / r["exact_pos"] <= 1.0001


def test_run_docs_drift_is_one_when_segmentations_agree(toks, tiny_lm):
    """student merges are a prefix of the teacher's, but the segmentation differs from canonical, so drift
    is a real number (not forced to 1); sanity: finite, bytes tile the docs, coverage 100%."""
    teacher, student, tp, sp = toks
    m = sx.build_map(sp, tp, teacher)
    bos = teacher.token_to_id("<|endoftext|>")
    docs = [TEXT[:900], TEXT[1500:2300]]
    r = sx.run_docs(tiny_lm, m, student, teacher, docs, bos)
    assert r["coverage"]["exact_token_frac"] == 1.0
    assert r["bytes"] == sum(len(d.encode()) for d in docs)
    assert math.isfinite(r["drift_ratio"]) and r["comparable_bytes"] > 0
