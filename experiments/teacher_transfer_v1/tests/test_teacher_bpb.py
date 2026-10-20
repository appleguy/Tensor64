import math

import pytest
import torch

from conftest import TEXT
import teacher_bpb as tb


def test_byte_windows_tile_exactly():
    ws = tb.byte_windows(TEXT, 1024)
    assert "".join(ws) == TEXT
    assert all(len(w.encode()) <= 1024 for w in ws)
    assert len(ws) > 1


def test_student_windows_tile_and_size(toks):
    _, student, _, _ = toks
    ws = tb.student_token_windows(TEXT, student, 128)
    assert "".join(ws) == TEXT
    n = len(student.encode(TEXT, add_special_tokens=False).ids)
    assert len(ws) in (math.ceil(n / 128), math.ceil(n / 128) + 1, math.ceil(n / 128) - 1)


def test_bpb_matches_manual_and_batch_paths_agree(toks, tiny_lm):
    teacher, student, _, _ = toks
    bos = teacher.token_to_id("<|endoftext|>")
    docs = [TEXT[:1500], TEXT[2000:2900], "short"]
    r1 = tb.bpb_for_docs(tiny_lm, teacher, docs, bos, "bytes1024", student, batch_size=1)
    r8 = tb.bpb_for_docs(tiny_lm, teacher, docs, bos, "bytes1024", student, batch_size=8)
    assert r1["bpb"] == pytest.approx(r8["bpb"], rel=1e-4)
    # manual single window
    w = tb.byte_windows(docs[2], 1024)[0]
    ids = torch.tensor([[bos] + teacher.encode(w, add_special_tokens=False).ids])
    with torch.no_grad():
        lp = torch.log_softmax(tiny_lm(input_ids=ids).logits[0, :-1].float(), -1)
    nll = -lp.gather(1, ids[0, 1:, None]).sum().item()
    got = tb.bpb_for_docs(tiny_lm, teacher, [docs[2]], bos, "bytes1024", student)
    assert got["total_bits"] == pytest.approx(nll / math.log(2), rel=1e-4)
    assert got["total_bytes"] == len(docs[2].encode())
    assert r1["total_bytes"] == sum(len(d.encode()) for d in docs)


def test_random_model_bpb_near_uniform(toks, tiny_lm):
    teacher, student, _, _ = toks
    bos = teacher.token_to_id("<|endoftext|>")
    r = tb.bpb_for_docs(tiny_lm, teacher, [TEXT[:1000]], bos, "stu128", student)
    # untrained model ~ uniform over 700 tokens => ln(700)/ln2 bits/token
    bits_per_tok = r["total_bits"] / r["tokens"]
    assert 0.8 * math.log2(700) < bits_per_tok < 1.3 * math.log2(700)
