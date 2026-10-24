"""Cross-tokenizer byte-span, Gemma P1, and conservative mass fixtures. No GPU/model."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

import soft_label_mass as sm
import span_fixtures as sf
import teacher_sp_p1_map as sp
from tt_common import bytes_to_token_str, sha256_file, token_bytes

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023")
TEACHERS = {
    "qwen": PRIVATE / "downloads/qwen3.5-35B-A3B-Base/tokenizer.json",
    "nemotron": PRIVATE / "downloads/nemotron-3.5-lightning-30B-A3B-Base/tokenizer.json",
    "gemma": PRIVATE / "downloads/gemma-4-26B-A4B/tokenizer.json",
}
STUDENTS = {
    "frozen8k": ROOT / "experiments/t64_quality/tokenizer.json",
    "qwenmix16k": PRIVATE / "tokenizer_design_v1/t64_qwen_mix_16384.tokenizer.json",
}
FIXTURE = HERE / "fixtures/xtok_spans_v1.json"


def test_sp_byte_fallback_and_control_reasons():
    assert sp.sp_piece_bytes("▁hello") == (b" hello", "projectable")
    assert sp.sp_piece_bytes("▁▁") == (b"  ", "projectable")
    assert sp.sp_piece_bytes("<0x41>") == (b"A", "projectable")
    for piece in ["<0xE2>", "<0x80>", "<0xFF>"]:
        assert sp.sp_piece_bytes(piece) == (None, "partial_utf8_byte_piece")
    assert sp.sp_piece_bytes("<eos>", added=True) == (None, "added_control")
    assert sp.sp_piece_bytes("") == (None, "empty")


def test_student_bytes_tiling_and_first_piece_not_id_identity():
    s = Tokenizer(models.BPE())
    s.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    s.decoder = decoders.ByteLevel()
    s.train_from_iterator(["ab abc abcdef " * 100], trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    for text in ["hello", "ab", " abc", "🙂"]:
        raw = text.encode()
        pieces = sp.student_tiling(s, raw)
        assert pieces
        assert b"".join(token_bytes(s.id_to_token(i)) for i in pieces) == raw


def test_accounting_keeps_unknown_tail_and_excludes_control():
    proj = np.array([5, -1, 6, 5], dtype=np.int64)
    result = sm.account_topk(proj, [0, 1, 3], np.log([0.4, 0.25, 0.1]), .25, student_vocab=8, aligned=True)
    assert result["projected_mass"] == pytest.approx(.5)
    assert result["excluded_mass"] == pytest.approx(.25)
    assert result["residual_tail_mass"] == pytest.approx(.25)
    assert result["projected_student_mass"]["5"] == pytest.approx(.5)
    assert result["projected_mass_possible_range"] == pytest.approx([.5, .75])
    assert not result["comparable_kl"]
    with pytest.raises(ValueError, match="not aligned"):
        sm.account_topk(proj, [0], [0.0], 0., student_vocab=8, aligned=False)
    with pytest.raises(ValueError, match="uncalibrated"):
        sm.account_topk(proj, [0, 1], np.log([.5, .5]), 0.3, student_vocab=8, aligned=True)
    with pytest.raises(ValueError, match="duplicate"):
        sm.account_topk(proj, [0, 0], np.log([.4, .3]), .3, student_vocab=8, aligned=True)
    with pytest.raises(ValueError, match="invalid student"):
        sm.account_topk(np.array([999]), [0], [0.0], 0., student_vocab=8, aligned=True)


def test_prefix_toy_error_is_reported_not_hidden():
    x = sm.toy_comparison([11, 12, 13, 14, 15, 16])
    assert x["p1_vs_exact_boundary_tv"] == pytest.approx(0., abs=1e-12)
    assert x["top3_vs_exact_boundary_tv"] > 0.05
    assert x["reused_boundary_p1_vs_inside_a_tv"] > 0.5
    assert x["inside_a_END_mass"] == pytest.approx(1/6)
    # True IID string-prefix marginalisation includes the END -> next-teacher step.
    # P(a)=.6, P(ab)=.2+.3+.1*(.05+.15)=.52, P(aa)=.1*.6=.06,
    # P(ac)=.1*.2=.02. Hence P(next|a)=[.1, 13/15, 1/30].
    assert x["full_sequence_prefix_mass_a"] == pytest.approx(.6)
    assert x["full_sequence_prefix_mass_ab"] == pytest.approx(.52)
    assert x["full_sequence_after_a_exact"] == pytest.approx({0: .1, 1: 13/15, 2: 1/30})
    assert x["p1_vs_exact_full_sequence_boundary_tv"] == pytest.approx(0.)
    assert x["reused_boundary_p1_vs_exact_full_sequence_after_a_tv"] == pytest.approx(2/3)
    assert x["continuation_only_vs_exact_full_sequence_after_a_tv"] == pytest.approx(2/15)
    assert "NOT model logits" in x["qualification"]


@pytest.mark.skipif(not all(p.is_file() for p in TEACHERS.values()) or not all(p.is_file() for p in STUDENTS.values()),
                    reason="pinned read-only teacher/student tokenizers unavailable")
def test_pinned_byte_span_fixture_and_boundary_agreement():
    f = json.loads(FIXTURE.read_text())
    assert len(f["cases"]) >= 60
    assert {k: sha256_file(p) for k, p in TEACHERS.items()} == {
        k: v["sha256"] for k, v in f["teachers"].items()}
    assert {k: sha256_file(p) for k, p in STUDENTS.items()} == {
        k: v["sha256"] for k, v in f["students"].items()}
    t = {k: Tokenizer.from_file(str(p)) for k, p in TEACHERS.items()}
    s = {k: Tokenizer.from_file(str(p)) for k, p in STUDENTS.items()}
    valid_count = 0
    for case in f["cases"]:
        text = case["text"]
        for k, tok in {**t, **s}.items():
            kind = "sp" if k == "gemma" else "bytelevel"
            actual = sf.spans_for(tok, kind, text)
            stored = case["teachers"][k] if k in t else case["students"][k]
            assert actual == stored, (text, k)
            for tid, lo, hi in actual["spans"]:
                assert 0 <= lo < hi <= actual["end_offsets"][-1]
                assert tid >= 0
        for tk in t:
            for sk in s:
                pair = f"{tk}/{sk}"
                got = case["alignment"][pair]
                tt, ss = case["teachers"][tk], case["students"][sk]
                if got["valid"]:
                    valid_count += 1
                    assert tt["roundtrip"] and ss["roundtrip"]
                    assert got["aligned_student_ends"] == [
                        n for n in ss["end_offsets"] if n in set(tt["end_offsets"])]
                    assert got["fraction"] == pytest.approx(
                        len(got["aligned_student_ends"]) / len(ss["end_offsets"]))
                else:
                    assert not (tt["roundtrip"] and ss["roundtrip"])
    assert valid_count >= 240  # 60*3*2, with only a few normalisation exclusions


@pytest.mark.skipif(not TEACHERS["gemma"].is_file(), reason="Gemma tokenizer not mounted")
def test_gemma_real_p1_map_integrity_and_explicit_specials():
    teacher = Tokenizer.from_file(str(TEACHERS["gemma"]))
    student = Tokenizer.from_file(str(STUDENTS["frozen8k"]))
    projection, meta = sp.build_p1(STUDENTS["frozen8k"], TEACHERS["gemma"], teacher.get_vocab_size())
    assert projection.dtype == np.int64
    assert projection.size == teacher.get_vocab_size()
    assert meta["projection_sha256"] == __import__("hashlib").sha256(sp.npy_bytes(projection)).hexdigest()
    assert meta["teacher_added_excluded"] == len(teacher.get_added_tokens_decoder())
    assert meta["nonprojectable_partial_utf8_ids"] >= 0
    assert projection[teacher.token_to_id("<eos>")] == -1
    # Check EVERY teacher vocab ID against bytes and control/partial-UTF8
    # exclusions. Deep-check the BPE first-piece tiling on a deterministic
    # sample to keep this large-tokenizer regression affordable.
    added = set(teacher.get_added_tokens_decoder())
    for n, (piece, tid) in enumerate(teacher.get_vocab().items()):
        sid = int(projection[tid])
        raw, _ = sp.sp_piece_bytes(piece, added=tid in added)
        if raw is None:
            assert sid == -1
        else:
            assert sid >= 0
            sb = token_bytes(student.id_to_token(sid))
            assert sb is not None and raw.startswith(sb), (tid, piece, sid)
            if sb != raw and n % 127 == 0:
                seq = sp.student_tiling(student, raw)
                assert seq and seq[0] == sid
                assert b"".join(token_bytes(student.id_to_token(i)) for i in seq) == raw
    eos = int(teacher.token_to_id("<eos>"))
    x, emeta = sp.build_p1(STUDENTS["frozen8k"], TEACHERS["gemma"], projection.size, {eos: 0})
    assert x[eos] == 0 and emeta["eos_pairs"] == {str(eos): 0}
    assert np.array_equal(np.delete(projection, eos), np.delete(x, eos))
    with pytest.raises(ValueError):
        sp.build_p1(STUDENTS["frozen8k"], TEACHERS["gemma"], projection.size, {3000: 0})


@pytest.mark.skipif(not all(p.is_file() for p in TEACHERS.values()),
                    reason="teacher tokenizers unavailable")
def test_real_vocab_ids_anchor_same_synthetic_marginalisation_toy():
    for name, path in TEACHERS.items():
        tok = Tokenizer.from_file(str(path))
        from tokenizer_compat_v3 import sp_bytes
        decoder = sp_bytes if name == "gemma" else token_bytes
        ids = {}
        for s, i in tok.get_vocab().items():
            b = decoder(s)
            if b in {b"a", b"ab", b"abc", b"b", b"bc", b"c"} and i not in tok.get_added_tokens_decoder():
                ids[b] = i
        chosen = [ids[b] for b in (b"a", b"ab", b"abc", b"b", b"bc", b"c")]
        result = sm.toy_comparison(chosen)
        assert result["p1_vs_exact_boundary_tv"] == pytest.approx(0.)
        assert result["top3_vs_exact_boundary_tv"] > 0.


@pytest.mark.skipif(not TEACHERS["qwen"].is_file() or not TEACHERS["nemotron"].is_file(),
                    reason="pinned teacher tokenizers unavailable")
def test_frozen_qwen_and_nemotron_p1_byte_identical_without_producer_edits():
    from teacher_p1_map import build_p1 as old_build_p1
    cases = (
        ("qwen", 248320, {}, "3e895319596c64cf4f9103f4dc1dc12d657c6421152291bad7a0a7894ddac255"),
        ("nemotron", 131072, {2: 0}, "e088b324086f4f121d5557b4751840be5c3bdec66b459239e8697dfe191e504e"),
    )
    for name, size, pairs, expected in cases:
        _, meta = old_build_p1(STUDENTS["frozen8k"], TEACHERS[name], size, pairs)
        assert meta["projection_sha256"] == expected


@pytest.mark.skipif(not all(p.is_file() for p in TEACHERS.values()),
                    reason="pinned teacher tokenizers unavailable")
def test_pinned_exact_iid_string_marginal_fixture_for_each_vocab():
    report = json.loads((HERE / "fixtures/toy_mass_comparison_20261024.json").read_text())
    assert set(report["rows"]) == set(TEACHERS)
    for name, path in TEACHERS.items():
        row = report["rows"][name]
        assert row["teacher_tokenizer_sha256"] == sha256_file(path)
        assert row["p1_vs_exact_full_sequence_boundary_tv"] == pytest.approx(0.0)
        assert row["top3_vs_exact_boundary_tv"] == pytest.approx(.2)
        assert row["full_sequence_prefix_mass_ab"] == pytest.approx(.52)
        assert row["reused_boundary_p1_vs_exact_full_sequence_after_a_tv"] == pytest.approx(2/3)
        assert row["continuation_only_vs_exact_full_sequence_after_a_tv"] == pytest.approx(2/15)
        assert row["full_sequence_after_a_exact"] == pytest.approx(
            {"0": .1, "1": 13/15, "2": 1/30})
