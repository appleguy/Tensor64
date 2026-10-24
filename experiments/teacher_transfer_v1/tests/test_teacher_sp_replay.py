"""Gemma CPU-only replay byte-boundary preflight; unchanged legacy cache producer."""
import json
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer

import teacher_sp_replay as sr
from tt_common import token_bytes, sha256_file
from test_cross_tokenizer_sp import TEACHERS, STUDENTS, FIXTURE

HAVE_PINNED = TEACHERS["gemma"].exists() and STUDENTS["frozen8k"].exists()


@pytest.fixture(scope="module")
def pair():
    if not HAVE_PINNED:
        pytest.skip("pinned Gemma/student tokenizers not mounted")
    return (Tokenizer.from_file(str(STUDENTS["frozen8k"])),
            Tokenizer.from_file(str(TEACHERS["gemma"])))


def test_gemma_cpu_prompt_exact_bytes_and_student_alignment_on_98_strings(pair):
    student, teacher = pair
    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture["cases"]) >= 60
    for case in fixture["cases"]:
        text = case["text"]
        ids = student.encode(text, add_special_tokens=False).ids
        prompt, locations, meta = sr.plan_window(
            ids, student, teacher, bos_id=2, eos_id=1)
        expected_teacher = teacher.encode(text, add_special_tokens=False).ids
        assert prompt == [2] + expected_teacher, text
        assert len(locations) == len(ids)
        expected_end = case["alignment"]["gemma/frozen8k"]
        assert expected_end["valid"]
        student_ends = case["students"]["frozen8k"]["end_offsets"]
        teacher_ends = case["teachers"]["gemma"]["end_offsets"]
        end_to_row = {offset: index + 1 for index, offset in enumerate(teacher_ends)}
        assert locations == [end_to_row.get(end, -1) for end in student_ends], text
        assert (sum(v >= 0 for v in locations) / len(locations)) == pytest.approx(expected_end["fraction"])
        assert not meta["eos_projection_enabled"]


def test_student_eos_is_explicit_opt_in_for_soft_labels(pair):
    student, teacher = pair
    left = student.encode("first half 😀", add_special_tokens=False).ids
    right = student.encode(" second half 東京", add_special_tokens=False).ids
    ids = left + [0] + right
    prompt, locations, meta = sr.plan_window(ids, student, teacher, bos_id=2, eos_id=1)
    assert prompt == [2] + teacher.encode("first half 😀", add_special_tokens=False).ids + [1] + teacher.encode(
        " second half 東京", add_special_tokens=False).ids
    assert locations[len(left)] == -1 and meta["eos_rows"] == 1
    projection = np.full(teacher.get_vocab_size(), -1, dtype=np.int64)
    projection[1] = 0
    chosen, enabled, emeta = sr.plan_window(
        ids, student, teacher, bos_id=2, eos_id=1, eos_projection=projection)
    assert chosen == prompt and enabled[len(left)] == len([2] + teacher.encode("first half 😀", add_special_tokens=False).ids)
    assert emeta["eos_projection_enabled"] and enabled[len(left)] >= 0
    assert all(a == b for i, (a, b) in enumerate(zip(locations, enabled)) if i != len(left))
    with pytest.raises(ValueError, match="eos_projection_mismatch"):
        sr.plan_window(ids, student, teacher, bos_id=2, eos_id=1,
                       eos_projection=np.full(teacher.get_vocab_size(), -1, dtype=np.int64))


def test_partial_utf8_source_window_and_special_rejected(pair):
    student, teacher = pair
    first_byte = next(i for s, i in student.get_vocab().items()
                      if token_bytes(s) == b"\xf0" and i not in student.get_added_tokens_decoder())
    with pytest.raises(UnicodeDecodeError):
        sr.plan_window([first_byte], student, teacher, bos_id=2, eos_id=1)
    with pytest.raises(ValueError, match="unsupported_student_special_or_id"):
        sr.plan_window([student.token_to_id("<|pad|>")], student, teacher, bos_id=2, eos_id=1)
    with pytest.raises(ValueError, match="non_integral_student_id"):
        sr.plan_window([4.2], student, teacher, bos_id=2, eos_id=1)
    with pytest.raises(ValueError, match="unexpected_gemma_bos_eos_ids"):
        sr.plan_window([], student, teacher, bos_id=1, eos_id=2)


def test_real_corpus_replay_matches_pinned_boundary_fraction(pair):
    p = Path(__file__).resolve().parents[1] / "fixtures/gemma_replay_preflight_20261024.json"
    if not p.exists():
        pytest.skip("preflight fixture not yet generated")
    row = json.loads(p.read_text())
    student, teacher = pair
    assert row["student_tokenizer_sha256"] == sha256_file(STUDENTS["frozen8k"])
    assert row["gemma_tokenizer_sha256"] == sha256_file(TEACHERS["gemma"])
    assert row["documents"] == 1920 and row.get("rejected_documents", 0) == 0
    assert row["aligned_student_fraction"] == pytest.approx(0.8059282500103208, abs=1e-12)
    assert row["eos_translation"] == "suppressed_for_soft_labels_by_default"


@pytest.mark.skipif(not STUDENTS["qwenmix16k"].exists() or not TEACHERS["gemma"].exists(),
                    reason="pinned 16K student / Gemma tokenizer not mounted")
def test_qwenmix_16k_replay_matches_valid_source_byte_fixtures():
    student = Tokenizer.from_file(str(STUDENTS["qwenmix16k"]))
    teacher = Tokenizer.from_file(str(TEACHERS["gemma"]))
    fixture = json.loads(FIXTURE.read_text())
    skipped_normalised = 0
    for case in fixture["cases"]:
        spec = case["alignment"]["gemma/qwenmix16k"]
        if not spec["valid"]:
            skipped_normalised += 1
            continue
        text = case["text"]
        ids = student.encode(text, add_special_tokens=False).ids
        prompt, loc, _ = sr.plan_window(ids, student, teacher, bos_id=2, eos_id=1)
        assert prompt == [2] + teacher.encode(text, add_special_tokens=False).ids
        t_end_to_row = {off: pos + 1 for pos, off in
                        enumerate(case["teachers"]["gemma"]["end_offsets"])}
        assert loc == [t_end_to_row.get(off, -1) for off in
                       case["students"]["qwenmix16k"]["end_offsets"]]
        assert sum(x >= 0 for x in loc) / len(loc) == pytest.approx(spec["fraction"])
    assert skipped_normalised == 3


@pytest.mark.skipif(not STUDENTS["qwenmix16k"].exists(), reason="pinned 16K student absent")
def test_real_corpus_16k_preflight_matches_pinned_boundary_fraction():
    path = Path(__file__).resolve().parents[1] / "fixtures/gemma_replay_preflight_16k_20261024.json"
    data = json.loads(path.read_text())
    assert data["documents"] == 1920 and data.get("rejected_documents", 0) == 0
    assert data["student_tokenizer_sha256"] == sha256_file(STUDENTS["qwenmix16k"])
    assert data["gemma_tokenizer_sha256"] == sha256_file(TEACHERS["gemma"])
    assert data["aligned_student_fraction"] == pytest.approx(0.8810746889719235, abs=1e-12)
    assert data["byte_fallback_occurrences"] == 12
    assert data["eos_translation"] == "suppressed_for_soft_labels_by_default"
