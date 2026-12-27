from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.evidence_practice import FRAMES, NAMES, examples
from n1data.matched import EVIDENCE, VOCABS, vocabulary
from training.evidence import practice_rows


def test_disjoint_names_and_unseen_wording():
    names = [name.casefold() for row in NAMES for name in row.split()]
    assert len(set(names)) == len(names) == 192
    assert len({text for row in FRAMES for text in row[1:]}) == 12
    practice = list(examples(held=False))
    held = list(examples(held=True))
    assert len(practice) == 512 and len(held) == 256
    assert len({r["prompt"] for r in practice + held}) == 768
    assert {r["context"] for r in practice} == set(range(32))
    assert {r["context"] for r in held} == set(range(32, 48))
    assert Counter(r["frame"] for r in practice) == {0: 256, 1: 256}
    assert Counter(r["frame"] for r in held) == {0: 64, 1: 64, 2: 128}


def test_question_selects_one_line_and_swapping_changes_the_key():
    for held in (False, True):
        rows = list(examples(held=held))
        for start in range(0, len(rows), 8):
            block = rows[start:start + 8]
            assert len({(r["context"], r["frame"]) for r in block}) == 1
            subjects = NAMES[block[0]["context"]].split()[:2]
            for r in block:
                a, b, question, tag = r["prompt"].splitlines()
                assert tag == "Answer:" and question.startswith("Question: ")
                subject, = [s for s in subjects if s in question]
                support, = [s for s in (a, b) if subject in s]
                other = b if support == a else a
                assert subject == subjects[r["who"]]
                assert r["answer"] in support and r["answer"] not in other + question
                assert r["foil"] in other and r["foil"] not in support + question
                swap = block[(1 - r["swap"]) * 4 + 2 * r["reverse"] + r["who"]]
                assert swap["prompt"].splitlines()[2] == question and swap["answer"] == r["foil"]
                reverse = block[4 * r["swap"] + 2 * (1 - r["reverse"]) + r["who"]]
                assert reverse["prompt"].splitlines() == [b, a, question, tag]
                assert reverse["answer"] == r["answer"]
            for x, y in zip(block[::2], block[1::2], strict=True):
                assert x["prompt"].splitlines()[:2] == y["prompt"].splitlines()[:2]
                assert x["foil"] == y["answer"]


def test_answer_starts_on_last_prompt_input_and_ends_with_klm_eos():
    class Tokens:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            self.text = text
            return SimpleNamespace(ids=[4, 5] if text.endswith(":") else [4, 5, 6, 7, 8])

        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return self.text

    planes, stats = practice_rows(Tokens())
    assert planes.shape == (512, 5, 512)
    assert planes[0, :, :6].tolist() == [
        [4, 5, 6, 7, 8, 0], [5, 6, 7, 8, 2, 0], [0, 0, 0, 0, 0, -1],
        [0, 1, 2, 3, 4, 0], [0, 1, 1, 1, 1, 0]]
    assert stats["reply_targets"] == 2048 and stats["eos_targets"] == stats["prompt_targets"] == 512
    assert np.all(planes[:, 4].reshape(64, -1).sum(1) == 32)
    assert not planes[:, 4, 5:].any()


def test_protect_vocabulary_boundary():
    klm = VOCABS["klm4k"]
    cfg = dict(study="s1-reply", variant="evidence",
               data=dict(packing=EVIDENCE, tokenizer="klm4k", tokenizer_sha256=klm.sha256),
               env=dict(T64_DENSE_ARCH="s1", T64_VOCAB_SIZE=str(klm.size)))
    assert vocabulary(cfg) == klm
    for bad in (dict(cfg, variant="qa2"), dict(cfg, study="n1-compass"),
                dict(cfg, data=dict(cfg["data"], tokenizer="pyra16k")),
                dict(cfg, env=dict(cfg["env"], T64_VOCAB_SIZE="2048"))):
        with pytest.raises(ValueError):
            vocabulary(bad)
