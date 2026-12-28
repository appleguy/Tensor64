from collections import Counter
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.evidence_practice import FRAMES, NAMES, digest, examples, transfer_answers
from n1data.matched import COMPASS, COMPASS_TURNS, EVIDENCE, MEGATRON, SHORT_TURNS, VOCABS, vocabulary
from training.evidence import mixed_examples, practice_rows, short_rows


def test_short_turns_use_the_original_prompt_and_supervise_only_reply_and_stop():
    class Tokens:
        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=[ord(c) for c in text])

        def decode(self, ids, skip_special_tokens):
            return "".join(map(chr, ids))

    def stream(n, answer):
        return b"\n".join(json.dumps(dict(prompt=f"Question: Pick {i}\nAnswer:", reply=answer)).encode()
                          for i in range(n))

    payload = stream(8, " Oak")
    planes, facts = short_rows(Tokens(), payload, digest(payload))
    assert facts["reply_targets"] == 40 and facts["eos_targets"] == 8
    x, y, seg, pos, mask = planes[0]
    assert y[mask == 1].tolist() == [32, 79, 97, 107, 2]
    assert x[mask == 1].tolist() == [58, 32, 79, 97, 107]
    assert facts["max_positions"] == len("Question: Pick 0\nAnswer: Oak") + 1
    native, totals = short_rows(Tokens(), payload, digest(payload), vocab=COMPASS)
    assert np.array_equal(native[:, (0, 2, 3, 4)], planes[:, (0, 2, 3, 4)])
    assert native[0, 1][mask == 1].tolist() == [32, 79, 97, 107, 0]
    assert totals["reply_targets"] == facts["reply_targets"]
    assert np.all(seg[mask == 1] == 0)
    with pytest.raises(ValueError, match="stream"):
        short_rows(Tokens(), payload, "different")
    for invalid in (stream(7, " Oak"), stream(8, " "), stream(8, " X" * 80)):
        with pytest.raises(ValueError):
            short_rows(Tokens(), invalid, digest(invalid))


@pytest.mark.parametrize(("panel", "position"), [
    ("FULL_SPAN", "near"), ("FRONT_SPAN", "earlier"), ("SHORT_SPAN", "later"),
])
def test_supported_long_span_is_not_a_missing_fact_pair(monkeypatch, panel, position):
    from experiments import evidence_practice as scorer

    payload = json.dumps(dict(id="near", prompt="where", answer="here",
                              assignment=0, position=position)).encode()
    monkeypatch.setattr(scorer, panel, digest(payload))

    def first_line(prompts, cap):
        assert prompts == ["where"] and cap == 12
        return [dict(text="here", tokens=[83], stop=2, reason="eos")]

    length = 35 if panel == "SHORT_SPAN" else 115
    lm = SimpleNamespace(tok_encode=lambda text: range(length), first_line=first_line)
    reply = transfer_answers(lm, payload, digest(payload), cap=12)["records"][0]
    assert reply["length"] == 2 and reply["position"] == position
    with pytest.raises(ValueError, match="12-token"):
        transfer_answers(lm, payload, digest(payload), cap=40)


def test_prose_transfer_counts_terminal_and_holds_out_answers():
    payload = b"\n".join(json.dumps(dict(context=i // 4, subject=(i // 2) % 2, swap=i % 2,
                                         id=str(i), prompt=f"read {i}", answer="oak", foil="pine")).encode()
                         for i in range(64))

    class Model:
        def tok_encode(self, text):
            return range(88)

        def first_line(self, prompts, cap):
            assert cap == 40 and prompts == [f"read {i}" for i in range(64)]
            return [dict(text="elm", tokens=[83, 4], stop=2, reason="eos") for _ in prompts]

    lm = Model()
    result = transfer_answers(lm, payload, digest(payload))
    assert result["generated"] == 64 and result["records"][0]["id"] == "0"
    assert all(r["length"] == 3 and r["prompt_tokens"] == 88 for r in result["records"])
    lm.tok_encode = lambda text: range(89)
    with pytest.raises(ValueError, match="128"):
        transfer_answers(lm, payload, digest(payload))


def test_ordinary_request_pairs():
    from unittest.mock import patch
    from experiments import evidence_practice as panel
    payload = "".join(f"v32-e{i:02d}-{s}\tWrite it {i}{s}.\tprivate rubric\n"
                      for i in range(16) for s in "ab").encode()

    class Model:
        def tok_encode(self, text):
            return range(21)

        def first_line(self, prompts, cap):
            assert cap == 40 and prompts == [f"Question: Write it {i}{s}.\nAnswer:"
                                            for i in range(16) for s in "ab"]
            return [dict(text="reply", tokens=[7], stop=2, reason="eos") for _ in prompts]

    with patch.object(panel, "VISITOR32", digest(payload)):
        result = transfer_answers(Model(), payload, digest(payload))
    assert result["generated"] == 32 and "rubric" not in json.dumps(result)
    assert result["records"][0]["id"] == "v32-e00-a"
    with pytest.raises(ValueError, match="pairs"):
        panel.visitor_prompts(payload.replace(b"e00-a", b"e00-b"))


def test_same_passage_supports_only_two_of_four_questions():
    rows = []
    for b, assignment, order, subject, role in product(range(16), range(2), range(2), range(2), range(2)):
        i = len(rows)
        answer = ("cedar", "oak")[role] if subject == role ^ assignment else None
        rows.append(dict(id=str(i), base=b, assignment=assignment, order=order, subject=subject,
                         role=role, prompt=f"read {i}", answer=answer))

    class Model:
        def tok_encode(self, text):
            return range(88)

        def first_line(self, prompts, cap):
            assert prompts == [f"read {i}" for i in range(256)] and cap == 40
            return [dict(text="Unknown", tokens=[11], stop=2, reason="eos") for _ in prompts]

    def score(data):
        payload = b"\n".join(json.dumps(r).encode() for r in data)
        return transfer_answers(Model(), payload, digest(payload))

    result = score(rows)
    assert result["generated"] == 256
    assert sum(r["answer"] is None for r in result["records"]) == 128
    assert all(r["length"] == 2 and r["text"] == "Unknown" for r in result["records"])
    for change in (dict(answer=None), dict(answer="elm"), dict(answer="Unknown"),
                   dict(prompt="read 1"), dict(id="1"), dict(subject=1)):
        with pytest.raises(ValueError):
            score([dict(rows[0], **change), *rows[1:]])
    with pytest.raises(ValueError):
        score(rows[:-1])


def test_compass_lookup_requires_the_native_parent_or_reply_encoding():
    cfg = dict(env={"T64_DENSE_ARCH": "s1"}, data=dict(packing=MEGATRON))
    assert vocabulary(cfg) is None and vocabulary(cfg, compass=True) == COMPASS
    cfg.update(study="s1-reply", variant="compass-turns",
               data=dict(packing=COMPASS_TURNS, tokenizer="compass", tokenizer_sha256=COMPASS.sha256))
    assert vocabulary(cfg, compass=True) == COMPASS
    cfg["data"]["tokenizer_sha256"] = VOCABS["klm4k"].sha256
    with pytest.raises(ValueError):
        vocabulary(cfg, compass=True)
    cfg["data"]["tokenizer_sha256"] = COMPASS.sha256
    cfg["env"]["T64_VOCAB_SIZE"] = "4100"
    with pytest.raises(ValueError):
        vocabulary(cfg, compass=True)


@pytest.mark.parametrize("bases, longest, cap", [(8, 92, 36), (16, 89, 39)])
def test_native_panel_budget_is_shared_and_includes_the_stop(bases, longest, cap):
    rows = [dict(id=str(i), base=b, assignment=a, order=o, subject=s, role=r,
                 prompt=f"prompt {i}", answer=("oak", "cedar")[r] if s == a ^ r else None)
            for i, (b, a, o, s, r) in enumerate(product(range(bases), *([range(2)] * 4)))]
    payload = b"\n".join(json.dumps(r).encode() for r in rows)

    def generate(prompts, cap):
        assert prompts == [r["prompt"] for r in rows] and cap == 128 - longest
        return [dict(text="x", tokens=[1] * (cap - 1), stop=0, reason="eos") for _ in rows]

    lm = SimpleNamespace(first_line=generate, tok_encode=lambda s: range(longest if s == "prompt 3" else 40))
    result = transfer_answers(lm, payload, digest(payload), fit_cap=True)
    assert result["cap"] == cap and result["generated"] == bases * 16
    assert max(r["length"] + r["prompt_tokens"] for r in result["records"]) == 128
    with pytest.raises(ValueError, match="128"):
        transfer_answers(lm, payload, digest(payload), fit_cap=True, cap=cap + 1)
    lm.tok_encode = lambda _: range(65)
    shorter = transfer_answers(lm, payload, digest(payload), fit_cap=True, cap=cap)
    assert shorter["cap"] == cap
    assert all(r["length"] == cap and r["prompt_tokens"] == 65 for r in shorter["records"])
    lm.tok_encode = lambda _: range(128)
    with pytest.raises(ValueError, match="128"):
        transfer_answers(lm, payload, digest(payload), fit_cap=True)


def test_mixed_updates_balance_the_questions_and_preserve_held_names():
    rows = list(mixed_examples())
    assert len(rows) == 4096 and rows == list(mixed_examples())
    held = {name for group in NAMES[32:] for name in group.split()}
    assert all(not held.intersection(row["prompt"].split()) and row["frame"] != 2 for row in rows)
    with pytest.raises(ValueError):
        list(examples(held=True, training_names=NAMES[:32]))
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        assert len({r["context"] for r in batch}) == 4
        assert len({r["answer"] for r in batch}) == 8
        for a, b in zip(batch[::2], batch[1::2], strict=True):
            assert a["prompt"].splitlines()[:2] == b["prompt"].splitlines()[:2]
            assert (a["answer"], a["foil"]) == (b["foil"], b["answer"])
    for start in range(0, len(rows), 512):
        assert len({r["prompt"] for r in rows[start:start + 512]}) == 512


def test_first_difference_preserves_inputs_and_handles_unequal_prompt_lengths():
    labels = [name for group in NAMES[:32] for name in group.split()[2:]]

    class Tokens:
        def encode(self, text, add_special_tokens):
            self.text = text
            prefix, _, answer = text.partition("Answer:")
            ids = [4] * (len(prefix) % 5 + 1)
            if answer:
                k = labels.index(answer.strip())
                ids.extend([5, 6 + k // 16, 22 + k])
            return SimpleNamespace(ids=ids)

        def decode(self, ids, skip_special_tokens):
            return self.text

    plain, control = practice_rows(Tokens(), "mixed")
    ranked, treatment = practice_rows(Tokens(), "rank")
    assert np.array_equal(plain, ranked[:, :5])
    assert control["train_sha"] == treatment["train_sha"]
    assert control["reply_targets"] == treatment["reply_targets"] == 16384
    assert "foil_sha256" in treatment and "foil_sha256" not in control
    assert (np.count_nonzero(ranked[:, 5], axis=1) == 1).all()
    for i, row in enumerate(ranked):
        own, other = (r[1, r[4] == 1] for r in (row, ranked[i ^ 1]))
        k = np.flatnonzero(own != other)[0]
        assert k in (1, 2)
        assert row[5, row[4].argmax() + k] == other[k]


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
    short = dict(cfg, variant="short-turns", data=dict(cfg["data"], packing=SHORT_TURNS))
    assert vocabulary(short) == klm
    with pytest.raises(ValueError):
        vocabulary(dict(short, variant="evidence"))
    for bad in (dict(cfg, variant="qa2"), dict(cfg, study="n1-compass"),
                dict(cfg, data=dict(cfg["data"], tokenizer="pyra16k")),
                dict(cfg, env=dict(cfg["env"], T64_VOCAB_SIZE="2048"))):
        with pytest.raises(ValueError):
            vocabulary(bad)
