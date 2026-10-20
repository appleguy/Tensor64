import json
import random
from collections import Counter
from pathlib import Path

import pytest

from experiments.t64_quality import ifeval_lite_v1 as L
from experiments.t64_quality import build_ifeval_paraphrase_v1 as B


FIXTURE = Path(__file__).with_name("ifeval_en_paraphrase_v1.jsonl")
LITE = Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl")
EXT = Path(__file__).with_name("ifeval_en_ext_v1.jsonl")
TASK = "The quiet market reopened after rain."


@pytest.mark.parametrize(
    "iid,template",
    [(iid, template) for iid, templates in B.TEMPLATES.items() for template in templates],
)
def test_every_paraphrase_template_scores_handmade_pass_and_fail(iid, template):
    inst = B.instantiate(template, TASK)
    item = {
        "prompt": TASK + " " + inst["phrase"],
        "instruction_id_list": [iid],
        "kwargs": [inst["kwargs"]],
    }
    assert L.score(item, inst["compliant"])["strict"] == [True], (iid, template.phrase)
    assert L.score(item, inst["noncompliant"])["strict"] == [False], (iid, template.phrase)


def test_template_bank_covers_supported_mix():
    assert set(B.TEMPLATES) == L.SUPPORTED
    assert all(len(templates) >= 2 for templates in B.TEMPLATES.values())
    assert all(template.iid == iid for iid, templates in B.TEMPLATES.items() for template in templates)


def test_grouping_is_deterministic_and_preserves_lite_ext_mix():
    reference = B._target_type_counts(LITE, EXT)
    groups_a = B.group_types(reference, 200, random.Random(B.DEFAULT_SEED))
    groups_b = B.group_types(reference, 200, random.Random(B.DEFAULT_SEED))
    assert groups_a == groups_b
    assert len(groups_a) == 200
    assert all(1 <= len(group) <= 3 and len(group) == len(set(group)) for group in groups_a)
    assert Counter(iid for group in groups_a for iid in group) == reference


def test_fixture_shape_mix_and_english_filter():
    rows = [json.loads(line) for line in FIXTURE.open(encoding="utf-8") if line.strip()]
    assert len(rows) == 200
    assert len({row["id"] for row in rows}) == len(rows)
    assert all(row["id"].startswith("IFP-") for row in rows)
    assert len({row["prompt"] for row in rows}) == len(rows)
    filter_text, detector = B._filter_fn()
    for row in rows:
        assert len(row["instruction_id_list"]) == len(row["kwargs"])
        assert 1 <= len(row["instruction_id_list"]) <= 3
        assert set(row["instruction_id_list"]) <= L.SUPPORTED
        assert len(row["prompt"].split()) <= 70
        assert "http" not in row["prompt"].lower()
        assert all(ord(char) < 128 for char in row["prompt"])
        assert filter_text(row["prompt"], detector) is None
        assert all(L.feasible(iid, kwargs) for iid, kwargs in zip(row["instruction_id_list"], row["kwargs"]))
    observed = Counter(iid for row in rows for iid in row["instruction_id_list"])
    assert observed == B._target_type_counts(LITE, EXT)


def test_word_gram_helpers_use_word_boundaries():
    assert B.word_ngrams("One two three four five six seven eight nine", 8) == {
        ("one", "two", "three", "four", "five", "six", "seven", "eight"),
        ("two", "three", "four", "five", "six", "seven", "eight", "nine"),
    }
    assert B.fivegram_jaccard("one two three four five", "one two three four five") == 1.0

