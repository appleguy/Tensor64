import pytest

from experiments.g2b_sft_design.retro_run.d640.score_archived_retention_development import (
    ARMS, joined_sample, sample,
)


def fixture():
    rows, key, ratings = [], [], []
    for i in range(60):
        for arm in ARMS:
            iid = f"{i}:{arm}"
            rows.append(dict(item_id=iid, question=f"Q {i}", reference=f"R {i}"))
            key.append(dict(item_id=iid, arm=arm, prompt_id=f"base-{i}"))
            ratings.append(dict(item_id=iid, grade="incorrect", reason="wrong answer"))
    chosen = sample(rows)
    ids = {r["item_id"] for r in chosen}
    return rows, chosen, key, [r for r in ratings if r["item_id"] in ids]


def test_sampling_by_question_all_arms_stable():
    rows, chosen, key, ratings = fixture()
    assert len(chosen) == 48
    # Within-question order follows the packet; the question set does not.
    assert {r["item_id"] for r in sample(reversed(rows))} == {r["item_id"] for r in chosen}
    assert sum(x["incorrect"] for x in joined_sample(chosen, key, ratings).values()) == 48


@pytest.mark.parametrize("bad", ["duplicate", "missing", "invalid", "rationale", "wrong-key"])
def test_no_incomplete_or_ambiguous_join(bad):
    _, chosen, key, ratings = fixture()
    if bad == "duplicate":
        ratings[1]["item_id"] = ratings[0]["item_id"]
    elif bad == "missing":
        ratings.pop()
    elif bad == "invalid":
        ratings[1]["grade"] = "unknown"
    elif bad == "rationale":
        ratings[1]["reason"] = " "
    else:
        next(r for r in key if r["item_id"] == chosen[0]["item_id"])["prompt_id"] += "wrong"
    with pytest.raises(ValueError):
        joined_sample(chosen, key, ratings)
