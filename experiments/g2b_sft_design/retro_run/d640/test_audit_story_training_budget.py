import random

import pytest

from experiments.g2b_sft_design.retro_run.d640 import audit_story_training_budget as audit


def batches(windows, bs, rng):
    windows = list(windows)
    rng.shuffle(windows)
    for i in range(0, len(windows) - bs + 1, bs):
        yield windows[i:i+bs]


def windows(labels):
    return [dict(id=str(i), labels=n, tokens=500, y=[9]*n + [audit.IGNORE]*(512-n))
            for i, n in enumerate(labels)]


def test_matches_completed_not_nominal_data():
    lengths = [23, 89, 56, 144, 240]
    report = audit.schedule(windows(lengths), batches, [1, 7], 2)
    assert report["nominal_labels"] == sum(lengths)
    for seed in (1, 7):
        rng = random.Random(seed)
        a, b = lengths.copy(), lengths.copy()
        rng.shuffle(a)
        rng.shuffle(b)
        row = report["seeds"][str(seed)]
        assert row["updates"] == 2
        assert row["dropped_labels"] == a[-1]+b[-1]
        assert row["labels"] == sum(lengths)*2-row["dropped_labels"]
        assert row["non_padding_positions"] == 4000


def test_same_updates_can_hide_an_exposure_delta():
    control = audit.schedule(windows([120]*4), batches, [1997], 1)
    clean = audit.schedule(windows([121]*4), batches, [1997], 1)
    assert audit.paired(control, clean) == {"1997": dict(updates=0, labels=4, non_padding_positions=0)}
    with pytest.raises(ValueError, match="seeds differ"):
        audit.paired(control, audit.schedule(windows([120]*4), batches, [1998], 1))


def test_rejects_bad_mask_duplicate_or_partial_only():
    pack = windows([120]*4)
    with pytest.raises(ValueError, match="label"):
        audit.schedule([dict(pack[0], labels=121), *pack[1:]], batches, [1], 1)
    with pytest.raises(ValueError, match="duplicate"):
        audit.schedule([pack[0], *pack[:3]], batches, [1], 1)
    with pytest.raises(ValueError, match="complete"):
        audit.schedule(pack[:3], batches, [1], 1)
