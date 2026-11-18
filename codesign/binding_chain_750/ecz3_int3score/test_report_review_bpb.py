import json

import pytest

from codesign.binding_chain_750.ecz3_int3score.report_review_bpb import verify_pairing


def write_rows(path, values, **fields):
    path.write_text("".join(json.dumps({"id": v, **fields}) + "\n" for v in values))


@pytest.fixture
def paired(tmp_path):
    fixed = [f"f{i}" for i in range(95)]
    panel = [f"p{i}" for i in range(391)]
    scores = [tmp_path / v / "score" for v in ("base", "candidate")]
    for score in scores:
        score.mkdir(parents=True)
        sets = score.parent / "sets"
        sets.mkdir()
        write_rows(sets / "fixed95.jsonl", fixed, answer="a")
        write_rows(sets / "panel391_ids.jsonl", panel, answer="b")
        write_rows(sets / "heldout200_ids.jsonl", fixed + panel[:105])
        write_rows(score / "train_rows.jsonl", fixed)
        write_rows(score / "heldout_rows.jsonl", panel)
    return *scores, fixed, panel


def test_exact_sets_accept_reordered_rows(paired):
    base, candidate, _, panel = paired
    write_rows(candidate / "heldout_rows.jsonl", panel[::-1])
    verify_pairing(base, candidate)


def test_equal_counts_with_wrong_ids_rejected(paired):
    base, candidate, fixed, _ = paired
    write_rows(candidate / "train_rows.jsonl", fixed[:-1] + ["other"])
    with pytest.raises(ValueError, match="scored IDs do not match"):
        verify_pairing(base, candidate)


def test_duplicate_row_rejected(paired):
    base, candidate, fixed, _ = paired
    write_rows(candidate / "train_rows.jsonl", fixed[:-1] + fixed[:1])
    with pytest.raises(ValueError, match="unique"):
        verify_pairing(base, candidate)


def test_same_ids_changed_answer_bytes_rejected(paired):
    base, candidate, fixed, _ = paired
    write_rows(candidate.parent / "sets" / "fixed95.jsonl", fixed, answer="changed")
    with pytest.raises(ValueError, match="review inputs differ"):
        verify_pairing(base, candidate)
