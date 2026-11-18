import pytest

from experiments.g2b_sft_design.retro_run.d640.audit_story_general_retention import (
    FAMILIES, PARENT, audit, exact_upper,
)


def fixture():
    pins = dict(parent=PARENT, control="2"*64, story="3"*64)
    frozen = dict(training_seed=11, checkpoint_sha256=pins, panel_sha256="4"*64, sampler_receipt_sha256="5"*64, items=[])
    scores = dict(assignment_sha256="6"*64, ratings={})
    for f in FAMILIES:
        for i in range(20):
            rid = f"{f}:{i}"
            frozen["items"].append(dict(id=rid, family=f, order=["story", "parent", "control"]))
            scores["ratings"][rid] = dict(A=True, B=True, C=True)
    return frozen, scores


def test_exact_capacity_with_no_losses():
    assert exact_upper(0, 0) is None
    assert exact_upper(0, 71) > .05
    assert exact_upper(0, 72) < .05
    assert exact_upper(1, 1) == 1
    assert exact_upper(0, 72) == pytest.approx(1 - .025**(1/72))


def test_gains_cannot_cancel_regressions():
    a, b = fixture()
    for item in a["items"][:10]:
        b["ratings"][item["id"]] = dict(A=False, B=True, C=True)
    for item in a["items"][-20:]:
        b["ratings"][item["id"]] = dict(A=True, B=False, C=True)
    r = audit(a, b, "6"*64)
    assert not r["passes_proposed_aggregate_margin"]
    assert r["comparisons"]["parent"]["gained_anchor_incorrect"] == 20
    assert r["comparisons"]["parent"]["lost_anchor_correct"] == 10


def test_zero_anchor_correct_is_not_retained():
    a, b = fixture()
    for r in b["ratings"].values():
        r["B"] = False
    report = audit(a, b, "6"*64)
    assert report["comparisons"]["parent"]["upper_97_5_loss_fraction"] is None
    assert report["comparisons"]["control"]["within_proposed_margin"]
    assert not report["passes_proposed_aggregate_margin"]


def test_permuted_slots_and_gate_limits():
    a, b = fixture()
    a["items"][0]["order"] = ["control", "story", "parent"]
    report = audit(a, b, "6"*64)
    assert report["passes_proposed_aggregate_margin"]
    assert not report["model_provenance_or_promotion_verified"]


@pytest.mark.parametrize("bad", ["assignment", "bool", "missing", "duplicate", "family", "parent", "seed"])
def test_rejects_incomplete_protocol(bad):
    a, b = fixture()
    rid = a["items"][0]["id"]
    if bad == "assignment":
        b["assignment_sha256"] = "7"*64
    elif bad == "bool":
        b["ratings"][rid]["A"] = 1
    elif bad == "missing":
        b["ratings"].pop(rid)
    elif bad == "duplicate":
        a["items"][1]["id"] = rid
    elif bad == "parent":
        a["checkpoint_sha256"]["parent"] = "1"*64
    elif bad == "seed":
        a["training_seed"] = True
    else:
        a["items"][0]["family"] = FAMILIES[1]
    with pytest.raises(ValueError):
        audit(a, b, "6"*64)
