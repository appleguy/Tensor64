import copy

import pytest

from experiments.g2b_sft_design.retro_run.d640.audit_engram_order import INTERVENTION, audit_order


def fixture():
    row = {"id": "story", "text_tokens": 2, "on": {"text_nll": 2, "eos_nll": 0.2},
           "muted": {"text_nll": 6, "eos_nll": 0.5}}
    ref = dict(checkpoint="a", validation="b", tokenizer="c", rope_source="d",
               mode="equal", excluded_overlong=[], rows=[row])
    order = copy.deepcopy(ref)
    order["intervention"] = INTERVENTION
    order["rows"][0].update(without_2={"text_nll": 4, "eos_nll": 0.7},
                            without_3={"text_nll": 3, "eos_nll": 0.4})
    return ref, order


def audit(ref, order):
    return audit_order(ref, order, story_count=1, text_tokens=2)


def test_effects_distinguish_joint_and_conditional():
    result = audit(*fixture())
    skill = result["metrics"]["text_nll"]
    assert result["exact_controls"]
    assert skill["cross_entropy"] == dict(on=1., muted=3., without_2=2., without_3=1.5)
    assert skill["joint_benefit"] == 2
    assert skill["removal_penalty_2"] == 1 and skill["benefit_2_alone"] == 1.5
    assert skill["removal_penalty_3"] == .5 and skill["benefit_3_alone"] == 1
    assert skill["nonadditivity"] == -.5
    assert result["metrics"]["eos_nll"]["benefit_3_alone"] < 0


def test_reject_baseline_drift_even_when_aggregates_are_unchanged():
    ref, order = fixture()
    order["rows"][0]["on"]["text_nll"] += 1e-12
    with pytest.raises(ValueError, match="does not exactly reproduce"):
        audit(ref, order)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1, True])
def test_reject_invalid_intervention_loss(invalid):
    ref, order = fixture()
    order["rows"][0]["without_2"]["text_nll"] = invalid
    with pytest.raises(ValueError, match="invalid NLL"):
        audit(ref, order)


def test_reject_misbound_panel():
    ref, order = fixture()
    order["validation"] = "not-b"
    with pytest.raises(ValueError, match="changed held-out"):
        audit(ref, order)
