import json

from codesign.tools.score_w6_predictions_v1 import MEAS, PRED, delta_forecast, grade, score, totals


def test_interval_edges_and_interval_score():
    assert grade(10, 8, 12, 12)["verdict"] == "HIT"
    assert grade(10, 8, 12, 8)["verdict"] == "HIT"
    r = grade(10, 8, 12, 12.5)
    assert r["verdict"] == "MISS" and r["rule"] == "R1"
    assert abs(r["is_norm"] - ((4 + 10 * 0.5) / 12.5)) < 1e-12
    assert abs(grade(10, 8, 12, 10)["is_norm"] - 4 / 10) < 1e-12


def test_point_only_rule_10_percent():
    assert grade(100, None, None, 110)["verdict"] == "HIT"
    assert grade(100, None, None, 112)["verdict"] == "MISS"
    assert grade(100, None, None, 110)["is_norm"] is None


def test_null_is_excluded_not_miss():
    assert grade(None, None, None, 5) is None
    pred = {"ids": {"x": {"q5": {k: {"point": None, "lo": None, "hi": None} for k in ("CTRL", "P1", "P2", "P3", "P5", "P6")},
                          "p4": {}, "q2": {"all_null": True}}}}
    meas = json.loads(MEAS.read_text())
    rows = score(pred, meas)
    assert all(r["verdict"] == "NULL" for r in rows if r["group"] in ("absolute", "delta"))
    t = totals(rows)["x"]
    assert t["absolute"] == {"hits": 0, "scored": 0} and t["mean_is_q5_ms"] is None


def test_delta_forms():
    q5 = {"CTRL": {"point": 430, "lo": 420, "hi": 440}, "P1": {"point": 420, "lo": 410, "hi": 430}}
    assert delta_forecast(q5, "P1") == (-10, None, None)
    q5d = {"CTRL": {"point": 430, "lo": 420, "hi": 440}, "P1": {"point": -18, "lo": -28, "hi": -6, "form": "delta_vs_ctrl"}}
    assert delta_forecast(q5d, "P1") == (-18, -28, -6)


def test_committed_files_known_verdicts():
    rows = score(json.loads(PRED.read_text()), json.loads(MEAS.read_text()))
    got = {(r["id"], r["group"], r["item"]): r for r in rows}
    # lead prior: P1 -18 [-28,-6] vs measured saving -5.9 -> MISS; P2 -33 [-48,-15] vs -32.1 -> HIT
    assert got[("lead_prior", "delta", "P1 saving")]["verdict"] == "MISS"
    assert got[("lead_prior", "delta", "P2 saving")]["verdict"] == "HIT"
    assert got[("lead_prior", "absolute", "P5")]["measured"] == 469.97
    assert got[("lead_prior", "absolute", "P5")]["verdict"] == "HIT"
    # delta-form answer: absolute P1 = 432-18 = 414 [404, 426] vs 423.7 -> HIT
    assert got[("lead_prior", "absolute", "P1")]["verdict"] == "HIT"
    # C: P3 447 [438,461] vs 646.8 MISS; G P3 655 [615,700] HIT
    assert got[("C", "absolute", "P3")]["verdict"] == "MISS"
    assert got[("G", "absolute", "P3")]["verdict"] == "HIT"
    # Q2 C5 dNLL measured -0.0108: C [-0.033,-0.005] HIT; F [-0.025,-0.005] HIT; lead prior null
    assert got[("C", "q2", "C5 dNLL")]["verdict"] == "HIT"
    assert got[("H", "q2", "C5 dMC600")]["verdict"] == "MISS"
    assert got[("lead_prior", "q2", "C5")]["verdict"] == "NULL"
    # R|Cm sensitivity row is not counted
    assert got[("C", "p4", "R|Cm (v3 sensitivity)")]["counted"] is False
