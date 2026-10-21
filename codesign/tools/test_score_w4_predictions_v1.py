import json

from codesign.tools.score_w4_predictions_v1 import EVID, PRED, int2, interval, per_row, score


def test_interval_and_point_only_rules():
    assert interval([1.0, 0.5, 1.5], 1.2)[0] == "HIT"
    assert interval([1.0, 0.5, 1.5], 1.6)[0] == "MISS"
    assert interval([100.0, None, None], 109.0)[0] == "HIT"
    assert interval([100.0, None, None], 120.0)[0] == "MISS"


def test_direction_rules_for_no_gain_kernels():
    assert per_row([126, 120, 140], 120.7)[:2] == ("HIT", "HIT")
    assert per_row([150, 128, 185], 120.7)[:2] == ("MISS", "MISS")
    assert int2([125, 95, 160], 120.7)[:2] == ("HIT", "HIT")
    assert int2([240, 150, 330], 120.7)[:2] == ("MISS", "MISS")


def test_committed_files_score_known_items():
    rows = score(json.loads(PRED.read_text()), json.loads(EVID.read_text()))
    got = {(item, r): v for item, r, v, _ in rows}
    assert got[("Q2 C5 dNLL @2.8B", "glm_full")] == "HIT"
    assert got[("Q7 C3_pingpong_plus_SD", "sol")] == "MISS"
    assert got[("Q1 CPU+RSP overlap saving", "glm_flash")] == "MISS"
    assert got[("Q5c P(MoE beats dense @2.8B)", "fable")] == "PENDING"
