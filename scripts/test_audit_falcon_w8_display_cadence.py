from copy import deepcopy
from fractions import Fraction

import pytest

from scripts.audit_falcon_w8_display_cadence import brackets, summary


def fixture():
    probe = dict(streams=[{"time_base": "1/60"}],
                 frames=[{"pts": i} for i in range(2000)])
    rows = [dict(before=i*48, first=i*48+1, before_phase=("BOOT" if i == 0 else "PREFILL" if i == 1 else "DECODE"),
                 before_count=i-1 if i else None, phase="DECODE" if i else "PREFILL", count=i)
            for i in range(33)]
    return probe, rows


def test_frame_bounds_and_tight_mean():
    p, r = fixture()
    edges = brackets(p, r)
    assert edges[0] == (Fraction(0), Fraction(1, 60))
    got = summary(edges, dict(steady_intervals_ticks=[1]*31, steady_mean_ms_nominal=0))
    assert got["visible_intervals_certainly_above_750_ms"] == 31
    lo, hi = got["visible_steady_mean_ms_bounds"]
    assert lo == pytest.approx(800-1000/60/31)
    assert hi == pytest.approx(800+1000/60/31)
    assert got["physical_admission_or_origin_verified"] is False


@pytest.mark.parametrize("mutate", ["skip-count", "dropped-middle", "wrong-phase", "nonadjacent", "nonmonotone", "missing-pts"])
def test_rejects_weak_external_capture(mutate):
    p, r = fixture()
    if mutate == "skip-count":
        r.pop(19)
    elif mutate == "dropped-middle":
        for row in p["frames"][51:]:
            row["pts"] += 10
    elif mutate == "wrong-phase":
        r[-1]["phase"] = "DONE"
    elif mutate == "nonadjacent":
        r[2]["first"] += 1
    elif mutate == "missing-pts":
        p["frames"][31].pop("pts")
    else:
        p["frames"][31] = deepcopy(p["frames"][30])
    with pytest.raises(ValueError):
        brackets(p, r)
