"""Calibrated transaction checks, including unchanged W4 and private history access."""
from dataclasses import replace

import pytest

from . import l1_gqa_group as M


def test_mixed_mode_compare():
    base = M.G.simulate()[0]
    cases = []
    for p in M.PATHS:
        a, sched, g = M.simulate(path=p)
        cases.append(a["ticks"])
        tr = a["traffic"]
        assert tr["kv_pairs"] == 84 and tr["kv_appends"] == 18
        assert tr["attention_dmas"] == (2478 if p == "double" else 2520)
        assert tr["attention_sp_bytes"] == 1575168
        assert tr["attention_launches"] == 21*(6 if p == "double" else 8)
        assert a["allocation"] == base["allocation"]
        for k in ("weight_pi", "requests", "imem_bytes"):
            assert tr[k] == base["traffic"][k]
        spans = {x.name:x for x in sched.spans}
        start = {meta["slot"]: spans[name].end for name,meta in g.labels.items()
                 if meta["stage"] == "kv_append"}
        assert len(start) == 18
        calls = [x for x in sched.spans if x.name.endswith(".group.service")]
        assert len(calls) == 21
        for x in calls:
            assert start[g.labels[x.name]["slot"]] <= x.start
            assert x.end - x.start == M.ceil(M.CAL["cases"][p]["service"])
    assert max(cases[1:]) < cases[0]


def test_group_stress():
    cfg = M.G.R.C.defaults()
    a = M.simulate(cfg,burst=True)[0]
    b = M.simulate(cfg)[0]
    assert a["ticks"] > b["ticks"] and a["traffic"] == b["traffic"]
    with pytest.raises(ValueError):
        M.simulate(replace(cfg,contention=True),burst=True)
    for opts in [dict(path="invalid"),dict(burst=1)]:
        with pytest.raises(ValueError):
            M.simulate(**opts)
