"""V10 service, lifetime and negative controls."""
from dataclasses import replace

import pytest

from . import l1_refine as R
from .test_l1_chain import validate


def test_service_binding():
    assert R.resident_work()==(3*512*128,106944,126)
    assert R.CAL["training"]==["wl1"] and R.CAL["repeat"]=="wl2"
    for mode,ops in R.CAL["cells"].items():
        assert set(ops)==set(R.ORDERS)
        for op in R.ORDERS:
            for key in ("u1","u2"):
                assert (ops[op][key]>0)==(op!="recorded")
    for c in (R.C.defaults(56),replace(R.C.defaults(),pi_factor=1.01)):
        with pytest.raises(ValueError):
            R.simulate(c)
    for arg in ("recorded","late","under_gate"):
        with pytest.raises(ValueError):
            R.simulate(order=arg)


@pytest.mark.parametrize("split",[False,True])
@pytest.mark.parametrize("arithmetic",["exact","fold16"])
def test_pair_cost(split,arithmetic):
    cost={}
    for order in R.ORDERS:
        s,g=R.pair(split=split,arithmetic=arithmetic,order=order)
        t=validate(s,g)
        assert g.counts["weight_pi"]==792576 and g.counts["requests"]==12+int(split)
        assert g.counts["projection_mac"]==1572864+393216*(order!="recorded")
        assert g.counts["refine_dmas"]==252*(order!="recorded")
        assert g.counts["refine_sp_bytes"]==213888*(order!="recorded")
        assert t["p0.A.e0.gate.0.pack"].end<=t["p0.A.e0.gate.1.pi_issue"].start
        assert 34*R.T.MS<s.makespan_ticks<37*R.T.MS
        cost[order]=s.makespan_ticks
    assert cost["under_up"]<cost["front"]


@pytest.mark.parametrize("split",[False,True])
@pytest.mark.parametrize("stress",[False,True])
def test_f128_residency(split,stress):
    runs={}
    cfg=R.C.defaults(96,200,stress)
    for op in ("front","under_up"):
        out,s,g=R.simulate(cfg,split=split,order=op)
        spans=validate(s,g)
        assert out["traffic"]["projection_mac"]==52494336
        assert out["traffic"]["weight_pi"]==13737984
        assert out["traffic"]["requests"]==204+15*split
        assert out["traffic"]["refine_sp_bytes"]==3208320
        assert out["traffic"]["refine_dmas"]==3780
        assert out["traffic"]["refine_commands"]==90
        assert out["allocation"]["rdram_margin"]==4216-1160*split
        assert R.CAL["source"]==out["chain"]["live_calibration"]
        for site in g.program.core:
            name=site.tag+"."
            def at(x):return spans[name+x]
            u1,u2=at("micro0.live"),at("micro1.live")
            assert u1.end<=u2.start
            assert at("e0.gate.0.pi_issue").end<=u1.start
            assert u1.end<=at("e0.gate.0.pack").start
            assert u2.end<=at("e0.up.0.pack").start
            assert at("e0.gate.0.pack").end<=at("e0.gate.1.pi_issue").start
            for v in ("micro0","micro1"):
                assert g.labels[name+v+".live"]["arithmetic"]=="exact"
                assert at(v+".stream").end<=at(v+".done").end
            if op=="under_up":
                assert at("e0.gate.1.done").end<=u2.start
                for k in ("gate","up"):
                    assert at("e0."+k+".0.pi").end>=at("e0."+k+".0.pack").end
            else:
                assert u2.end<=at("e0.gate.0.pack").start
        runs[op]=out
    assert runs["front"]["wall_ms"]>runs["under_up"]["wall_ms"]
    for key in ("traffic","allocation"):
        assert runs["front"][key]==runs["under_up"][key]
