"""Reconcile physical panel counts with the typed R1 prompt."""
import pytest
from . import l1_rsp as R
from . import l1_tick as T
from .l1_r1 import Policy, simulate as legacy


def test_transfer_is_per_command():
    assert R.transfer(32, 3) == (273088,294)
    assert R.transfer(32, 1) == (269888,290)
    assert R.transfer(9)[0]+R.transfer(7)[0] == R.transfer(16, 2)[0]
    for pair in ((1,2),(0,0),(1,-1)):
        with pytest.raises(ValueError):
            R.transfer(*pair)


@pytest.mark.parametrize("width", [64,128])
def test_fusion_contract(width):
    base=legacy(refinement=width)[0]
    reuse=R.simulate(path="reuse",refinement=width)[0]
    fused,s,g=R.simulate(path="fused",refinement=width)
    t=fused["traffic"]
    assert t["resident_qkv"]==16 and t["fallback_qkv"]==2
    assert t["qkv_launches"]==16 and reuse["traffic"]["qkv_launches"]==48
    assert t["gemv_dmas"]==reuse["traffic"]["gemv_dmas"]-16*4
    assert t["gemv_sp_bytes"]==reuse["traffic"]["gemv_sp_bytes"]-16*3200
    assert base["allocation"]==fused["allocation"]==reuse["allocation"]
    for k in ("requests","weight_pi","attention_sp_bytes","kv_write_range","projection_mac","imem_bytes"):
        assert t[k]==reuse["traffic"][k]==base["traffic"][k]
    assert fused["ticks"] < reuse["ticks"]
    spans={s.name:s for s in s.spans}
    assert len([v for v in g.labels.values() if v["stage"]=="rope_kv"])==18
    for v in g.program.visits:
        tag=v.tag
        if tag+".qkv.rsp" in spans:
            assert spans[tag+".norm1"].end <= spans[tag+".qkv.rsp"].start
            assert spans[tag+".qkv.out"].end <= spans[tag+".append"].start
        else:
            assert tag in ("stem1","coda")
        if v.reads==2:
            assert tag+".read.qkv.rsp" not in spans
            assert tag+".read.q.0.rsp" in spans and tag+".read.append" not in spans


def test_policy_and_precision():
    kw=dict(policy=Policy(letters="A",hits=("p2.A.e0",)))
    a,s,g=R.simulate(**kw)
    assert a["traffic"]["resident_qkv"]==15 and a["traffic"]["weight_pi"]==13737984
    assert "stem0.qkv.rsp" not in g.labels
    assert R.simulate(extra_prep=True,**kw)[0]["ticks"]>a["ticks"]
    assert R.simulate(math="fold16",**kw)[0]["ticks"]<a["ticks"]
    with pytest.raises(ValueError):
        R.simulate(path="naive")
    with pytest.raises(ValueError):
        R.simulate(T.Config(shape="deep512",adapters="both",cpu_factor=.5))
