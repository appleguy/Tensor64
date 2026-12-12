"""Keep prefix geometry separate from image-wide bridge comparisons."""
from dataclasses import replace

import pytest

from . import l1_gqa_bridge as B
from .calibrate_l1_gqa_bridge import service

M = B.M
BASE = M.G.R.C.defaults()


def test_compact_tile_staircase_and_command_floor():
    for length in range(1,129):
        t = (length+7)//8
        assert M.transfer(length, compact=True, launches=6) == (
            256 + 4*(256+512*t+64*t + 512+64*length+512), 54+4*t)
        assert M.transfer(length, compact=False, launches=6) == (75008,118)
    assert M.transfer(128, compact=True, launches=8) == (75008,120)
    for invalid in (0, 129, 1.5, True):
        with pytest.raises(ValueError):
            M.transfer(invalid, compact=True, launches=6)


def test_same_rom_cpu_ablation():
    for burst in (False,True):
        rows = {k:B.simulate(path=k,burst=burst)[0] for k in B.PATHS}
        for r in rows.values():
            assert r["allocation"] == rows["scalar"]["allocation"]
            assert r["traffic"] == rows["scalar"]["traffic"]
            assert r["attention"]["case_samples"] == 48
            assert not r["attention"]["stress_fixture"]
            assert r["traffic"]["weight_pi"] == 13737984
            assert r["traffic"]["attention_sp_bytes"] == 1575168
        assert rows["both"]["ticks"] < rows["scalar"]["ticks"]


@pytest.mark.parametrize("n",[1,8,9,127,128])
def test_one_prefix(n):
    c = replace(BASE,positions=n)
    fixed,s,_ = B.simulate(c,path="prefix_fixed")
    trim,s,g = B.simulate(c,path="prefix_trim")
    assert fixed["allocation"] == trim["allocation"] == B.simulate()[0]["allocation"]
    tr = trim["traffic"]
    assert tr["weight_pi"] == fixed["traffic"]["weight_pi"]
    assert tr["attention_sp_bytes"] <= fixed["traffic"]["attention_sp_bytes"]
    assert tr["attention_sp_bytes"] == 21*M.transfer(n,compact=True,launches=6)[0]
    assert tr["attention_dmas"] == 21*(54+4*((n+7)//8))
    assert tr["kv_appends"] == 18 and tr["kv_pairs"] == 84
    assert trim["attention"]["stress_fixture"] == (n % 4 == 0)
    for meta in g.labels.values():
        if meta["stage"] in ("kv_append","attention") and "slot" in meta:
            assert meta["positions"] == n


def test_separation():
    c = replace(BASE, positions=64)
    for fn in (M.simulate,B.simulate,M.G.simulate):
        with pytest.raises(ValueError):
            fn(c)
    for path in ("double","",None):
        with pytest.raises(ValueError):
            B.simulate(path=path)
    with pytest.raises(ValueError):
        B.simulate(replace(BASE,contention=True),burst=True)
    p = dict(send=5,wait=4,bridge=3,finish=1,issue=2,drain=6,total=21,pi_status=8,launches=6)
    assert service(p)==13
    for entry in (dict(pi_status=12),dict(launches=8),dict(total=22)):
        with pytest.raises(ValueError):
            service({**p,**entry})
