import dataclasses

import numpy as np
import pytest

from trainer_core.l1.column_patch import ColumnPatch
from trainer_core.l1 import decoder, quant


def example():
    rng = np.random.default_rng(366)
    w = rng.normal(0,.035,size=(512,512)).astype(np.float32)
    q = quant.quantize_w4(w)
    return w, q, ColumnPatch.fit(2,13,(87,44),w,q.dequant())


def test_column_codec():
    w, q, patch = example()
    data = patch.encode()
    assert len(data)==1040
    restored = ColumnPatch.decode(data)
    assert restored.name=="core.2.down" and restored.columns==(44,87)
    assert np.array_equal(patch.pairs,restored.pairs)
    assert data == restored.encode()
    error = w[:,patch.columns].astype(float)-q.dequant()[:,patch.columns]
    assert np.max(np.abs(np.ldexp(error,patch.shift+6)-restored.pairs)) <= .5
    for j in (0,5,7,9,13,16,1039):
        corrupt = bytearray(data)
        corrupt[j] ^= 1
        with pytest.raises(ValueError):
            ColumnPatch.decode(bytes(corrupt))
    with pytest.raises(ValueError):
        ColumnPatch.decode(data[:-1])
    with pytest.raises(ValueError):
        ColumnPatch.fit(2,13,(44,44),w,q.dequant())
    with pytest.raises(ValueError):
        dataclasses.replace(patch, expert=29)


def test_signed_extremes_and_ties():
    pairs = np.tile(np.array([[-128,127],[-1,0],[0,1],[127,127]],dtype="i1"),(128,1))
    patch = ColumnPatch(2,13,(44,87),1,pairs)
    act=np.zeros((3,512),dtype="i2")
    act[:,[44,87]] = [[1,1],[8192,-8192],[-8192,8192]]
    expected=np.array([[(int(a)*int(v)+int(b)*int(w)+1)//2 for v,w in pairs]
                       for a,b in act[:,[44,87]]])
    assert np.array_equal(patch.delta_q6(act),expected)
    assert tuple(expected[0,:4]) == (0,0,1,127)
    act[0,87]=-32768
    with pytest.raises(ValueError):
        patch.delta_q6(act)


@pytest.mark.parametrize("variant",["full","full-fold16"])
def test_stack_isolation_and_scalar_parity(variant):
    w, q, patch = example()
    class TestWeights:
        pack, state, refinement = None, {}, 128
        def pack_stack(self,name):
            return self
        def plane(self,index):
            return q
    d=decoder.Decoder(TestWeights(),decoder.BASE_VARIANTS[variant],down_patch=patch)
    x=np.random.default_rng(582).normal(size=(2,512)).astype("f")
    x[0,44]=-1649
    x[1,87]=2308
    baseline=d.gemv_q6(q,x)
    for name,expert in (("core.2.gate",13),("core.3.down",13),("core.2.down",6)):
        assert np.array_equal(d.gemv_q6_stack(name,expert,x),baseline)
    actual=d.gemv_q6_stack(patch.name,patch.expert,x)
    assert not np.array_equal(actual,baseline)
    for row, output in zip(x,actual):
        scale=np.max(np.abs(row))/np.float32(8191)
        a=np.rint(row*(np.float32(1)/scale)).clip(-8191,8191).astype("i2")
        if variant=="full-fold16":
            a=quant.round_fold16(a)
        z=quant.gemv_q6(q.codes,q.scales,q.exponent,a).astype("i8")
        for i,(u,v) in enumerate(patch.pairs):
            dot=int(u)*int(a[44])+int(v)*int(a[87])
            z[i]+=(dot+(1<<(patch.shift-1)))//(1<<patch.shift)
        assert np.array_equal(output,z.astype("f")*(scale/np.float32(64)))
    with pytest.raises(ValueError):
        decoder.Decoder(TestWeights(),decoder.BASE_VARIANTS["w4"],down_patch=patch)
