"""W4 scale search preserves pack/decode and the default QAT grid."""
import numpy as np
import pytest

from trainer_core.l1 import quant


@pytest.mark.parametrize("width", [1, 64, 117, 512])
def test_search_per_tile(width):
    a = np.random.default_rng(112+width).normal(0, .05, (32,width)).astype("f")
    a[0,0]=-.672
    a[8:16] = 0
    a[16,0] = 9.
    a[24:,0] = 1e-9
    original=quant.quantize_w4(a)
    explicit=quant.quantize_w4(a, method="peak")
    improved=quant.quantize_w4(a, method="mse")
    assert original.exponent == explicit.exponent == improved.exponent == 1
    for attr in ("scales","codes"):
        assert np.array_equal(getattr(original,attr), getattr(explicit,attr))
    def cost(q):
        t, _ = quant._tile_pad(q.dequant() - a)
        return (t.astype("d")**2).sum((-2,-1))
    assert np.all(cost(improved) <= cost(original) + 1e-10)
    assert np.all(improved.scales >= 1) and np.all(improved.scales <= 32767)
    assert np.max(improved.codes) <= 7 and np.min(improved.codes) >= -8
    assert not improved.codes[8:16].any()
    assert improved.scales.nbytes == original.scales.nbytes
    assert improved.codes.nbytes == original.codes.nbytes


def test_stack_mse_deterministic_and_legal():
    rng = np.random.default_rng(243)
    a = rng.laplace(size=(3,16,128)).astype("f")*.03
    b = quant.quantize_w4_stack(a,method="mse")
    for i,x in enumerate(a):
        q = quant.quantize_w4(x, method="mse")
        assert q.exponent == b.exponents[i]
        assert np.array_equal(q.codes,b.codes[i]) and np.array_equal(q.scales,b.scales[i])
        assert np.linalg.norm(q.dequant()-x) < np.linalg.norm(quant.quantize_w4(x).dequant()-x)
        grid = np.repeat(np.repeat(q.scales.T.astype("f"),8,0),64,1) * (2.**q.exponent/32768)
        assert np.array_equal(np.rint(x/grid).clip(-8,7),q.codes)
    with pytest.raises(quant.QuantError):
        quant.quantize_w4_stack(a,method="unknown")
    with pytest.raises(quant.UnsupportedExponent):
        quant.quantize_w4(np.full((8,64),16,"f"), method="mse")
