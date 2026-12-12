"""Addressability in the PI image with no matrices co-packed across experts."""
import numpy as np
import pytest
from trainer_core.l1 import quant, image

@pytest.mark.parametrize('shape',[(512,512),(512,1152),(1152,512),(2048,512),(64,512),(512,64)])
def test_all_panels_are_separately_addressable(shape):
    rng=np.random.default_rng(892)
    f=quant.quantize_w4(rng.normal(size=shape).astype(np.float32)*.02)
    packed=quant.pack_codes(f.codes)
    scales=quant.pack_scales(f.scales)
    rows,cols=shape
    cursor=0
    for start,n,blob in image.repanel(packed,scales,*shape):
        assert start==cursor and len(blob)<=72*1032 and len(blob)%1032==0
        cursor+=n
        z=n*cols//2
        codes=quant.unpack_codes(blob[:z],n,cols)
        assert np.array_equal(codes,f.codes[start:start+n])
        scale=quant.unpack_scales(blob[z:],cols//64,n//8)
        assert np.array_equal(scale,f.scales[:,start//8:cursor//8])
    assert cursor==rows

def test_gemm_limits():
    assert list(image.panels(512,512))==[9,7]
    assert list(image.panels(512,1152))==[4]*4
    with pytest.raises(ValueError):list(image.panels(64,72))
    with pytest.raises(ValueError):list(image.panels(1152,512,7))
