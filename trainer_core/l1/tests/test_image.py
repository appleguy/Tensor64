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


@pytest.mark.parametrize("shape",[(512,512),(1152,512),(512,1152),(128,512),(512,64),(256,512)])
@pytest.mark.parametrize("exponent",[0,1])
def test_native_luv_records(shape, exponent):
    from trainer_core.l1.rsp_layout import from_rsp, to_rsp
    rng = np.random.default_rng(512*32+exponent)
    rows, cols = shape
    codes = rng.integers(-8, 8, shape, dtype=np.int8)
    scales = rng.integers(1, 32768, (cols//64, rows//8), dtype=np.uint16)
    scales[0,:2] = [1,32767]
    for first,n,blob in image.repanel(quant.pack_codes(codes),quant.pack_scales(scales),*shape):
        wire = to_rsp(blob,n,cols//64,exponent)
        assert len(wire)==len(blob)
        assert from_rsp(wire,n,cols//64,exponent)==blob
        # Independent low/high adjacent-column oracle for every output lane.
        i = 0
        for stripe in range(first,first+n,32):
            for g in range(cols//64):
                mat = codes[stripe:stripe+32,64*g:64*g+64].astype(np.uint8) + 8
                pairs = (mat[:,0::2] | (mat[:,1::2] << 4)).reshape(4,8,32)
                assert wire[i:i+1024]==pairs.transpose(0,2,1).tobytes()
                want = scales[g,stripe//8:stripe//8+4].astype(np.uint32) << exponent
                assert wire[i+1024:i+1032]==want.astype(">u2").tobytes()
                i += 1032


def test_physical_exponent_and_shape():
    bad = bytes(1024) + b"\x00\x01"*4
    with pytest.raises(ValueError):
        image.from_rsp(bad,32,1,1)
    with pytest.raises(ValueError):
        image.to_rsp(bytes(1032),32,1,0)
    with pytest.raises(ValueError):
        image.from_rsp(bad,32,1,2)
    with pytest.raises(ValueError):
        image.to_rsp(bad,32,8,0)


def test_address_map_has_one_owner_per_byte():
    import copy
    w = dict(name="q", shape=[512,512], kind="w4", offset=0,
             nbytes=132097, planes=1, exponents=[0])
    sd = dict(name=image.ENGRAM, kind="f16be", shape=[2**20,256], nbytes=2**29, planes=1, offset=w["nbytes"])
    size = 2048+128*image.TILE
    ix = dict(header={"tensors":[w,sd]}, panels=2, limit=72, remaining=2**26-size, program_reserve=0,
              expert_bytes=0, w4_bytes=128*image.TILE, cartridge_payload=size, engram_bytes=2**29, exponents=1,
              tensors={image.ENGRAM:sd,"q":dict(w,exp=128,parts=[[0,0,288,2048,74304],[0,288,224,76352,57792]])})
    image.check_address_map(ix, b"\0")
    bad=copy.deepcopy(ix)
    bad["tensors"]["q"]["parts"][1][3] -= 8
    with pytest.raises(ValueError,match="bad physical"):
        image.check_address_map(bad,b"\0")
    with pytest.raises(ValueError):
        image.check_address_map(ix,b"\1")


def test_v3_header_binding():
    import hashlib
    from trainer_core.l1.column_patch import ColumnPatch
    rng = np.random.default_rng(887)
    patch = ColumnPatch(2, 13, (44,87), 7, rng.integers(-126,127,(512,2),dtype=np.int8))
    payload = bytearray(image.HEADER)
    source = hashlib.sha256(b"input").digest()
    hashes, blob, meta = image._patch_bytes(patch, source, 502)
    assert len(blob) == 1040 and meta["offset"] == 640 and meta["size"] == len(blob)
    payload[64:128] = hashes
    payload[640:1680] = blob
    index = dict(schema="r1-luv-v3", exponents=502, down_patch=meta)
    assert image.read_patch(index, payload).encode() == patch.encode()
    for offset in (64, 96, 635, 640, 645, 808, 1679, 1680, 2047):
        damaged = payload.copy()
        damaged[offset] ^= 0x10
        with pytest.raises(ValueError):
            image.read_patch(index, damaged)
    for key in ("expert", "size", "offset", "sha256", "pack_sha256", "columns", "shift"):
        with pytest.raises(ValueError):
            image.read_patch(dict(index, down_patch=dict(meta, **{key:None})), payload)
    with pytest.raises(ValueError):
        image._patch_bytes(patch, source, 513)
    for schema in ("r1-panel-v1","r1-luv-v2"):
        plain = dict(schema=schema, exponents=502)
        assert image.read_patch(plain, bytes(image.HEADER)) is None
        with pytest.raises(ValueError):
            image.read_patch(plain, payload)
        with pytest.raises(ValueError):
            image.read_patch(dict(index, schema=schema), bytes(image.HEADER))


def test_v3_requires_base_and_patch(tmp_path):
    from types import SimpleNamespace
    p = SimpleNamespace(raw=b"unmatched")
    for kwargs in (dict(layout="r1-luv-v3"), dict(down_patch=object()),
                   dict(layout="r1-luv-v3", down_patch=object(), pack_sha256="00"*32)):
        with pytest.raises(ValueError):
            image.write_image(p, tmp_path/"cart", **kwargs)
    assert not (tmp_path/"cart").exists()
