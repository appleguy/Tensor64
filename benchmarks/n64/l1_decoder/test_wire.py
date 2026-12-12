"""Page edge transport fixtures. The capsule is logical, the ROM is physical."""
from hashlib import sha256
import struct
import pytest
from benchmarks.n64.l1_decoder.page_heads import PAGE,page_heads,stamp,convert

def raw(wire):
    body=bytearray(16*PAGE)
    seg=[[10*PAGE,10*PAGE+8],[13*PAGE-8,14*PAGE+8]]
    for j in [10,13,14]:
        body[j*PAGE:j*PAGE+4]=bytes([j,170,55,43])
    capsule=b"".join(body[l:h] for l,h in seg)
    heads=page_heads(capsule,dict(image=dict(segments=seg),capsule=sha256(capsule).hexdigest()))
    body[512:2560]=struct.pack(">512I",*stamp(heads,wire))
    return bytes(body),seg

@pytest.mark.parametrize("mode",[1,2])
def test_exact_wire_roundtrip(mode):
    a,s=raw(mode)
    b,v=convert(a,s,encode=True)
    assert v==mode and (b==a)==(mode==1)
    assert convert(b,s)==(a,mode)
    for i in (10,13,14):
        assert b[i*PAGE:i*PAGE+4]==(bytes([i,170])*2 if mode==2 else bytes([i,170,55,43]))
        for k in range(4):
            broken=bytearray(b)
            broken[i*PAGE+k]^=1
            with pytest.raises(ValueError):convert(broken,s)
    for offset in [512+4*9,512+4*10,512+4*2]:
        broken=bytearray(b)
        broken[offset]^=1
        with pytest.raises(ValueError):convert(broken,s)

def test_missing_or_duplicate_marker():
    data,s=raw(1)
    with pytest.raises(ValueError):convert(data[512:2560]+data,s)
    with pytest.raises(ValueError):convert(bytes(len(data)),s,encode=True)
    with pytest.raises(ValueError):stamp([1]*512,1)
    assert convert(b"old",[])==(b"old",0)
