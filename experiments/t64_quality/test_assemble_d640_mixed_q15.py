import ctypes
import struct

import pytest

from experiments.t64_quality import assemble_d640_mixed_q15 as m


def legacy():
    out = bytearray(64)
    recs = []
    for local in range(2):
        start = len(out)
        for i, (_, rows, cols) in enumerate(m.SHAPES):
            desc = m.shape(len(out), 4, rows, cols)
            m.append(out, bytes([i+1])*desc.code_bytes)
            m.append(out, bytes([i+16])*desc.scale_bytes)
        out.extend(bytes([0xaa+local])*m.TAIL)
        exp = len(out)
        out.extend(bytes([0xbb+local])*m.EXPERT_BYTES*m.EXPERTS)
        recs.extend((start,exp-start,exp,m.EXPERT_BYTES))
    m.HDR.pack_into(out,0,m.LEGACY,2,10,*recs,0,0,0,0)
    return bytes(out)


def fixture():
    src = legacy()
    mat = m.shape(0,3,512,640)
    hot = {'blocks.0.attn.q_proj.weight': bytes([7])*(mat.code_bytes+mat.scale_bytes)}
    return src, hot, m.build_group(src,0,hot)


def test_layout_and_exact_bytes(tmp_path):
    src, hot, (mixed, dst, masks) = fixture()
    assert masks == [1,0]
    assert len(src)-len(mixed)==512*640//8
    assert m.verify_group(m.c_parser(tmp_path),src,mixed,0,hot,dst)=={3:1,4:13}


@pytest.mark.parametrize('offset,value', [(8,3), (16,128), (24,1024), (28,64), (48,128), (56,1)])
def test_reject_corrupt_wire(tmp_path, offset, value):
    _, _, (mixed, _, _) = fixture()
    bad = bytearray(mixed)
    struct.pack_into('>I', bad, offset, value)
    out = (m.CLayer*2)()
    parser = m.c_parser(tmp_path)
    assert not parser(bytes(bad),len(bad),out)
    assert not parser(mixed,len(mixed)-1,out)
    assert not parser(mixed,len(mixed),None)
    assert bytes(out) == bytes(ctypes.sizeof(out))


def test_reject_payload_tamper(tmp_path):
    src, hot, (mixed, dst, _) = fixture()
    bad = bytearray(mixed)
    bad[dst[1][2]+128] ^= 1
    with pytest.raises(ValueError, match='expert bytes changed'):
        m.verify_group(m.c_parser(tmp_path),src,bytes(bad),0,hot,dst)
