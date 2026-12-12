"""Synthetic placement tests with no private cart or captures."""
import pytest

from . import l1_boot as boot, l1_sc64 as sc
from .test_l1_boot import _index


def plan():
    ix = _index()
    ix.update(schema="r1-luv-v3", down_patch=dict(name="core.2.down", expert=13,
              columns=[44,87], size=1040, offset=640, sha256="a"*64))
    return boot.link(ix)


def test_usb_would_overwrite_legacy_extent():
    b = plan()
    t = b["tensors"]["core.4.up"]
    gate = b["tensors"]["core.4.gate"]
    delta = sc.USB - 2*1024**2 - gate["cart"]
    assert divmod(delta,sc.MATRIX) == (28,17920)
    m = sc.layout(b)
    assert m.offset(t["cart"]+4*sc.MATRIX,sc.MATRIX)+sc.MATRIX == sc.USB-11776
    assert m.offset(t["cart"]+5*sc.MATRIX,sc.MATRIX) == sc.RESUME
    assert m.describe()["padded_tail_free"] == 32768
    assert m.end == 66940360
    assert m.offset(m.length-8120,8120)+8120 == m.end
    assert m.offset(0,2048) == sc.PROGRAM
    for start, _, n in b["transfers"]:
        pos = m.offset(start,n)
        assert pos+n <= sc.USB or sc.RESUME <= pos <= sc.SAVE-n


def test_transport_preserves_all_bytes_including_split():
    m = sc.layout(plan())
    src = bytes(range(256))*(m.length//256) + bytes(range(m.length%256))
    program = bytes.fromhex("80371240") + bytes(4092)
    rom = bytearray(m.package(program,src))
    assert rom[:len(program)] == program and len(rom) == m.padded
    assert rom[sc.USB:sc.RESUME] == bytes(sc.RESUME-sc.USB)
    rom[sc.USB:sc.USB+512] = b"x"*512
    assert m.extract(rom) == src
    with pytest.raises(ValueError):
        m.package(b"junk"+program,src)
    with pytest.raises(ValueError):
        m.package(program+bytes(sc.PROGRAM),src)
    with pytest.raises(ValueError):
        m.extract(rom[:-8])


def test_fail_closed():
    b = plan()
    m = sc.layout(b)
    for pos,n in ((m.pivot-8,16), (m.length,8), (True,8), (-8,16), (2,8), (0,0), (0,9)):
        with pytest.raises(ValueError):
            m.offset(pos,n)
    b["tensors"]["core.4.up"]["cart"] += 16
    with pytest.raises(ValueError):
        sc.layout(b)
    with pytest.raises(ValueError):
        sc.Media(16, m.length)
    with pytest.raises(ValueError):
        sc.Media(m.pivot+0x4000, m.length)
