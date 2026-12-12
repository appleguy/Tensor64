"""HOST policy checks for the full SC64 readback and the 5/3/15/0 guest."""
import hashlib
import struct
import zlib

import pytest

from scripts import run_l1_panel_physical as panel


def chunk(tag, value):
    return struct.pack('<4I', tag, 8+len(value), zlib.crc32(value), len(value)) + value


def package(image, info=b''):
    header = b'SC64 Update v2.0'
    return (header + (chunk(1, info) if info else b'') + chunk(2, b'a'*8)
            + chunk(3, image) + chunk(4, b'z'*8))


def test_update_and_readback_are_distinct(monkeypatch):
    image = b'\x55'*0x19160
    update = package(image, b'unitcase')
    monkeypatch.setattr(panel, 'ROLLBACK', hashlib.sha256(update).hexdigest())
    monkeypatch.setattr(panel, 'FPGA', hashlib.sha256(image).hexdigest())
    expected = panel.expected_backup(update)
    full = image.ljust(0x2bfc0, b'\0')
    assert panel.parts(package(full)) == expected
    assert panel.parts(package(image)) != expected
    for which in (5, len(image)-1, len(image)+1, len(full)-1):
        altered = bytearray(full)
        altered[which] ^= 1
        assert panel.parts(package(altered)) != expected


def test_reject_incomplete_corrupt_duplicate():
    original = package(b'm'*8)
    for damaged in (b'', original[:-1], original[:-1]+b'X', original+chunk(3,b'd'*8)):
        with pytest.raises((ValueError, struct.error)):
            panel.parts(damaged)
