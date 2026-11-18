import hashlib
import struct

import pytest

from audit_falcon_w8_stack_slab import elf_words, intersection_bytes, pinned, words


def test_half_open_address_boundary():
    stack = (0x807F0000, 0x80800000)
    assert intersection_bytes(stack, (0x80701800, 0x807F0000)) == 0
    assert intersection_bytes(stack, (0x80711800, 0x80800000)) == 65_536
    with pytest.raises(ValueError):
        intersection_bytes(stack, (2, 1))


def test_file_and_instruction_witness_reject_changes(tmp_path):
    raw = struct.pack(">II", 0x3C037FFF, 0x3463FFF0)
    path = tmp_path / "test.bin"
    path.write_bytes(raw)
    assert pinned(path, hashlib.sha256(raw).hexdigest()) == raw
    words(raw, 0, (0x3C037FFF, 0x3463FFF0))
    with pytest.raises(ValueError, match="witness mismatch"):
        words(raw, 0, (0x3C037FFF, 0x3463FFE0))
    path.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        pinned(path, hashlib.sha256(raw).hexdigest())


def test_elf_witness_requires_file_backed_load_segment():
    header = bytearray(52)
    header[:6] = b"\x7fELF\x01\x02"
    struct.pack_into(">I", header, 28, 52)
    struct.pack_into(">HH", header, 42, 32, 1)
    raw = bytes(header) + struct.pack(">8I", 1, 84, 0x80001000, 0, 4, 8, 5, 4)
    raw += struct.pack(">I", 0x3C037FFF)
    elf_words(raw, 0x80001000, (0x3C037FFF,))
    with pytest.raises(ValueError, match="no matching executable load span"):
        elf_words(raw, 0x80001004, (0x3C037FFF,))
