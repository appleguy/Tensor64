import struct
from types import SimpleNamespace

import pytest

from codesign.rdram_placer.audit_falcon_w8_prompt_table import compare_prompt, compare_table


def test_nonspecial_added_piece_is_reported_as_omitted():
    # ByteLevel space is U+0120. A source nonspecial added ID is blank
    # under the existing display contract, not a model control.
    doc = {"model": {"vocab": {"Ġx": 0, "y": 1}},
           "added_tokens": [{"id": 1, "special": False}]}
    tok = SimpleNamespace(decode=lambda ids, **_: "y")
    table = struct.pack(">5I", 2, 2, 0, 2, 2) + b" x"
    got = compare_table(table, doc, tok, 2)
    assert got["nonempty_native_nonspecial_pieces_suppressed"] == 1
    assert got["source_special_added"] == 0
    with pytest.raises(ValueError, match="display bytes"):
        compare_table(table[:-1] + b"y", doc, tok, 2)
    with pytest.raises(ValueError, match="offsets"):
        compare_table(struct.pack(">5I", 2, 2, 0, 3, 2) + b" x", doc, tok, 2)


def test_prompt_detects_real_ids_and_padding_not_just_count():
    want = {"text": "question", "rendered": "[question]", "token_ids": [8, 9]}
    renderer = SimpleNamespace(render=lambda **_: "[question]")
    tok = SimpleNamespace(encode=lambda *args, **kw: SimpleNamespace(ids=[8, 9]))
    label = b"question".ljust(48, b"\x00")
    record = lambda a, b, pad: label + struct.pack(">4I", 2, a, b, pad)
    assert compare_prompt(record(8, 9, 0), want, tok, renderer, 3) == [8, 9]
    for bad in (record(8, 10, 0), record(8, 9, 1)):
        with pytest.raises(ValueError, match="bank prompt"):
            compare_prompt(bad, want, tok, renderer, 3)
