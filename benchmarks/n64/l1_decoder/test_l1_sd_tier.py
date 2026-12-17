"""Step 3a: SD-tier tokenizer staging module host tests.

Builds l1_sd_tier.c together with the g3 visitor reader/encoder into a host
dylib and exercises attach/boot/encode/piece/release/stats against a real
T64TOKC1 asset built by visitor_cart_layout.build. No console, no SD card:
the host backend serves reads from the attached blob (sectors stay 0).
"""
import ctypes as c
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SRC = [HERE / "l1_sd_tier.c",
       HERE.parent / "g3_champ16k_runtime_v1" / "visitor_cart_reader.c",
       HERE.parent / "g3_champ16k_runtime_v1" / "visitor_cart_encode.c"]


class Stats(c.Structure):
    _fields_ = [("attached", c.c_int), ("booted", c.c_int),
                ("lba_base", c.c_uint32), ("asset_size", c.c_uint64),
                ("reads", c.c_uint64), ("sectors", c.c_uint64)]


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("no C compiler")
    lib = tmp_path_factory.mktemp("sd_tier") / "l1_sd_tier.dylib"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", *map(str, SRC), "-o", str(lib)],
                   check=True)
    d = c.CDLL(str(lib))
    d.l1_sd_tier_attach.argtypes = [c.POINTER(c.c_uint8), c.c_size_t]
    d.l1_sd_tier_attach.restype = c.c_int
    d.l1_sd_tier_boot.argtypes = [c.c_uint32, c.c_size_t]
    d.l1_sd_tier_boot.restype = c.c_int
    d.l1_sd_tier_encode.argtypes = [c.POINTER(c.c_uint8), c.c_size_t,
                                    c.POINTER(c.c_uint32), c.c_size_t]
    d.l1_sd_tier_encode.restype = c.c_uint
    d.l1_sd_tier_piece.argtypes = [c.c_uint32, c.c_void_p, c.c_size_t,
                                   c.POINTER(c.c_size_t)]
    d.l1_sd_tier_piece.restype = c.c_int
    d.l1_sd_tier_release.argtypes = []
    d.l1_sd_tier_release.restype = c.c_int
    d.l1_sd_tier_stats_get.argtypes = []
    d.l1_sd_tier_stats_get.restype = Stats
    return d


@pytest.fixture(scope="module")
def asset():
    doc = json.loads((ROOT / "experiments" / "g2b_tokenizer" / "p1_v1"
                      / "tokenizer.json").read_text())
    blob = build(doc)
    return blob, doc


@pytest.fixture(autouse=True)
def _clean(dll):
    dll.l1_sd_tier_release()
    yield
    dll.l1_sd_tier_release()


def _ptr(blob):
    """bytes -> const uint8_t* (ctypes won't auto-convert with argtypes set)."""
    return c.cast(blob, c.POINTER(c.c_uint8))


def _boot(dll, blob):
    assert dll.l1_sd_tier_attach(_ptr(blob), len(blob)) == 1
    assert dll.l1_sd_tier_boot(0, len(blob)) == 1


def test_encode_piece_roundtrip(dll, asset):
    blob, _ = asset
    _boot(dll, blob)
    text = b"The quick brown fox jumps over the lazy dog 0123456789"
    ids = (c.c_uint32 * 512)()
    n = dll.l1_sd_tier_encode(_ptr(text), len(text), ids, 512)
    assert 0 < n <= 512
    out = bytearray()
    for i in range(n):
        buf = c.create_string_buffer(512)
        length = c.c_size_t()
        assert dll.l1_sd_tier_piece(ids[i], buf, 512, c.byref(length)) == 1
        out += buf.raw[:length.value]
    assert bytes(out) == text


def test_all_pieces_match_vocab(dll, asset):
    blob, doc = asset
    _boot(dll, blob)
    vocab = doc["model"]["vocab"]
    decoder = bytelevel_decoder()
    special = {x["content"] for x in doc.get("added_tokens", []) if x.get("special")}
    buf = c.create_string_buffer(512)
    length = c.c_size_t()
    for token, token_id in vocab.items():
        expected = (token.encode() if token in special
                    else bytes(decoder[ch] for ch in token))
        assert dll.l1_sd_tier_piece(token_id, buf, len(buf), c.byref(length)) == 1
        assert buf.raw[:length.value] == expected


def test_errors_before_boot(dll, asset):
    blob, _ = asset
    out = (c.c_uint32 * 8)()
    assert dll.l1_sd_tier_encode(_ptr(b"hi"), 2, out, 8) == 0
    assert dll.l1_sd_tier_piece(0, None, 0, None) == 0
    st = dll.l1_sd_tier_stats_get()
    assert (st.attached, st.booted, st.reads, st.sectors) == (0, 0, 0, 0)


def test_attach_rejects_without_release(dll, asset):
    blob, _ = asset
    assert dll.l1_sd_tier_attach(_ptr(blob), len(blob)) == 1
    st0 = dll.l1_sd_tier_stats_get()
    assert dll.l1_sd_tier_attach(_ptr(blob), len(blob)) == 0
    assert dll.l1_sd_tier_attach(None, 0) == 0
    st1 = dll.l1_sd_tier_stats_get()
    assert (st1.attached, st1.asset_size, st1.reads) == \
           (st0.attached, st0.asset_size, st0.reads)


def test_boot_requires_attached_size(dll, asset):
    blob, _ = asset
    assert dll.l1_sd_tier_boot(0, len(blob)) == 0  # nothing attached
    assert dll.l1_sd_tier_attach(_ptr(blob), len(blob)) == 1
    assert dll.l1_sd_tier_boot(0, len(blob) - 1) == 0  # size mismatch
    assert dll.l1_sd_tier_boot(0, len(blob)) == 1
    assert dll.l1_sd_tier_boot(0, len(blob)) == 0  # already booted


def test_bad_asset_boot_fails(dll):
    junk = bytes(64)
    assert dll.l1_sd_tier_attach(_ptr(junk), len(junk)) == 1
    assert dll.l1_sd_tier_boot(0, len(junk)) == 0
    assert dll.l1_sd_tier_stats_get().booted == 0
    out = (c.c_uint32 * 4)()
    assert dll.l1_sd_tier_encode(_ptr(b"x"), 1, out, 4) == 0


def test_encode_input_limits(dll, asset):
    blob, _ = asset
    _boot(dll, blob)
    out = (c.c_uint32 * 512)()
    assert dll.l1_sd_tier_encode(_ptr(b""), 0, out, 512) == 0
    assert dll.l1_sd_tier_encode(_ptr(b"a\x00b"), 3, out, 512) == 0   # NUL
    assert dll.l1_sd_tier_encode(_ptr(b"\x80abc"), 4, out, 512) == 0  # non-ASCII
    assert dll.l1_sd_tier_encode(_ptr(b"a" * 513), 513, out, 512) == 0  # > 512 B
    assert dll.l1_sd_tier_encode(_ptr(b"the"), 3, out, 0) == 0        # zero capacity


def test_piece_errors(dll, asset):
    blob, doc = asset
    _boot(dll, blob)
    vocab = doc["model"]["vocab"]
    decoder = bytelevel_decoder()
    special = {x["content"] for x in doc.get("added_tokens", []) if x.get("special")}
    length = c.c_size_t()
    assert dll.l1_sd_tier_piece(len(vocab), None, 0, c.byref(length)) == 0
    assert length.value == 0
    # Too-small buffer: pick a token whose piece is at least 2 bytes.
    for token, token_id in vocab.items():
        piece = (token.encode() if token in special
                 else bytes(decoder[ch] for ch in token))
        if len(piece) >= 2:
            buf = c.create_string_buffer(len(piece) - 1)
            assert dll.l1_sd_tier_piece(token_id, buf, len(buf), c.byref(length)) == 0
            assert length.value == 0
            break
    else:
        pytest.fail("no multi-byte piece in vocab")


def test_stats_counters(dll, asset):
    blob, _ = asset
    _boot(dll, blob)
    st = dll.l1_sd_tier_stats_get()
    assert st.attached == 1 and st.booted == 1
    assert st.asset_size == len(blob)
    assert st.sectors == 0  # host backend reads from RAM, no SD sectors
    reads0 = st.reads
    out = (c.c_uint32 * 64)()
    assert dll.l1_sd_tier_encode(_ptr(b"hello world"), 11, out, 64) > 0
    assert dll.l1_sd_tier_stats_get().reads > reads0


def test_release_resets_and_rejects_twice(dll, asset):
    blob, _ = asset
    _boot(dll, blob)
    assert dll.l1_sd_tier_release() == 1
    st = dll.l1_sd_tier_stats_get()
    assert (st.attached, st.booted, st.lba_base, st.asset_size,
            st.reads, st.sectors) == (0, 0, 0, 0, 0, 0)
    assert dll.l1_sd_tier_release() == 0
    assert dll.l1_sd_tier_attach(_ptr(blob), len(blob)) == 1  # re-attach after release