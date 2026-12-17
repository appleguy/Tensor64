"""Step 3c: deploy Engram row SD staging module host tests.

Builds l1_sd_engram.c into a host dylib and exercises attach/boot/row/
release/stats. No console, no SD card: the host backend serves rows from the
attached blob (sectors stay 0). The console sector path and the cache / PI
operations are console-only and unexercised here.
"""
import ctypes as c
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SRC = [HERE / "l1_sd_engram.c"]


class Stats(c.Structure):
    _fields_ = [("attached", c.c_int), ("booted", c.c_int),
                ("lba_base", c.c_uint32), ("row_count", c.c_uint64),
                ("rows", c.c_uint64), ("sectors", c.c_uint64),
                ("bytes", c.c_uint64)]


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("no C compiler")
    lib = tmp_path_factory.mktemp("sd_engram") / "l1_sd_engram.dylib"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", *map(str, SRC), "-o", str(lib)],
                   check=True)
    d = c.CDLL(str(lib))
    d.l1_sd_engram_attach.argtypes = [c.POINTER(c.c_uint8), c.c_size_t]
    d.l1_sd_engram_attach.restype = c.c_int
    d.l1_sd_engram_boot.argtypes = [c.c_uint32, c.c_uint32]
    d.l1_sd_engram_boot.restype = c.c_int
    d.l1_sd_engram_is_booted.argtypes = []
    d.l1_sd_engram_is_booted.restype = c.c_int
    d.l1_sd_engram_row.argtypes = [c.c_uint32, c.c_void_p]
    d.l1_sd_engram_row.restype = c.c_int
    d.l1_sd_engram_release.argtypes = []
    d.l1_sd_engram_release.restype = c.c_int
    d.l1_sd_engram_stats_get.argtypes = []
    d.l1_sd_engram_stats_get.restype = Stats
    return d


@pytest.fixture(autouse=True)
def _clean(dll):
    dll.l1_sd_engram_release()
    yield
    dll.l1_sd_engram_release()


def _ptr(blob):
    """bytes -> const uint8_t* (ctypes won't auto-convert with argtypes set)."""
    return c.cast(blob, c.POINTER(c.c_uint8))


def _boot(dll, blob):
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 1
    rows = len(blob) // 64
    assert dll.l1_sd_engram_boot(0, rows) == 1


def _rows(n=16):
    """Synthetic row asset: row i, byte j = (i+j)&0xFF, so every row is
    distinct and row i starts at asset offset i*64."""
    out = bytearray()
    for i in range(n):
        out += bytes([(i + j) & 0xFF for j in range(64)])
    return bytes(out)


def test_row_roundtrip(dll):
    blob = _rows(16)
    assert dll.l1_sd_engram_is_booted() == 0  # not booted yet
    _boot(dll, blob)
    assert dll.l1_sd_engram_is_booted() == 1
    dst = c.create_string_buffer(64)
    for key in (0, 1, 5, 15):
        assert dll.l1_sd_engram_row(key, dst) == 1
        assert dst.raw == blob[key * 64:(key + 1) * 64]
    st = dll.l1_sd_engram_stats_get()
    assert st.rows == 4 and st.bytes == 4 * 64 and st.sectors == 0


def test_row_all_rows(dll):
    blob = _rows(32)
    _boot(dll, blob)
    dst = c.create_string_buffer(64)
    for key in range(32):
        assert dll.l1_sd_engram_row(key, dst) == 1
        assert dst.raw == blob[key * 64:(key + 1) * 64]
    st = dll.l1_sd_engram_stats_get()
    assert st.rows == 32 and st.bytes == 32 * 64


def test_row_errors_before_boot(dll):
    dst = c.create_string_buffer(64)
    assert dll.l1_sd_engram_row(0, dst) == 0  # not booted
    st = dll.l1_sd_engram_stats_get()
    assert (st.attached, st.booted, st.rows, st.bytes) == (0, 0, 0, 0)


def test_attach_rejects_without_release(dll):
    blob = _rows(8)
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 1
    st0 = dll.l1_sd_engram_stats_get()
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 0  # not released
    assert dll.l1_sd_engram_attach(None, 0) == 0
    st1 = dll.l1_sd_engram_stats_get()
    assert (st1.attached, st1.row_count, st1.rows) == \
           (st0.attached, st0.row_count, st0.rows)


def test_attach_rejects_non_row_multiple(dll):
    blob = _rows(4) + b"\x00"  # 4*64 + 1 bytes: not whole rows
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 0
    st = dll.l1_sd_engram_stats_get()
    assert st.attached == 0 and st.row_count == 0


def test_boot_requires_attached(dll):
    blob = _rows(8)
    rows = len(blob) // 64
    assert dll.l1_sd_engram_boot(0, rows) == 0   # nothing attached
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 1
    assert dll.l1_sd_engram_boot(0, rows + 1) == 0  # size mismatch
    assert dll.l1_sd_engram_boot(0, rows) == 1
    assert dll.l1_sd_engram_boot(0, rows) == 0   # already booted


def test_boot_zero_rows_fails(dll):
    assert dll.l1_sd_engram_boot(0, 0) == 0


def test_row_bounds_errors(dll):
    blob = _rows(4)
    _boot(dll, blob)
    dst = c.create_string_buffer(64)
    assert dll.l1_sd_engram_row(0, None) == 0            # null dst
    assert dll.l1_sd_engram_row(4, dst) == 0             # key == row_count
    assert dll.l1_sd_engram_row(99, dst) == 0            # key past window
    assert dll.l1_sd_engram_row(3, dst) == 1             # last valid row
    st = dll.l1_sd_engram_stats_get()
    assert st.rows == 1 and st.bytes == 64  # only the success counted


def test_stats_counters(dll):
    blob = _rows(8)
    rows = len(blob) // 64
    st = dll.l1_sd_engram_stats_get()
    assert (st.attached, st.booted, st.row_count) == (0, 0, 0)
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 1
    st = dll.l1_sd_engram_stats_get()
    assert st.attached == 1 and st.booted == 0 and st.row_count == rows
    assert dll.l1_sd_engram_boot(0, rows) == 1
    st = dll.l1_sd_engram_stats_get()
    assert st.attached == 1 and st.booted == 1
    assert st.sectors == 0  # host backend reads from RAM, no SD sectors
    dst = c.create_string_buffer(64)
    assert dll.l1_sd_engram_row(2, dst) == 1
    st = dll.l1_sd_engram_stats_get()
    assert st.rows == 1 and st.bytes == 64


def test_release_resets_and_rejects_twice(dll):
    blob = _rows(8)
    _boot(dll, blob)
    assert dll.l1_sd_engram_release() == 1
    st = dll.l1_sd_engram_stats_get()
    assert (st.attached, st.booted, st.lba_base, st.row_count,
            st.rows, st.sectors, st.bytes) == (0, 0, 0, 0, 0, 0, 0)
    assert dll.l1_sd_engram_release() == 0
    assert dll.l1_sd_engram_attach(_ptr(blob), len(blob)) == 1  # re-attach


# --- SD Engram row-layout contract (RUNTIME-NOTES.md, 12-17) -----------------
# Toy banks in checkpoint order — bank 0 exact bigram, banks 1-3 hashed
# trigram, banks 4-7 hashed 4-gram — the fixture's real bank shape scaled
# down. Every row is tagged with its (bank, row-within-bank) pair so the
# global-key addressing can be checked against the contract. Small synthetic
# table only: no 512 MiB asset, no SD card, no checkpoint.

TOY_BANK_ROWS = (4, 2, 2, 2, 1, 1, 1, 1)
REAL_BANK_ROWS = (4194304, 1048576, 1048576, 1048576,
                  262144, 262144, 262144, 262144)


def _bank_offsets(bank_rows):
    """(per-bank global-row offsets, total rows) for banks in order."""
    offs, acc = [], 0
    for n in bank_rows:
        offs.append(acc)
        acc += n
    return offs, acc


def _tagged_blob(bank_rows):
    """fp16-uniform asset: banks concatenated in checkpoint order, 64-byte
    rows, row tagged with (bank, row-within-bank) in its first two bytes."""
    out = bytearray()
    for b, n in enumerate(bank_rows):
        for r in range(n):
            row = bytearray(64)
            row[0] = b
            row[1] = r
            for j in range(2, 64):
                row[j] = (b * 16 + r + j) & 0xFF
            out += row
    return bytes(out)


def _sectors(rows, row_bytes):
    """Contract sector count: rps = 512 // row_bytes rows packed per sector,
    the bank's last sector padded (pad = 512 - rps*row_bytes, never read)."""
    rps = 512 // row_bytes
    return -(-rows // rps)


def test_contract_fp16_multi_bank_host_backend(dll):
    """Global row keys address the concatenated banks in checkpoint order:
    key = bank offset + row-within-bank, served by the module's host
    backend (blob row key*64)."""
    offs, total = _bank_offsets(TOY_BANK_ROWS)
    blob = _tagged_blob(TOY_BANK_ROWS)
    _boot(dll, blob)
    dst = c.create_string_buffer(64)
    for b, (off, n) in enumerate(zip(offs, TOY_BANK_ROWS)):
        for r in range(n):
            key = off + r
            assert dll.l1_sd_engram_row(key, dst) == 1
            got = dst.raw
            assert got[0] == b and got[1] == r  # bank tag, row tag
            assert got == blob[key * 64:(key + 1) * 64]
    st = dll.l1_sd_engram_stats_get()
    assert st.rows == total and st.bytes == total * 64 and st.sectors == 0


def test_contract_fp16_console_addressing_reference():
    """Pure-Python reference of the console addressing: global row i at
    LBA base + i/8, in-sector offset (i%8)*64. It reproduces the same bytes
    as the host blob path and needs ceil(rows/8) sectors (last padded)."""
    offs, total = _bank_offsets(TOY_BANK_ROWS)
    blob = _tagged_blob(TOY_BANK_ROWS)
    base = 1000  # non-zero base: the contract adds it to every LBA
    n_sectors = _sectors(total, 64)
    image = blob + b"\x00" * ((-total * 64) % 512)  # pad the last sector
    assert len(image) == n_sectors * 512
    for key in range(total):
        lba = base + key // 8
        in_sector = (key % 8) * 64
        row = image[(lba - base) * 512 + in_sector:
                    (lba - base) * 512 + in_sector + 64]
        assert row == blob[key * 64:(key + 1) * 64]


def test_contract_compact_q8_per_bank_base_reference():
    """Pure-Python reference of the compact-row contract: q8 rows (36 B)
    pack 14 per sector with 8 B pad, and each bank's last sector is padded,
    so bases are per-bank cumulative sector counts, not cumulative rows/8."""
    row_bytes = 36
    rps = 512 // row_bytes          # 14
    pad = 512 - rps * row_bytes     # 8
    assert (rps, pad) == (14, 8)
    bases, acc = [], 0
    for n in TOY_BANK_ROWS:
        bases.append(acc)
        acc += _sectors(n, row_bytes)
    assert acc == sum(_sectors(n, row_bytes) for n in TOY_BANK_ROWS)
    for b, (base, n) in enumerate(zip(bases, TOY_BANK_ROWS)):
        for r in range(n):
            lba = base + r // rps
            off = (r % rps) * row_bytes
            assert off + row_bytes <= 512 - pad   # never touches the pad
            assert lba < base + _sectors(n, row_bytes)  # stays in the bank
            if b + 1 < len(bases):
                assert lba < bases[b + 1]  # no crossing into the next bank


def test_contract_real_geometry_sector_counts():
    """Real-geometry sector counts from the contract's per-bank formula,
    matching integrated-20261214/rowlayout/RESULT.md: fp16 1,048,576 /
    all-q8 599,191 / all-q4 299,599."""
    assert sum(REAL_BANK_ROWS) == 8388608  # × 64 B = exactly 512 MiB
    fp16 = sum(_sectors(n, 64) for n in REAL_BANK_ROWS)
    q8 = sum(_sectors(n, 36) for n in REAL_BANK_ROWS)
    q4 = sum(_sectors(n, 18) for n in REAL_BANK_ROWS)
    assert (fp16, q8, q4) == (1048576, 599191, 299599)
    assert q8 * 512 == 306785792 and q4 * 512 == 153394688