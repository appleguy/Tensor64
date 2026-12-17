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