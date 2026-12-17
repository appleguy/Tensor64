"""Step 3b: RDRAM code-overlay slot module host tests.

Builds l1_overlay.c into a host dylib and exercises attach/boot/load/
release/stats. No console, no SD card: the host backend serves loads from the
attached blob (sectors stay 0). The slot itself is a plain host buffer, so the
cache operations are console-only and unexercised here.
"""
import ctypes as c
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SRC = [HERE / "l1_overlay.c"]


class Stats(c.Structure):
    _fields_ = [("attached", c.c_int), ("booted", c.c_int),
                ("lba_base", c.c_uint32), ("backing_size", c.c_uint64),
                ("loads", c.c_uint64), ("sectors", c.c_uint64),
                ("bytes", c.c_uint64)]


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("no C compiler")
    lib = tmp_path_factory.mktemp("overlay") / "l1_overlay.dylib"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", *map(str, SRC), "-o", str(lib)],
                   check=True)
    d = c.CDLL(str(lib))
    d.l1_overlay_attach.argtypes = [c.POINTER(c.c_uint8), c.c_size_t]
    d.l1_overlay_attach.restype = c.c_int
    d.l1_overlay_boot.argtypes = [c.c_uint32, c.c_size_t]
    d.l1_overlay_boot.restype = c.c_int
    d.l1_overlay_load.argtypes = [c.c_void_p, c.c_size_t, c.c_uint32,
                                  c.c_size_t]
    d.l1_overlay_load.restype = c.c_int
    d.l1_overlay_release.argtypes = []
    d.l1_overlay_release.restype = c.c_int
    d.l1_overlay_stats_get.argtypes = []
    d.l1_overlay_stats_get.restype = Stats
    return d


@pytest.fixture(autouse=True)
def _clean(dll):
    dll.l1_overlay_release()
    yield
    dll.l1_overlay_release()


def _ptr(blob):
    """bytes -> const uint8_t* (ctypes won't auto-convert with argtypes set)."""
    return c.cast(blob, c.POINTER(c.c_uint8))


def _boot(dll, blob):
    assert dll.l1_overlay_attach(_ptr(blob), len(blob)) == 1
    assert dll.l1_overlay_boot(0, len(blob)) == 1


def _image(n_slots=3, slot_len=1024):
    """Synthetic backing image: slot i = pattern (i, 0x80+i) repeated to
    exactly slot_len bytes, so slot i starts at backing offset i*slot_len."""
    out = bytearray()
    for i in range(n_slots):
        pat = bytes((i, 0x80 + i))
        out += (pat * (slot_len // 2 + 1))[:slot_len]
    return bytes(out)


def test_load_roundtrip(dll):
    blob = _image()
    _boot(dll, blob)
    slot_len = 1024
    slot = c.create_string_buffer(slot_len)
    # slot 1 starts at backing offset slot_len.
    assert dll.l1_overlay_load(slot, slot_len, slot_len, slot_len) == 1
    assert slot.raw == blob[slot_len:2 * slot_len]
    st = dll.l1_overlay_stats_get()
    assert st.loads == 1 and st.bytes == slot_len and st.sectors == 0


def test_load_at_offset_within_slot(dll):
    blob = _image()
    _boot(dll, blob)
    slot = c.create_string_buffer(1024)
    # Load the second half of slot 2's payload into the first half of the slot.
    assert dll.l1_overlay_load(slot, 1024, 2 * 1024 + 512, 512) == 1
    assert slot.raw[:512] == blob[2 * 1024 + 512: 2 * 1024 + 1024]
    assert dll.l1_overlay_stats_get().loads == 1


def test_load_errors_before_boot(dll):
    slot = c.create_string_buffer(64)
    assert dll.l1_overlay_load(slot, 64, 0, 64) == 0
    st = dll.l1_overlay_stats_get()
    assert (st.attached, st.booted, st.loads, st.bytes) == (0, 0, 0, 0)


def test_attach_rejects_without_release(dll):
    blob = _image()
    assert dll.l1_overlay_attach(_ptr(blob), len(blob)) == 1
    st0 = dll.l1_overlay_stats_get()
    assert dll.l1_overlay_attach(_ptr(blob), len(blob)) == 0
    assert dll.l1_overlay_attach(None, 0) == 0
    st1 = dll.l1_overlay_stats_get()
    assert (st1.attached, st1.backing_size, st1.loads) == \
           (st0.attached, st0.backing_size, st0.loads)


def test_boot_requires_attached_size(dll):
    blob = _image()
    assert dll.l1_overlay_boot(0, len(blob)) == 0  # nothing attached
    assert dll.l1_overlay_attach(_ptr(blob), len(blob)) == 1
    assert dll.l1_overlay_boot(0, len(blob) - 1) == 0  # size mismatch
    assert dll.l1_overlay_boot(0, len(blob)) == 1
    assert dll.l1_overlay_boot(0, len(blob)) == 0  # already booted


def test_boot_zero_size_fails(dll):
    assert dll.l1_overlay_boot(0, 0) == 0


def test_load_bounds_errors(dll):
    blob = _image(n_slots=2, slot_len=512)
    _boot(dll, blob)
    slot = c.create_string_buffer(512)
    assert dll.l1_overlay_load(None, 512, 0, 512) == 0        # null slot
    assert dll.l1_overlay_load(slot, 512, 0, 0) == 0          # zero length
    assert dll.l1_overlay_load(slot, 16, 0, 17) == 0          # n > slot_cap
    assert dll.l1_overlay_load(slot, 512, len(blob), 1) == 0  # offset past end
    assert dll.l1_overlay_load(slot, 512, len(blob) - 1, 2) == 0  # straddle end
    st = dll.l1_overlay_stats_get()
    assert st.loads == 0 and st.bytes == 0


def test_stats_counters(dll):
    blob = _image(n_slots=2, slot_len=256)
    _boot(dll, blob)
    st = dll.l1_overlay_stats_get()
    assert st.attached == 1 and st.booted == 1
    assert st.backing_size == len(blob)
    assert st.sectors == 0  # host backend reads from RAM, no SD sectors
    slot = c.create_string_buffer(256)
    assert dll.l1_overlay_load(slot, 256, 0, 256) == 1
    assert dll.l1_overlay_load(slot, 256, 256, 256) == 1
    st = dll.l1_overlay_stats_get()
    assert st.loads == 2 and st.bytes == 512


def test_release_resets_and_rejects_twice(dll):
    blob = _image()
    _boot(dll, blob)
    assert dll.l1_overlay_release() == 1
    st = dll.l1_overlay_stats_get()
    assert (st.attached, st.booted, st.lba_base, st.backing_size,
            st.loads, st.sectors, st.bytes) == (0, 0, 0, 0, 0, 0, 0)
    assert dll.l1_overlay_release() == 0
    assert dll.l1_overlay_attach(_ptr(blob), len(blob)) == 1  # re-attach


def test_reload_after_boot(dll):
    blob = _image(n_slots=2, slot_len=512)
    _boot(dll, blob)
    slot = c.create_string_buffer(512)
    assert dll.l1_overlay_load(slot, 512, 0, 512) == 1
    first = slot.raw
    assert dll.l1_overlay_load(slot, 512, 512, 512) == 1
    assert slot.raw != first
    assert slot.raw == blob[512:1024]