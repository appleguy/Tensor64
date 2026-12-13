"""Exercise the production branch without a ROM, a private model or a console."""
import hashlib
from pathlib import Path
import shutil
import subprocess

import pytest
from benchmarks.n64.l1_decoder import start_heads as heads


def test_segments(monkeypatch):
    payload = bytes(range(64))
    image = {"pivot": 32, "logical_bytes": 64, "segments": [[256, 288], [512, 544]]}
    meta = dict(image=image, capsule=hashlib.sha256(payload).hexdigest())
    base = heads.BUS0 + 256
    definitions = dict(L1_PIVOT=32, L1_BASE0=base, L1_BASE1=base+256, L1_CART_BYTES=64)
    fetches = [("cold", 0, 32, "a"), ("hot", 32, 16, "b"), ("hot", 0, 16, "c")]
    monkeypatch.setattr(heads, "parse_model", lambda x: ([], [], [], definitions))
    monkeypatch.setattr(heads, "starts", lambda *args: fetches)
    entries, items, _ = heads.build(payload, meta, "", 0)
    assert entries == [(base, payload[:16]), (base+256, payload[32:48])]
    assert len(items) == 3
    with pytest.raises(ValueError, match="mismatch"):
        heads.build(payload[::-1], meta, "", 0)
    with pytest.raises(ValueError, match="balance"):
        heads.build(payload, meta, "", 3)
    for start, size in ((0, 8), (24, 16), (16, 32), (56, 16), (32, 17), (1, 24), (-8, 32)):
        fetches[-1] = ("hot", start, size, "c")
        with pytest.raises(ValueError):
            heads.build(payload, meta, "", 1)


def test_first_sixteen(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler needed")
    # Copy the real header to a clean include directory, never overwrite generated tables.
    shutil.copyfile(Path(__file__).with_name("start_heads.h"), tmp_path / "start_heads.h")
    (tmp_path / "start_heads.inc").write_text("""
static const uint32_t start_bus[] = {0x10000100,0x10000110,0x10000200};
static const uint32_t start_word[][4] = {
    {1,2,3,4}, {0x80001234, 0, 0xffffffff, 0x0000ffff}, {4,3,2,1}
};
""")
    (tmp_path / "check.c").write_text(r"""
#include <stdint.h>
#include <setjmp.h>
#include <assert.h>
#include <string.h>
static uint32_t buf[5];
static jmp_buf err;
static void l1_fail(int line) { longjmp(err,line); }
#define L1_START_PTR(dst) buf
#define debugf(...) ((void)0)
#include "start_heads.h"

static void reject(uint32_t bus, uint32_t dst, unsigned n) {
    unsigned seen = l1_starts_seen;
    if (!setjmp(err)) { l1_check_start(bus, dst, n); assert(0); }
    assert(l1_starts_seen == seen);
}
int main(void) {
    for (unsigned i=0;i<L1_STARTS;i++) {
        memcpy(buf,start_word[i],16);
        l1_check_start(start_bus[i],8,16);
        for (unsigned b=0;b<128;b++) {
            buf[b/32] ^= UINT32_C(1)<<(b%32);
            reject(start_bus[i],8,24);
            buf[b/32] ^= UINT32_C(1)<<(b%32);
        }
        /* Deliberate negative control. A later-word error is out of scope. */
        buf[4] ^= 1;
        l1_check_start(start_bus[i],8,24);
        reject(start_bus[i],8,8);
        reject(start_bus[i],4,24);
        reject(start_bus[i],8,17);
        reject(start_bus[i]+8,8,16);
        reject(start_bus[i]-8,8,16);
    }
    assert(l1_starts_seen == 2*L1_STARTS);
    return 0;
}
""")
    target = tmp_path / "check"
    subprocess.run([cc, "-std=c11", "-Wall", "-Werror", "-O2", str(tmp_path / "check.c"),
                    "-o", str(target)], check=True, timeout=45)
    subprocess.run([str(target)], check=True, timeout=10)
