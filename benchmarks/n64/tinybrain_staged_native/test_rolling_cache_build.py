"""Exercise the emitted control and candidate under the same transfer history."""
import os
from pathlib import Path
import subprocess
import unittest

from rolling_cache_build import ARMS, cache_arm
from scale_cache import emit_policy


class RollingPolicy(unittest.TestCase):
    def test_transitions(self):
        folder = Path(os.environ.get("T64_TEST_DIR", Path(__file__).parent))
        exe = folder/f"rolling-policy-{os.getpid()}"
        self.addCleanup(exe.unlink, missing_ok=True)
        source = r"""
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#define TAG "TBRW"
#define BUILD "tbrw29"
#define debugf(...) ((void)0)
#define MR_SP_JOINED 1
#define v8c_retain(c,r) abort()
static const volatile unsigned dc_mode=4;
static unsigned owner, global, range, lines;
static _Alignas(64) uint8_t primary[65536], hp_second[65536], scratch[512];
static void *tbmd_packet(void) { return primary; }
static void data_cache_hit_writeback_invalidate(void *p,unsigned n) { range+=n; }
static void data_cache_writeback_invalidate_all(void) { global++; }
#define SC_LINE(p) (++lines)
""" + emit_policy() + r"""
int main(void) {
    const unsigned bytes[]={0,28672,18944,27136,52224,65536,45568};
    const unsigned op[]={0,5,7,7,3,9,9};
    const unsigned visits[]={0,48,32,16,192,39,27};
    unsigned scale=dc_mode==4;
    assert(dc_mode==EXPECTED);
    for (unsigned s=0;s<2;s++) for (unsigned i=1;i<=6;i++) for (unsigned j=1;j<=6;j++) {
        uint8_t *dst=s ? hp_second : primary;
        global=range=lines=sc_previous[s]=0;
        owner=op[i];
        assert(dc_prepare(dst,bytes[i])==(s|4*scale));
        assert(global==scale && !lines && range==(scale?0:bytes[i]));
        owner=op[j];
        assert(dc_prepare(dst,bytes[j])==(s|(i<<3)));
        assert(global==scale && lines==scale*visits[i]);
        assert(range==(scale?0:bytes[i]+bytes[j]));
        assert(sc_previous[s]==j);
    }
    range=0;
    assert(dc_prepare(scratch,512)==2 && range==512);
    assert(!sc_previous[0] && sc_previous[1]==6);
    owner=3;
    assert(dc_prepare(primary,28672)==4*scale);
    assert(dc_prepare(hp_second,28672)==(1|(6<<3)));
}
"""
        for arm, (_, mode) in ARMS.items():
            subprocess.run(["cc","-x","c","-std=c11",f"-DEXPECTED={mode}","-o",str(exe),"-"],
                           input=cache_arm(source,arm), text=True, check=True,
                           env=dict(os.environ,TMPDIR=str(folder)))
            subprocess.run([str(exe)],check=True)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
