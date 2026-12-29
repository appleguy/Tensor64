"""Exercise actual generated cache policy and both full receipt arms."""
import os
from pathlib import Path
import subprocess
import unittest

from scale_cache import PACKETS, emit_policy, prepare
from scale_cache_receipt import validate
from test_down_cache_receipt import sample as down


def sample(tokens=(31928,21661,25,7), *, scale):
    tag = "TBZT" if scale else "TBZI"
    rows = down(tokens,indexed=True).replace("TBDX,",tag+",").replace("tbdx29",tag.lower()+"29").splitlines()
    pos = next(j for j,r in enumerate(rows) if ",PAGES," in r)
    extra = []
    for i in range(len(tokens)+1):
        for s in range(2):
            counts = [0]*7
            if i and not s:
                counts = [25, 16*48+156, 282, 282, 24, 153, 0]
                if i==1:
                    counts = [25, 16*150+324, 12*75-6, 12*75-6, 48, 307, 0]
            elif i>=2:
                counts = [int(i==2),168,0,0,24,153,int(i>2)]
            if scale:
                j = next(j for j,r in enumerate(rows) if f",DCACHE,i={i},slot={s}," in r)
                rows[j] = rows[j].replace(f"indexed={sum(counts)},",f"indexed={counts[0]},")
            extra.append(f"{tag},SCALE,i={i},slot={s}" +
                         "".join(f",{k}={v}" for k,v in zip(("full","q4","d4","d6","v","h","t"),counts)))
    rows[pos:pos] = extra
    return "\n".join(rows)


class TestScaleCache(unittest.TestCase):
    def test_arithmetic(self):
        for tokens in ((1,), (6,7), (2,6,1), (31928,21661,25,7), (3,6,8,12)):
            for scale in (False,True):
                raw = sample(tokens,scale=scale)
                out = validate(raw,scale=scale)
                self.assertEqual(len(out["phases"]),len(tokens)+1)
                for p in out["phases"][1:]:
                    ops = sum(b["visits"] for b in p["scale"])
                    self.assertEqual(ops < 512*p["direct_calls"], scale)
                with self.assertRaises(ValueError):
                    validate(raw,scale=not scale)
                old,new=("TBZT","TB4T") if scale else ("TBZI","TB4I")
                strip=raw.replace(old+",",new+",").replace(old.lower()+"29",new.lower()+"29")
                measured=validate(strip,scale=scale,strip=True)
                self.assertEqual(measured["phases"],out["phases"])
                for receipt,arm,kind in ((strip,scale,False),(raw,scale,True),
                                         (strip,not scale,True),
                                         (strip.replace(new.lower()+"29",old.lower()+"29"),scale,True)):
                    with self.assertRaises(ValueError):
                        validate(receipt,scale=arm,strip=kind)

    def test_changes(self):
        raw = sample(scale=True)
        row = next(r for r in raw.splitlines() if ",SCALE,i=3,slot=1," in r)
        for bad in (raw.replace(row+"\n",""), raw.replace(row,row+"\n"+row),
                    raw.replace(row,row.replace("h=153,t=1","h=154,t=0")),
                    raw.replace("indexed=25","indexed=24",1),raw.replace("full=25","full=24",1),
                    raw.replace("TBZT,SCALE","TBZI,SCALE",1),raw.replace("ticks=0","ticks=1",1)):
            self.assertNotEqual(bad,raw)
            with self.assertRaises(ValueError):
                validate(bad,scale=True)

    def test_policy(self):
        for name,n in zip(("q4","d4","d6","v","h","t"),(48,32,16,192,39,27)):
            self.assertEqual(prepare(name)["lines"],n)
            self.assertEqual(prepare(name,native_write=True),prepare(None))
            self.assertLessEqual(PACKETS[name]["valid"],PACKETS[name]["backing"])
        folder = Path(os.environ.get("T64_TEST_DIR",Path(__file__).parent))
        exe = folder/f"scale-policy-{os.getpid()}"
        self.addCleanup(exe.unlink,missing_ok=True)
        code = r"""
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define TAG "TBZT"
#define debugf(...) ((void)0)
#define MR_SP_JOINED 1
#define SC_LINE(p) visit(p)
static unsigned dc_mode=4,owner,all,ranges;
static _Alignas(64) uint8_t a[65536],hp_second[65536],scratch[512];
static uint8_t *dst,seen[4096];
static void *tbmd_packet(void) { return a; }
#define v8c_retain(c,r) abort()
static void data_cache_writeback_invalidate_all(void) { all++; }
static void data_cache_hit_writeback_invalidate(void *p,unsigned n) {
    assert(p==scratch && n==512); ranges++;
}
static void visit(uint8_t *p) {
    assert(p>=dst && p<dst+65536 && !((uintptr_t)p&15));
    assert(!seen[(p-dst)/16]++);
}
""" + emit_policy() + r"""
int main(void) {
    const unsigned bytes[]={0,28672,18944,27136,52224,65536,45568};
    const unsigned op[]={0,5,7,7,3,9,9};
    const unsigned len[]={0,28416,18944,26880,52224,65520,45360};
    const unsigned stride[]={0,1184,1184,1680,2176,1680,1680};
    const unsigned prefix[]={0,1152,1152,1664,2048,1664,1664};
    for(unsigned s=0;s<2;s++) for(unsigned i=1;i<=6;i++) for(unsigned j=1;j<=6;j++){
        dst=s?hp_second:a;
        all=sc_previous[s]=0; owner=op[i];
        assert(dc_prepare(dst,bytes[i])==(s|4) && all==1);
        memset(seen,0,sizeof seen); owner=op[j];
        assert(dc_prepare(dst,bytes[j])==(s|(i<<3)) && all==1);
        for(unsigned x=0;x<65536;x+=16)
            assert(seen[x/16]==(x<len[i] && x%stride[i]>=prefix[i]));
    }
    assert(dc_prepare(scratch,512)==2 && ranges==1);
    assert(!sc_previous[0] && sc_previous[1]==6);
    assert(dc_prepare(a,45568)==4 && all==2);
    dc_mode=3;
    assert(dc_prepare(a,45568)==(4|(6<<3)) && all==3);
}
"""
        subprocess.run(["cc","-x","c","-std=c11","-o",str(exe),"-"],input=code,
                       text=True,check=True,env=dict(os.environ,TMPDIR=str(folder)))
        subprocess.run([str(exe)],check=True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
