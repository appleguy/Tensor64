"""Host register model for single-landing guarded rolling LIST."""
import os
from pathlib import Path
import subprocess
import unittest

HERE = Path(__file__).resolve().parent

MODEL = r"""
static _Alignas(64) unsigned char packet[28672];
#define V8C_ROLL_RAM packet
static inline bool v8c_hp_pending(void) { return false; }
#include "v8_image_c_ahead.h"
#include "v8_image_c_pages.h"
#include "v8_image_c_roll.h"
static struct v8_image_c c;
static unsigned delivered,changed,session_size;
static unsigned ns(unsigned j) { return j%28<16 ? 56 : (session_size==532 ? 53 : 37); }
static unsigned key(unsigned j) { return 0x02000000u | ((j/28)<<8) | (j%28); }
static unsigned sector(unsigned j) { return V8C_PACKED_FIRST+56*j; }
static uint32_t v8c_read(uint32_t a) {
    assert(!pi_status && tuple==V8C_BOOT);
    if (a==V8C_MODE) return mode<<16;
    if (a==V8C_LIST) {
        if (!on) return 0;
        if (tail>=68 && fault==1) return 0;
        if (tail>=68 && fault==2) return V8R_ON|0x40000000u|(tail&63);
        if (tail>=68 && fault==3) return V8R_ON|(((v8c_roll.head-1u)&63u)<<16)|(tail&63);
        if (tail>=68 && fault==4) ++epoch;
        if (head<tail && ++polls>delay) {
            unsigned *p=ring+4*(head&63);
            assert(p[0]==((ns(head)-1)<<4|5) && p[2]==ns(head)*512);
            assert(p[1]==0x02000800+(head%4)*32768 && p[3]==sector(head));
            staged[(p[1]-0x02000800)/32768]=p[3];
            head++;
            polls=0;
        }
        return V8R_ON|((head&63)<<16)|(tail&63)|(head==tail?0:0x08008000);
    }
    assert(!on);
    if (!mode || (fault==5 && delivered==session_size)) return a^1;
    return a;
}
static void v8c_write(uint32_t a,uint32_t v) {
    assert(!pi_status && tuple==V8C_BOOT);
    if (a==V8C_MODE) { assert(!on); mode=0x5b00|(v&255); return; }
    assert(mode==0x5b06);
    if (a==V8C_LIST) {
        if (v) { assert(!on && v==0x5353); on=1; }
        else { assert(on && head==tail && delivered==session_size); on=0; }
    } else if (a==V8R_TAIL) {
        assert(on && v==((tail+1)&63) && tail-delivered<4);
        if (head<tail) ++changed;
        ++tail;
    } else {
        assert(on && a>=V8R_RING && (a-V8R_RING)/16==(tail&63) && tail-delivered<4);
        ring[(a-V8R_RING)/4]=v;
    }
}
static void dma_read_raw_async(void *p,unsigned a,unsigned n) {
    assert(on && tuple==V8C_PWD0 && !pi_status && p==packet);
    assert(a==0x12000800+(delivered%4)*32768 && n==ns(delivered)*512);
    assert(staged[delivered%4]==sector(delivered) && head>delivered);
    pi_status=fault==6 ? 4 : 1;
    ++delivered;
}
static void run(unsigned count,unsigned width) {
    head=tail=polls=delivered=changed=0;
    session_size=count;
    unsigned before=c.calls;
    uint64_t select=c.select_ticks,sd=c.sd_ticks;
    v8c_roll_begin(&c);
    for (unsigned j=0;j<count;j++) {
        for (unsigned k=v8c_roll.posted;k<count && k<j+width;k++)
            v8c_roll_submit(&c,key(k),sector(k),ns(k),k%4);
        if (fault==7) v8c_roll_finish(&c);
        if (fault==8) v8c_roll_submit(&c,key(4),sector(4),56,0);
        if (fault!=9) v8c_roll_ready(&c,key(j),sector(j),ns(j),j%4);
        v8c_roll_start(&c,key(j),sector(j),ns(j),j%4,packet+(fault==10?16:0));
        assert(v8c_roll_pending());
        if (fault==11) v8c_roll_submit(&c,key(4),sector(4),56,0);
        v8c_roll_join(&c,key(j)+(fault==12),sector(j)+(fault==13),ns(j)+(fault==14),j%4,packet);
        assert(!v8c_roll_pending() && tuple==V8C_BOOT);
    }
    v8c_roll_finish(&c);
    assert(!v8c_roll.owner && !on && mode==0x5b00 && c.calls==before+count);
    assert(v8c_roll.posted==count && v8c_roll.head==count && v8c_roll.joined==count);
    assert(c.stages==c.calls && c.calls==c.armed && c.calls==c.restored);
    assert(c.select_ticks-select==v8c_roll.setup+v8c_roll.publish+v8c_roll.close);
    assert(c.sd_ticks-sd==v8c_roll.wait && v8c_roll.close>=v8c_roll.settle &&
           v8c_roll.settle>=TICKS_FROM_MS(5));
    if (delay && width>1) assert(changed>0);
}
int main(void) {
    for (fault=0;fault<=14;fault++) {
        irq=pi_irq=epoch=pi_status=on=0;
        tuple=V8C_BOOT; mode=0x5b00;
        c=(struct v8_image_c){.active=true,.acquired=true};
        v8c_roll=(struct v8c_roll_state){0};
        int reason=setjmp(failed);
        if (reason) {
            const int why[]={0,252,252,252,252,257,255,257,253,255,255,250,254,254,254};
            assert(reason==why[fault] && v8c_roll.owner==&c && !c.quiesced && c.acquired);
            continue;
        }
        delay=9;
        run(532,4);
        assert(!fault);
        run(112,1);
        delay=0;
        run(532,1);
        run(112,4);
    }
}
"""


class TestRoll(unittest.TestCase):
    def test_rolling(self):
        # Reuse the bounded probe's CPU register primitives. This test drives
        # its own descriptor table and four independent scratch subranges.
        code = (HERE/"expert_list_model.c").read_text().split('#include "packed_kernels.h"')[0]
        code = code.replace("n==28672", "n<=28672")
        folder = Path(os.environ.get("T64_TEST_DIR", HERE))
        exe = folder/f"rolling-{os.getpid()}"
        self.addCleanup(exe.unlink,missing_ok=True)
        subprocess.run(["cc","-std=c11","-Werror","-x","c","-I",str(HERE.parent/"tinybrain"),
                        "-o",str(exe),"-"],check=True,input=code+MODEL,text=True,
                       env=dict(os.environ,TMPDIR=str(folder)))
        subprocess.run([str(exe)],check=True)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
