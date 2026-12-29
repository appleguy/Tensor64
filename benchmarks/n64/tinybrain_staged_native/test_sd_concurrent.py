"""Drive the production TBZC main using the shared bounded PI register mock."""
from pathlib import Path
import os
import subprocess
import unittest
import test_roll
from sd_concurrent_receipt import validate, NO_CART

HERE = Path(__file__).resolve().parent

MODEL = r"""
#include "sd_concurrent.h"
#define TICKS_PER_SECOND 46875000
#define SP_WSTATUS_SET_HALT 1
#define SP_WSTATUS_CLEAR_INTR 0
#define t64_crash_recovery_install() ((void)0)
#define t64_status_init(...) ((void)0)
#define t64_status_update(...) ((void)0)
#define t64_status_idle(...) longjmp(failed,999)
#define debug_init_isviewer() ((void)0)
#define debug_init_usblog() ((void)0)
#define sc64aux_poll() ((void)0)
#define wait_ms(n) ((void)0)
static unsigned sc64aux_irq_count(void) { irq_count=1; return polls++ ? 1 : 0; }
static unsigned sc64aux_last_message(void) { return 0x54425a43; }
static unsigned rate,arm,read_count,issued_while_busy;
static uint32_t v8c_read(uint32_t a) {
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (a==V8C_MODE) return mode<<16;
    if (a==V8C_ARG1) return a1;
    if (a==V8C_CMD) return cmd;
    if (a==V8C_LIST) {
        unsigned raw=(head<<16)|tail;
        if (!on) return raw;
        raw|=V8S_ON|(rate<<22);
        if (head==tail) return raw;
        if (arm==4 && fault==2) return raw&~V8S_RATE;
        if (arm==4 && fault==3) ++epoch;
        if (arm==4 && fault==4) return raw|V8S_BUSY;
        if (!delay++) return raw|0x08008000;
        staged[head&1]=ring[head*4+3];
        head++;
        return raw+0x10000;
    }
    if (fault==5 && arm==4 && tail && a==ZC_B+ZC_BYTES) return 1;
    return 0;
}
static void v8c_write(uint32_t a,uint32_t v) {
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (a==V8C_MODE) { assert(!on); mode=0x5b00|(v&255); return; }
    if (a==V8C_LIST) {
        if (!v) { assert(on && head==tail); on=rate=0; return; }
        assert(!on && mode==0x5b06);
        ++arm;
        assert(v==(arm>2 ? 0x5d415353u : 0x5353u));
        on=1; rate=arm>2 && fault!=6; head=tail=read_count=0;
        return;
    }
    if (a==V8S_TAIL) {
        assert(on && head==tail && v==tail+1 && v<=32);
        unsigned *d=ring+4*tail;
        assert(d[0]==0x3f5 && d[1]==zc_page(tail)-0x10000000 &&
               d[2]==32768 && d[3]==V8C_FIRST+64*tail);
        assert(tail==read_count+(!(arm&1) && tail));
        tail++; delay=0; return;
    }
    if (a>=V8S_RING && a<V8S_RING+512) {
        assert(on && (a-V8S_RING)/16==tail);
        ring[(a-V8S_RING)/4]=v; return;
    }
    assert(!on);
    if (a==V8C_ARG0) a0=v;
    else if (a==V8C_ARG1) a1=v;
    else {
        assert(a==V8C_CMD); cmd=v;
        if (cmd=='i') a1=7;
        if (cmd=='I') lba=a0;
        if (cmd=='s') assert(a0==V8C_CART && a1==128);
    }
}
static void dma_read_raw_async(void *p,unsigned a,unsigned n) {
    assert(tuple==V8C_PWD0 && mode==0x5b06 && !pi_status);
    if (on) {
        assert(n==32768 && a==zc_page(read_count) && read_count<head);
        if (head!=tail) {
            assert(!(arm&1) && head==read_count+1 && a!=zc_page(head));
            ++issued_while_busy;
        }
        lba=staged[read_count&1];
        assert(lba==V8C_FIRST+64*read_count);
        read_count++;
    } else assert(n==65536 && a==V8C_CART);
    for (unsigned i=0;i<n;i+=512) memset((uint8_t*)p+i,(lba-V8C_FIRST+i/512)%251,512);
    if (fault==1 && arm==4 && read_count==32) ((uint8_t*)p)[n-1]^=1;
    pi_status=1;
}
#define main guest_main
"""
RUN = r"""
#undef main
int main(int argc,char **argv) {
    assert(argc==2);
    fault=atoi(argv[1]); tick=0xffffffe0;
    int why=setjmp(failed);
    if (!why) guest_main();
    static const unsigned expected[]={999,999,278,278,280,277,999};
    assert(why==expected[fault]);
    if (why==999) assert(!on && irq && pi_irq && !c.active && !c.acquired && c.quiesced);
    else assert(c.acquired && !c.quiesced && !irq && !pi_irq);
    if (!fault) assert(issued_while_busy==62 && c.calls==144);
}
"""


class TestConcurrent(unittest.TestCase):
    def test_guest_and_wire(self):
        base = (HERE/"expert_list_model.c").read_text().split('#include "packed_kernels.h"')[0]
        base = base.replace("n==28672", "n<=1048576")
        body = (HERE/"sd_concurrent.c").read_text()
        folder = Path(os.environ.get("T64_TEST_DIR", HERE))
        exe = folder/f"tbzc-{os.getpid()}"
        self.addCleanup(exe.unlink, missing_ok=True)
        subprocess.run(["cc","-std=c11","-Werror","-I",str(HERE.parent/"tinybrain"),
                        "-I",str(HERE),"-x","c","-","-o",str(exe)],
                       input=base+MODEL+body[body.index("#define NAME"):]+RUN,
                       check=True,text=True,env=dict(os.environ,TMPDIR=str(folder)))
        logs = [subprocess.check_output([str(exe),str(k)],text=True) for k in range(7)]
        self.assertEqual(validate(logs[0])["arms"][3]["busy"],31)
        self.assertFalse(validate(NO_CART,physical=False)["physical"])
        for bad in logs[1:]+[NO_CART,logs[0].splitlines()[-1],logs[0].replace("diff=0","diff=1"),
                             logs[0].replace("busy=31","busy=32"),logs[0].replace("echo=804","echo=800"),
                             logs[0].replace("guards=1","guards=0")]:
            with self.assertRaises(ValueError):
                validate(bad)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
