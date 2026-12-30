"""Run TBZS against the same register and memory model as TBZC."""
import os
from pathlib import Path
import subprocess
import unittest

from sd_sizes_receipt import validate, NO_CART, END
from test_sd_concurrent import MODEL as ZC

HERE = Path(__file__).resolve().parent
MODEL = ZC.split('static unsigned rate,')[0].replace("54425a43", "54425a53") + r"""
static unsigned arm,reads,overlap;
static uint32_t v8c_read(uint32_t a) {
    assert(!pi_status && tuple==V8C_BOOT && !irq && !pi_irq);
    if (a==V8C_MODE) return mode<<16;
    if (a==V8C_ARG1) return a1;
    if (a==V8C_CMD) return cmd;
    if (a==V8C_LIST) {
        if (!on) return (head<<16)|tail;
        if (arm==3 && tail && fault==2) return 0x80000000|tail;
        if (arm==3 && tail && fault==3) epoch++;
        if (arm==3 && tail && fault==4) return 0x80400000|tail|0x8000;
        if (arm==3 && tail && fault==5) return 0x80450004;
        if (head<tail && (fault==7 || ++delay%4==0)) {
            staged[head%(arm==17 ? 2 : 4)]=ring[head*4+3];
            head++;
        }
        return 0x80400000|(head<<16)|tail|(head==tail ? 0 : 0x08008000);
    }
    if (fault==6 && arm==3 && tail && a==0x12000800-4) return 1;
    return 0;
}
static void v8c_write(uint32_t a,uint32_t v) {
    assert(!pi_status && tuple==V8C_BOOT && !irq && !pi_irq);
    if (a==V8C_MODE) { assert(!on); mode=0x5b00|(v&255); return; }
    if (a==V8C_LIST) {
        if (!v) { assert(on && reads==head && head==tail); on=0; return; }
        assert(!on && mode==0x5b06 && v==0x5d415353);
        arm++; on=1; reads=head=tail=delay=0;
        return;
    }
    if (a==V8S_TAIL) {
        assert(on && v==tail+1 && v-reads<=4);
        unsigned *d=ring+tail*4;
        unsigned n=arm==17 ? 64 : (unsigned[]){1,2,37,56}[(arm-1)/4];
        assert(d[0]==((n-1)<<4|5) && d[2]==n*512 && d[3]==V8C_FIRST+64*tail);
        assert(d[1]==(arm==17 ? zc_page(tail)-0x10000000 : 0x02000800+(tail%4)*0x8000));
        tail++; return;
    }
    if (a>=V8S_RING && a<V8S_RING+512) {
        assert(on && (a-V8S_RING)/16==tail);
        ring[(a-V8S_RING)/4]=v;
        return;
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
        assert(reads<head && n==ring[reads*4+2] && a==0x10000000+ring[reads*4+1]);
        if (tail>head) overlap++;
        lba=staged[reads%(arm==17 ? 2 : 4)];
        assert(lba==V8C_FIRST+64*reads);
        reads++;
    } else assert(n==65536 && a==V8C_CART);
    for (unsigned i=0;i<n;i+=512) memset((uint8_t*)p+i,(lba-V8C_FIRST+i/512)%251,512);
    if (fault==1 && arm==3 && reads==16) ((uint8_t*)p)[n-1]^=1;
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
    static const unsigned expected[]={999,999,285,285,285,285,284,999};
    assert(why==expected[fault]);
    if (why==999) assert(!on && irq && pi_irq && !c.active && !c.acquired && c.quiesced);
    else assert(c.acquired && !c.quiesced && !irq && !pi_irq);
    if (!fault) assert(overlap==96 && c.calls==304);
}
"""


class TestSizes(unittest.TestCase):
    def test_wire(self):
        base = (HERE/"expert_list_model.c").read_text().split('#include "packed_kernels.h"')[0]
        base = base.replace("n==28672", "n<=1048576")
        guest = (HERE/"sd_sizes.c").read_text().split('#include "sd_concurrent.h"')[1]
        folder = Path(os.environ.get("T64_TEST_DIR", HERE))
        exe = folder/f"tbzs-{os.getpid()}"
        self.addCleanup(exe.unlink, missing_ok=True)
        subprocess.run(["cc","-std=c11","-Werror","-I",str(HERE.parent/"tinybrain"),
                        "-I",str(HERE),"-x","c","-","-o",str(exe)],
                       input=base+MODEL+guest+RUN,check=True,text=True,env=dict(os.environ,TMPDIR=str(folder)))
        logs = [subprocess.check_output([str(exe),str(k)],text=True) for k in range(8)]
        self.assertEqual(validate(logs[0])["arms"][2]["jobs"][0]["pre"],0x88418004)
        self.assertEqual(validate(logs[7])["arms"][2]["jobs"][0]["after"],0x80420004 | 0x08008000)
        self.assertFalse(validate(NO_CART, physical=False)["physical"])
        for invalid in [NO_CART, END, *logs[1:7], *[logs[0].replace(x,y,1) for x,y in (
                ("diff=0","diff=1"), ("policy=0","policy=1"), ("restore=", "missing="),
                ("ack=", "ack=99999999999"), ("pre=88418004","pre=88408004"),
                ("release=1","release=0"), ("guards=1","guards=0"), ("k=0","k=3"))]]:
            with self.assertRaises(ValueError):
                validate(invalid)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
