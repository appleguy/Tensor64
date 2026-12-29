"""Step5r2 start/status and PI integrity replay against a scripted LIST register."""
import unittest

import test_roll


PROBE = r"""
#include "v8_image_c_sd_probe.h"
static _Alignas(64) uint8_t reference[V8S_MIB], payload[V8S_BYTES];
static struct v8_image_c c;
static struct v8s_sweep report;
static unsigned rate,phase,sticky,fast_starts,starts,reads,descriptor[4],checked;
static unsigned expected_rate;
enum { OK, OLD, BAD_JOB, TIMEOUT, WRONG, LOST, STALL, STUCK_OFF, OUTER,
       BAD_CONTROL, RESET, RATE_DROP, BAD_RECOVERY };
static uint32_t v8c_read(uint32_t addr) {
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (addr==V8C_MODE) return mode<<16;
    if (addr==V8C_CMD) return cmd;
    if (addr==V8C_ARG1) return a1;
    if (addr==V8C_CART-4 || addr==V8C_CART+65536)
        return fault==OUTER && rate && tail;
    assert(addr==V8C_LIST);
    if (!on) return sticky|(head<<16)|tail;
    if (!tail) checked=1;
    if (rate && tail && fault==LOST) return 0;
    unsigned raw=0x80000000u|(rate<<22)|(head<<16)|tail;
    if (head==tail) return raw;
    if (rate && fault==RESET) ++epoch;
    if (rate && fault==RATE_DROP) return (raw&~0xc00000u)|0x08008000u;
    if (rate && fault==STALL) return raw|0x08008000u;
    if (rate && phase==3 && tail==4 &&
        (fault==TIMEOUT || fault==BAD_JOB || fault==BAD_RECOVERY)) {
        sticky=fault==TIMEOUT ? 0x60000000u : 0x50000000u;
        if (!polls++) return raw|sticky|0x0c008000u;
        return (raw&~0xc00000u)|sticky|0x0f000000u;
    }
    if (!polls++) return raw|0x08008000u;
    lba=descriptor[3];
    ++head;
    return raw+0x10000;
}
static void v8c_write(uint32_t addr,uint32_t val) {
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (addr==V8C_MODE) { assert(!on); mode=0x5b00|(val&255); return; }
    if (addr==V8C_LIST) {
        assert(mode==0x5b06);
        if (!val) {
            assert(on && (head==tail || sticky));
            if (fault!=STUCK_OFF || !rate) on=rate=0;
            return;
        }
        assert(!on);
        ++starts;
        if (val!=0x5353) {
            assert(val==(0x5d005353u|(expected_rate<<16)|(((val>>20)&7)<<20)));
            phase=(val>>20)&7;
            rate=fault==OLD ? 0 : expected_rate;
            ++fast_starts;
        }
        head=tail=sticky=checked=0; on=1;
        return;
    }
    if (addr==V8S_TAIL) {
        assert(on && checked && head==tail && val==tail+1 && val<=16);
        assert(descriptor[0]==0x7f5 && descriptor[1]==0x02000200 &&
               descriptor[2]==65536 && descriptor[3]==V8C_FIRST+tail*128);
        tail=val; polls=0;
        return;
    }
    if (addr>=V8S_RING) {
        assert(on && checked && addr>=V8S_RING+tail*16 && addr<V8S_RING+(tail+1)*16);
        descriptor[(addr>>2)&3]=val;
        return;
    }
    assert(!on);
    if (addr==V8C_ARG0) a0=val;
    else if (addr==V8C_ARG1) a1=val;
    else {
        assert(addr==V8C_CMD);
        cmd=val;
        if (cmd=='i') a1=7;
        if (cmd=='I') lba=a0;
        if (cmd=='s') assert(a0==V8C_CART && a1==128);
    }
}
static void dma_read_raw_async(void *p,unsigned a,unsigned n) {
    assert(tuple==V8C_PWD0 && mode==0x5b06 && !pi_status && a==V8C_CART && n==65536);
    assert(!on || (head==tail && !sticky && p==payload));
    memset(p,(lba-V8C_FIRST)/128+1,n);
    if (on && tail==4 && ((rate && phase==3 && fault==WRONG) ||
        (!rate && (fault==BAD_CONTROL || (fault==BAD_RECOVERY && fast_starts)))))
        ((uint8_t*)p)[65535]^=1;
    reads++; pi_status=1;
}
static void run(void) {
    c=(struct v8_image_c){0};
    tuple=V8C_BOOT; mode=0x5b00; tick=0xfffffe00u;
    pi_status=epoch=head=tail=on=sticky=fast_starts=starts=reads=rate=0;
    irq=pi_irq=1;
    assert(!v8_image_c_begin(&c));
    assert(v8c_sd_sweep(&c,V8C_FIRST,3,1,1,reference,payload,&report)<0);
    assert(v8c_sd_sweep(&c,V8C_FIRST,1,1,1,reference,reference,&report)<0);
    assert(v8c_sd_sweep(&c,V8C_FIRST+V8C_COUNT-128,1,1,1,reference,payload,&report)<0);
    assert(!starts && !reads);
    int rc=v8c_sd_sweep(&c,V8C_FIRST,expected_rate,255,1,reference,payload,&report);
    if (fault==BAD_CONTROL) assert(rc<0 && !fast_starts);
    else if (fault==BAD_RECOVERY) assert(rc<0 && fast_starts==4 && report.recovery.mismatch_bytes==1);
    else if (fault==OLD) assert(rc<0 && fast_starts==1 && reads==32 && !report.phase[0].posted);
    else if (fault==BAD_JOB || fault==TIMEOUT || fault==WRONG) {
        struct v8s_result *r=&report.phase[3];
        assert(rc==247 && fast_starts==8 && r->failed_lba==V8C_FIRST+384);
        assert(r->bad_jobs==(fault==BAD_JOB) && r->timeouts==(fault==TIMEOUT));
        assert(r->mismatch_bytes==(fault==WRONG) && r->compared==3+(fault==WRONG));
        assert(report.recovery.compared==16 && !report.recovery.mismatch_bytes);
    } else {
        assert(!fault && rc==255 && reads==160 && fast_starts==8);
        for (unsigned p=0;p<8;p++) {
            assert(report.phase[p].start==(0x5d005353|(p<<20)|(expected_rate<<16)));
            assert(report.phase[p].compared==16 && report.phase[p].echo==(0x80000000u|(expected_rate<<22)));
        }
        assert(v8c_sd_sweep(&c,V8C_FIRST,expected_rate,8,2,reference,payload,&report)==8);
        assert(report.phase[3].compared==32);
    }
    assert(!on && mode==0x5b00 && c.calls==reads && c.stages==reads);
    assert(!v8_image_c_finish(&c) && c.quiesced && irq && pi_irq);
}
int main(void) {
    unsigned retained[]={0,0,0,0,0,273,273,274,270,0,273,273,0};
    for (expected_rate=1;expected_rate<=2;expected_rate++) {
        for (fault=0;fault<=BAD_RECOVERY;fault++) {
            int why=setjmp(failed);
            if (!why) run();
            else assert(c.active && c.acquired && !c.quiesced);
            assert(why==retained[fault]);
        }
    }
}
"""


class TestProbe(unittest.TestCase):
    def test_step5r2(self):
        test_roll.TestRoll.run_model(self, PROBE, max_bytes=1 << 20)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
