"""Single LIST across native scratch, resident PI and rolling bypass jobs."""
import unittest

import test_roll

SESSION = r"""
#define V8C_ROLL_SESSION 1
#define V8C_ROLL_PREFETCH 1
#include "v8_image_c_ahead.h"
static bool hot;
static int rh_address(unsigned b,unsigned n,unsigned *s,bool *hit) {
    *s=0x10800800u; *hit=hot;
    return b==V8C_PACKED_FIRST+1505 && n==128;
}
#include "v8_image_c_head_pi.h"
#include "v8_image_c_roll.h"
static _Alignas(64) unsigned char ram[2][65536];
static struct v8_image_c c;
static unsigned page_word[4], stops, hints, starts, seen, checkpoint, enables;
static const unsigned hb=V8C_PACKED_FIRST+1505, hs=0x10800800u;
static uint32_t v8c_read(uint32_t a) {
    assert(tuple==V8C_BOOT && !pi_status);
    if (a==V8C_MODE) return mode<<16;
    if (a==V8C_LIST) {
        if (!on) return 0;
        if (fault==10 && tail) return V8R_ON|0x40000000|(tail&63);
        if (head<tail && ++polls==3) {
            unsigned *p=ring+4*(head&63), n=p[2]/512, source=p[1]+0x10000000;
            assert((p[0]&~4096u)==(((n-1)<<4)|5u));
            if (p[0]&4096u) { assert(n==37 || n==53); ++hints; }
            if (source==V8C_CART) {
                assert(n<=128 && p[3]==V8C_FIRST);
                for (unsigned i=0;i<4;i++) {
                    unsigned guard=v8c_roll_source(i/2)+(i%2 ? V8R_SIZE : -4);
                    if (guard<V8C_CART+n*512) ++page_word[i];
                }
                if (fault==4) ++page_word[3];
                checkpoint++;
            } else if (source==hs) {
                assert(!hot && n==128 && p[3]==hb);
            } else {
                assert(source==v8c_roll_source(seen%4));
                staged[seen++%4]=p[3];
            }
            ++head;
            polls=0;
        }
        return V8R_ON|((head&63)<<16)|(tail&63)|(head==tail?0:V8R_BUSY);
    }
    if (a==V8C_CART-4 || a==V8C_CART+65536) return fault==5 && checkpoint;
    for (unsigned i=0;i<4;i++)
        if (a==v8c_roll_source(i/2)+(i%2 ? V8R_SIZE : -4)) return page_word[i];
    return a;
}
static void v8c_write(uint32_t a,uint32_t v) {
    assert(tuple==V8C_BOOT && !pi_status);
    if (a==V8C_MODE) {
        assert(v==0x53430006 || (!on && v==0x53430000));
        if (v==0x53430006) ++enables;
        mode=0x5b00|(v&255);
    } else if (a==V8C_LIST) {
        assert(mode==0x5b06);
        if (v) { assert(!on && v==0x5353); on=1; starts++; }
        else { assert(on && head==tail); on=0; stops++; }
    } else if (a==V8R_TAIL) {
        assert(on && v==((tail+1)&63) && tail-head<4);
        ++tail;
    } else {
        assert(on && a>=V8R_RING && (a-V8R_RING)/16==(tail&63));
        ring[(a-V8R_RING)/4]=v;
    }
}
static void dma_read_raw_async(void *p,unsigned a,unsigned n) {
    assert(tuple==V8C_PWD0 && mode==0x5b06 && !pi_status && on);
    if (a==hs) assert(n==65536 && head==tail);
    else if (a==V8C_CART) assert(head==tail && checkpoint);
    else {
        struct v8c_roll_page *page=&v8c_roll.pages[v8c_roll.pending_page];
        assert(page->ready && page->seq<head && page->sectors*512==n);
        assert(staged[v8c_roll.pending_page]==page->lba);
    }
    pi_status=1;
}
static void serial(unsigned b,unsigned n,unsigned source,bool hit) {
#ifdef V8C_ROLL_PLANNED
    v8c_roll_serial_begin(&c,b,n,source,hit,ram[0]);
#else
    v8c_roll_serial_begin(&c,b,n,source,hit);
#endif
    if (fault==6) v8c_roll_finish(&c);
    if (fault==7) v8c_hp_start(&c,hb,128,hs,ram[1]);
    ++c.armed;
    v8c_tune(V8C_PWD0);
    dma_read_raw_async(ram[0],source,n*512);
    v8c_idle(&c);
    v8c_tune(V8C_BOOT);
    c.last_mode=v8c_peek(&c,V8C_MODE);
    v8c_roll_serial_end(&c,b+(fault==3),n,source);
    ++c.calls; ++c.restored;
}
#ifdef V8C_ROLL_PLANNED
static void run(void) {
    v8c_roll_begin_pi(&c,ram[0],65536,ram[1],65536);
    if (fault==1) serial(V8C_FIRST,1,V8C_CART,false);
    if (fault==2) v8c_ahead_submit(&c,hb,56);
    if (fault==3) v8c_roll_submit_next(&c,1,hb,37,0,hb+37,37);
    if (fault==4) v8c_roll_native(&c,hb,1,ram[0]);
    if (fault==5) serial(hb,128,hs,false);
    v8c_roll_native(&c,V8C_FIRST,1,ram[0]);
    if (fault==6) v8c_roll_native(&c,V8C_FIRST,1,ram[0]);
    if (fault==7) v8c_roll_finish(&c);
    if (fault==8) v8c_roll_submit(&c,1,hb,37,0);
    if (fault==9) v8c_hp_start(&c,hb,128,hs,ram[1]);
    if (fault==10) v8c_roll_serial_begin(&c,V8C_FIRST,1,V8C_CART,false,ram[1]);
    serial(V8C_FIRST+(fault==11),1+(fault==12),V8C_CART,false);
    if (fault==13) serial(V8C_FIRST,1,V8C_CART,false);
    v8c_roll_fill(&c,hb,128,hs,ram[0]);
    serial(hb,128,hs+(fault==14 ? 512u : 0u),fault==15);
    hot=true;
    for (unsigned i=0;i<66;i++) {
        unsigned b=hb+128+i*37;
        v8c_roll_submit(&c,i+1,b,37,i%4);
        v8c_roll_ready(&c,i+1,b,37,i%4);
        v8c_roll_start(&c,i+1,b,37,i%4,ram[0]);
        v8c_roll_join(&c,i+1,b,37,i%4,ram[0]);
        if (fault==16) v8c_roll_native(&c,V8C_FIRST,1,ram[0]);
        v8c_roll_release(&c,i+1,ram[0]);
    }
    assert(!v8c_hp_start(&c,hb,128,hs,ram[1]));
    assert(!v8c_hp_join(&c,hb,128,hs,ram[1]));
    assert(enables==1 && !hints && c.calls==69 && c.stages==68);
    assert(c.calls==c.armed && c.calls==c.restored && v8c_roll.singletons==2);
    v8c_roll_finish(&c);
    assert(!on && head==68 && tail==68 && starts==1 && stops==1 && mode==0x5b00);
    if (fault==17) v8c_roll_begin_pi(&c,ram[0],65536,ram[1],65536);
}
#else
static void run(void) {
    v8c_roll_begin_pi(&c,ram[0],65536,ram[1],65536);
    if (fault==1) serial(V8C_FIRST,128,V8R_BASE,false);
    if (fault==2) serial(hb,128,V8C_CART,false);
    serial(V8C_FIRST,1,V8C_CART,false);
    serial(hb,128,hs,false);
    hot=true;
    /* Two singletons, then 60 jobs. A 12-packet down run crosses 63->0. */
    for (unsigned k=0;k<2;k++) {
        unsigned n=k?53:37;
        for (unsigned i=0;i<72;i++) {
            unsigned band=i%12,b=V8C_PACKED_FIRST+2000+i*n;
            unsigned next=band==11 ? b+n+1 : b+n;
            v8c_roll_submit_next(&c,i+1,b,n,i%4,next,n);
            if (fault==8) v8c_hp_start(&c,hb,128,hs,ram[1]);
            v8c_roll_ready(&c,i+1,b,n,i%4);
            v8c_roll_start(&c,i+1,b,n,i%4,ram[0]);
            v8c_roll_join(&c,i+1,b,n,i%4,ram[0]);
            if (fault==9) serial(V8C_FIRST,1,V8C_CART,false);
            v8c_roll_release(&c,i+1,ram[0]);
        }
        tick+=TICKS_FROM_MS(4100);
        if (fault==11) mode=0x5b00;
        assert(!v8c_hp_start(&c,hb,128,hs,ram[1]));
        if (fault==12) epoch++;
        if (fault==13) mode=0x5b00;
        assert(!v8c_hp_join(&c,hb,128,hs,ram[1]));
        assert(on && mode==0x5b06 && tuple==V8C_BOOT && !pi_status);
        if (fault==14) page_word[1]++;
        serial(V8C_FIRST,128,V8C_CART,false);
        serial(hb,128,hs,true);
    }
    v8c_roll_finish(&c);
    assert(hints==132 && v8c_roll.refreshes==2 && starts==1 && stops==1);
    assert(c.calls==152 && c.calls==c.armed && c.armed==c.restored);
    assert(c.stages==148 && v8c_roll.singletons==4 && head==148 && tail==148);
    assert(c.sd_ticks==v8c_roll.wait+v8c_roll.serial_wait);
    assert(c.select_ticks==v8c_roll.setup+v8c_roll.publish+v8c_roll.close+v8c_roll.serial_select);
    assert(!v8c_roll.owner && !on && mode==0x5b00);
}
#endif
int main(void) {
#ifdef V8C_ROLL_PLANNED
    static const unsigned why[]={0,268,265,269,267,268,250,250,250,250,268,268,268,268,268,268,267,266};
#else
    static const unsigned why[]={0,263,263,264,262,262,250,250,260,260,252,259,252,261,262};
#endif
    for (fault=0;fault<sizeof why/sizeof *why;fault++) {
        irq=pi_irq=epoch=pi_status=on=head=tail=polls=seen=starts=stops=hints=checkpoint=enables=0;
        tuple=V8C_BOOT; mode=0x5b00; hot=false; tick=0xffffe000;
        c=(struct v8_image_c){.active=true,.acquired=true};
        v8c_roll=(struct v8c_roll_state){0};
        v8c_hp.owner=NULL;
        int reason=setjmp(failed);
        if (!reason) { run(); assert(!fault); }
        else {
#ifdef V8C_ROLL_PLANNED
            assert(reason==why[fault] && !c.quiesced && c.acquired && starts==1);
            assert(stops==(fault==17) && (fault==17 || v8c_roll.owner==&c));
            if (fault<=15) assert(tail==(fault>=13) && c.armed==tail);
#else
            assert(reason==why[fault] && v8c_roll.owner==&c && !c.quiesced && c.acquired);
            assert(!stops);
#endif
        }
    }
}
"""


class TestSession(unittest.TestCase):
    def test_continuity(self):
        test_roll.TestRoll.run_model(self, SESSION)

    def test_generated_queue(self):
        test_roll.TestRoll.run_model(self, "#define V8C_ROLL_PLANNED 1\n" + SESSION)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
