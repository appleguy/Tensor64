/* Host-only command model. Each cart page carries its exact source LBA.
 * SP arithmetic is stubbed. Assertions exercise order, guards and custody. */
#include <assert.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#define EL_MODEL
#define EL_STARTUP
#define debugf printf
#define V8C_HOST_TEST
#define V8C_ENABLE_PACKED
#define SP_STATUS_HALTED 1
#define SP_STATUS_DMA_BUSY 4
#define SP_STATUS_DMA_FULL 8
#define SP_STATUS (&sp_status)
#define PI_STATUS (&pi_status)
#define TICKS_FROM_MS(n) ((n)*46875u)
#define MEMORY_BARRIER() ((void)0)
#define C0_INTERRUPT_CART 1
#define C0_STATUS() (irq)
static unsigned sp_status=1,pi_status,irq=1,pi_irq=1,tuple=0x03071240;
static unsigned epoch,tick,mode=0x5b00,cmd,a0,a1,lba,ring[256],head,tail,on;
static unsigned staged[4],ordinary[2],used,issued,irq_count,delay,polls;
static unsigned fault;
static jmp_buf failed;
struct v8_image_c;
static _Noreturn void v8c_retain(struct v8_image_c *c,uint32_t reason)
{ (void)c; longjmp(failed,reason); }
static uint32_t v8c_clock(void)
{
    tick+=200;
    if (pi_status) pi_status=0;
    return tick;
}
static uint32_t v8c_tuple(void) { return tuple; }
static bool v8c_pi_enabled(void) { return pi_irq; }
static bool v8c_landing(void *p,uint32_t n) { return !((uintptr_t)p&63) && n==28672; }
static void set_CART_interrupt(bool x) { irq=x; }
static void set_PI_interrupt(bool x) { pi_irq=x; }
static int sc64aux_ready(void) { return 1; }
static uint32_t sc64aux_pi_reset_count(void) { return epoch; }
static void v8c_tune(uint32_t v) { assert(!pi_status && !irq && !pi_irq); tuple=v; }
static uint32_t v8c_read(uint32_t a);
static void v8c_write(uint32_t a,uint32_t v);
static void data_cache_hit_writeback_invalidate(void *p,unsigned n) { (void)p;(void)n; }
static void data_cache_writeback_invalidate_all(void) { assert(!pi_status); }
static void dma_read_raw_async(void *p,unsigned a,unsigned n);
#include "v8_image_c.h"
#include "packed_kernels.h"
#define EL_MAP [1]={{16228876,16239778,0},37}
#define EL_EXPECTED 0
#include "expert_list.inc"

static uint32_t v8c_read(uint32_t a)
{
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (a==V8C_CMD) return cmd;
    if (a==V8C_ARG1) return a1;
    if (a==V8C_MODE) return mode<<16;
    if (a==V8C_LIST) {
        if (!on) return 0;
        if (tail && fault==1) return 0;
        if (tail && fault==2) return FC_ON|0x40000000|tail;
        if (tail && fault==3) epoch=1;
        if (tail==68 && fault==7) return FC_ON|(63u<<16)|4;
        if (tail==78 && fault==10) return FC_ON|0x40000000|(tail&63);
        /* Keep valid ON/BUSY and matching TAIL, but stop retiring after wrap. */
        if (head!=tail && !(fault==11 && tail>=68) && ++polls>delay) {
            polls=0;
            unsigned pos=4*(head&63),cart=ring[pos+1]+0x10000000u,slot=0;
            while (slot<4 && fc_cart(slot)!=cart) ++slot;
            assert(slot<4);
            staged[slot]=ring[pos+3];
            head++;
        }
        return FC_ON|((head&63)<<16)|(tail&63)|(head==tail?0:FC_BUSY|0x08000000u);
    }
    if (a==FC_UP-4 && !on && fault==4 && used==FC_JOBS) return 1;
    assert(a==V8C_CART-4 || a==V8C_CART+65536 || a==V8C_PAGE_B-4 ||
           a==V8C_PAGE_B+FC_BYTES || a==FC_GATE-4 || a==FC_GATE+2*FC_BYTES ||
           a==FC_UP-4 || a==FC_UP+2*FC_BYTES);
    return 0;
}
static void v8c_write(uint32_t a,uint32_t v)
{
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (a==V8C_MODE) { mode=0x5b00|(v&255); return; }
    if (a==V8C_LIST) {
        assert(mode==0x5b06);
        if (v) { assert(!on && v==0x5353); on=1; head=tail=polls=0; }
        else { assert(on && head==FC_JOBS && tail==FC_JOBS && used==FC_JOBS); on=0; }
        return;
    }
    if (a>=FC_RING && a<FC_RING+1024) {
#ifdef EL_ROLL
        unsigned seq=(a-FC_RING)/16;
        assert(on && (tail ? seq==(tail&63) && tail==issued+3 && head>=issued : seq<4));
        if ((a&15)==12 && (tail>=64 || continuation)) {
            assert(v!=ring[(a-FC_RING)/4]);
            if (fault==8 && tail==64) return;
            if (fault==9 && continuation && seq>=16) return;
        }
#else
        assert(on && head==tail && tail==used);
#ifdef EL_WRAP
        assert((a-FC_RING)/64==((tail&63)/4));
        if (tail>=64 && (a&15)==12) {
            assert(v!=ring[(a-FC_RING)/4]);
            if (fault==8 && a==FC_RING+12) return; /* stale first source */
        }
#endif
#endif
        ring[(a-FC_RING)/4]=v;
        return;
    }
    if (a==FC_TAIL) {
#ifdef EL_ROLL
        unsigned step=tail?1:4;
        assert(on && v==((tail+step)&63) && tail+step==issued+4 && head>=issued);
#else
        unsigned step=4;
        assert(on && head==tail && tail==used && v==((tail+4)&63) && tail+4<=FC_JOBS);
#endif
        for (unsigned d=tail;d<tail+step;d++) {
            unsigned pos=4*(d&63);
            bool hint=!(d&1);
#ifdef EL_WRAP
            hint=hint && continuation;
#endif
            assert(ring[pos]==(hint?0x1375:0x375));
            assert(ring[pos+1]==fc_cart(d)-0x10000000 && ring[pos+2]==FC_BYTES);
        }
        tail+=step;
        return;
    }
    assert(!on);
    if (a==V8C_ARG0) a0=v;
    else if (a==V8C_ARG1) a1=v;
    else {
        assert(a==V8C_CMD);
        cmd=v;
        if (cmd=='I') lba=a0;
        else if (cmd=='s') {
            assert((a0==V8C_CART || a0==V8C_PAGE_B) && a1==56);
            ordinary[a0==V8C_PAGE_B]=lba;
        } else if (cmd=='c') a1=a0==1?4:0;
        else { assert(cmd=='i'); if (a1==2) a1=7; }
    }
}
static void dma_read_raw_async(void *p,unsigned a,unsigned n)
{
    assert(tuple==V8C_PWD0 && !pi_status && n==FC_BYTES && mode==0x5b06);
    unsigned j=issued++,d=2*(j&1)+((j>>1)&1);
#ifdef EL_ROLL
    d=j&3;
    assert(head>j && tail<=j+4 && tail<=FC_JOBS);
#endif
    assert(a==(on?fc_cart(d):v8c_page_source(j&1)));
    unsigned source=on?staged[d]:ordinary[j&1];
    if (fault==8 && j==64) assert(source==band_lba(0) && source!=band_lba(j));
#ifdef EL_ROLL
    else if (fault==9 && continuation && j>=16 && j<64) assert(source!=band_lba(j));
#endif
    else assert(source==band_lba(j));
    *(unsigned char *)p=(unsigned char)(source==band_lba(j)?j:255);
    pi_status=fault==5?4:1;
}
bool tb_pk_prepare(struct tb_pk_input *p,enum tb_pk_format f,const float *v,unsigned n)
{ return p==&prepared && f==TB_PK_Q4 && v==vector_in && n==768; }
bool __real_tb_pk_project(struct tb_pk_sp *s,const struct tb_pk_input *v,
                          const void *data,size_t bytes,unsigned n,float *out)
{
    assert(s==&sp && v==&prepared && n==64 && bytes==28416);
    bool stale=*(const uint8_t *)data!=used;
    assert((!stale || (fault==8 && used==64) || (fault==9 && used>=16 && used<64))
           && out==output[used]);
    if (flying) { ++irq_count; assert(tuple==V8C_PWD0 && issued==used+2); }
    else assert(tuple==V8C_BOOT && issued==used+1);
    used++;
    memset(out,0,n*sizeof(float));
    if (stale) *out=1;
    return fault!=6;
}
bool __real_tb_pk_drain(struct tb_pk_sp *s) { return s==&sp && used==FC_JOBS && !flying; }
int main(int argc,char **argv)
{
    assert(argc==3);
    delay=atoi(argv[1]); fault=atoi(argv[2]);
    int reason=setjmp(failed);
    if (reason) {
        const int reasons[]={0,184,184,163,191,165,172,184,0,0,184,184};
        assert(fault && fault<sizeof reasons/sizeof reasons[0] && reason==reasons[fault]);
        if (fault==11) assert(on && tail>=68 && head<tail);
        assert(controller.active && !controller.quiesced && !irq && !pi_irq);
        return 0;
    }
    assert(!v8_image_c_begin(&controller));
    for (unsigned i=fault && fault!=9?1:0;i<TRIALS;++i) {
        used=issued=irq_count=0;
        unsigned errors=trial(i);
        assert(!on && !flying && mode==0x5b00 && used==FC_JOBS && issued==FC_JOBS);
        if (fault==8) { assert(errors==1 && !v8_image_c_finish(&controller)); return 0; }
        if (fault==9 && i==1) { assert(errors==48 && !v8_image_c_finish(&controller)); return 0; }
        assert(!errors);
#ifdef EL_ROLL
        assert(irq_count<FC_JOBS);
#else
        assert(arms[i]==2 ? irq_count>=FC_JOBS/4 && irq_count<=3*FC_JOBS/4 : !irq_count);
#endif
        assert(!v8c_pages.owner && !fc.active);
        lists[i]=fc_stat[0];
        report(i);
    }
    assert(!fault && controller.calls==FC_JOBS*TRIALS && !v8_image_c_finish(&controller));
    assert(irq && pi_irq && controller.quiesced);
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
