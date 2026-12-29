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
static unsigned epoch,tick,mode=0x5b00,cmd,a0,a1,lba,ring[64],head,tail,on;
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
        if (head!=tail && ++polls>delay) {
            polls=0;
            staged[head&3]=ring[4*head+3];
            head++;
        }
        return FC_ON|(head<<16)|tail|(head==tail?0:FC_BUSY);
    }
    if (a==FC_UP-4 && !on && fault==4 && used==16) return 1;
    assert(a==V8C_CART-4 || a==V8C_CART+65536 || a==V8C_PAGE_B-4 ||
           a==V8C_PAGE_B+FC_BYTES || a==FC_GATE-4 || a==FC_GATE+2*FC_BYTES ||
           a==FC_UP+2*FC_BYTES);
    return 0;
}
static void v8c_write(uint32_t a,uint32_t v)
{
    assert(tuple==V8C_BOOT && !pi_status && !irq && !pi_irq);
    if (a==V8C_MODE) { mode=0x5b00|(v&255); return; }
    if (a==V8C_LIST) {
        assert(mode==0x5b06);
        if (v) { assert(!on && v==0x5353); on=1; head=tail=polls=0; }
        else { assert(on && head==16 && tail==16 && used==16); on=0; }
        return;
    }
    if (a>=FC_RING && a<FC_RING+256) {
        assert(on && !tail);
        ring[(a-FC_RING)/4]=v;
        return;
    }
    if (a==FC_TAIL) {
        assert(on && head==tail && tail==used && v==tail+4 && v<=16);
        for (unsigned d=tail;d<v;d++) {
            assert(ring[4*d]==((d&1)?0x375:0x1375));
            assert(ring[4*d+1]==fc_cart(d)-0x10000000 && ring[4*d+2]==FC_BYTES);
        }
        tail=v;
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
    assert(a==(on?fc_cart(d):v8c_page_source(j&1)));
    assert((on?staged[d]:ordinary[j&1])==band_lba(j));
    *(unsigned char *)p=(unsigned char)j;
    pi_status=fault==5?4:1;
}
bool tb_pk_prepare(struct tb_pk_input *p,enum tb_pk_format f,const float *v,unsigned n)
{ return p==&prepared && f==TB_PK_Q4 && v==vector_in && n==768; }
bool __real_tb_pk_project(struct tb_pk_sp *s,const struct tb_pk_input *v,
                          const void *data,size_t bytes,unsigned n,float *out)
{
    assert(s==&sp && v==&prepared && n==64 && bytes==28416);
    assert(*(const uint8_t *)data==used && out==output[used]);
    if (flying) { ++irq_count; assert(tuple==V8C_PWD0 && issued==used+2); }
    else assert(tuple==V8C_BOOT && issued==used+1);
    used++;
    memset(out,0,n*sizeof(float));
    return fault!=6;
}
bool __real_tb_pk_drain(struct tb_pk_sp *s) { return s==&sp && used==16 && !flying; }
int main(int argc,char **argv)
{
    assert(argc==3);
    delay=atoi(argv[1]); fault=atoi(argv[2]);
    int reason=setjmp(failed);
    if (reason) {
        const int reasons[]={0,184,184,163,191,165,172};
        assert(fault && reason==reasons[fault]);
        assert(controller.active && !controller.quiesced && !irq && !pi_irq);
        return 0;
    }
    assert(!v8_image_c_begin(&controller));
    for (unsigned i=fault?1:0;i<6;++i) {
        used=issued=irq_count=0;
        assert(!trial(i) && !on && !flying && mode==0x5b00 && used==16 && issued==16);
        assert(arms[i]==2 ? irq_count>=4 && irq_count<=12 : !irq_count);
        assert(!v8c_pages.owner && !fc.active);
        lists[i]=fc_stat[0];
        report(i);
    }
    assert(!fault && controller.calls==96 && !v8_image_c_finish(&controller));
    assert(irq && pi_irq && controller.quiesced);
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
