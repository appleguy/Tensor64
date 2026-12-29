/* One exclusive SD stage, one PWD0 PI lease and one real Q4 consumer.
 * All control accesses are at the captured boot tuple. No SDK SD mount. */
#include <rsp.h>
#include <cop0.h>
enum {
    BOOT=0x03071240, PWD_ZERO=0x000f0028, FAST=0x1fff0040,
    CMD=0x1fff0000, A0=0x1fff0004, A1=0x1fff0008,
    CART=0x12000200, VALID=28416, SECTORS=56, BACKING=28672,
};
static _Alignas(64) struct {
    unsigned lo[16];
    uint8_t payload[VALID];
    unsigned hi[16];
} stage;
static float vector_in[768];
static unsigned origin, epoch, first_raw, idle_raw, mode_before, mode_on, mode_end, mode_off;
static unsigned cfg_before, cfg_init, cfg_end, guard0, guard1, count_polls, tuned, restored;
static unsigned setup_end,init_end,check_end,selected,ready,clean,on,post,first,last,idle,joined;
static unsigned off,released,checked,projected,drained,verified;
static volatile unsigned failure, last_status;
static unsigned stamp(void) { return tbpt_count()-origin; }

/* A missing safe path is not a passing terminal or an AUX handback. */
static void retain(unsigned reason) __attribute__((noreturn));
static void retain(unsigned reason)
{
    failure=reason;
    for (;;) __asm__ volatile("nop");
}
static void require_idle(void)
{
    unsigned t=tbpt_count();
    for (;;) {
        unsigned s=*PI_STATUS;
        last_status=s;
        if (s&4u) retain(100);
        if (!(s&3u)) return;
        if (tbpt_count()-t>TICKS_FROM_MS(250)) retain(101);
    }
}
static unsigned set_tuple(unsigned v)
{
    require_idle();
    volatile uint32_t *p=(volatile uint32_t *)0xa4600014u;
    p[0]=v&255u; p[1]=(v>>8)&255u; p[2]=(v>>16)&15u; p[3]=(v>>24)&3u;
    MEMORY_BARRIER();
    return timing_tuple();
}
static unsigned peek(unsigned addr)
{
    require_idle();
    if (timing_tuple()!=BOOT) retain(102);
    unsigned value=*(volatile uint32_t *)(uintptr_t)(addr|0xa0000000u);
    require_idle();
    return value;
}
static void poke(unsigned addr,unsigned v)
{
    require_idle();
    if (timing_tuple()!=BOOT) retain(103);
    *(volatile uint32_t *)(uintptr_t)(addr|0xa0000000u)=v;
    MEMORY_BARRIER();
    require_idle();
}
static unsigned sc_idle(void)
{
    unsigned start=tbpt_count();
    for (;;) {
        unsigned v=peek(CMD);
        if (!(v&0x80000000u)) return v;
        if (tbpt_count()-start>TICKS_FROM_MS(6500)) retain(104);
    }
}
static bool command_sc(unsigned code,unsigned arg0,unsigned arg1)
{
    sc_idle();
    poke(A0,arg0); poke(A1,arg1); poke(CMD,code);
    return !(sc_idle()&0x40000000u);
}
static bool config(unsigned key,unsigned *dst)
{
    if (!command_sc('c',key,0)) return false;
    *dst=peek(A1);
    return true;
}
static bool mapping(unsigned *cfg1)
{
    unsigned c0,c3,c4;
    return config(0,&c0) && !c0 && config(3,&c3) && !(c3&1) && config(4,&c4) &&
           !c4 && config(1,cfg1);
}
static bool transfer_once(void)
{
    data_cache_hit_writeback_invalidate(stage.payload,VALID);
    clean=stamp();
    poke(FAST,0x53430006u);
    mode_on=peek(FAST);
    bool ok=(mode_on>>16)==0x5b06;
    if (ok) {
        tuned=set_tuple(PWD_ZERO);
        ok=tuned==PWD_ZERO;
    }
    if (ok) {
        require_idle();
        on=stamp();
        dma_read_raw_async(stage.payload,CART,VALID);
        post=stamp();
        for (;;) {
            unsigned lo=stamp();
            unsigned raw=*PI_STATUS;
            unsigned hi=stamp();
            last_status=raw;
            if (!count_polls++) { first=hi; first_raw=raw; }
            if (raw&4u) retain(105);
            if (hi-post>TICKS_FROM_MS(250)) retain(106);
            if (raw&1u) last=lo;
            if (!(raw&3u)) { idle=hi; idle_raw=raw; break; }
        }
        *PI_STATUS=2; /* DMA completed. Acknowledge interrupt only. */
        MEMORY_BARRIER();
        require_idle();
        joined=stamp();
        ok=(first_raw&1u) && last>=post && timing_tuple()==PWD_ZERO;
    }
    restored=set_tuple(BOOT);
    if (restored!=BOOT) retain(107);
    mode_end=peek(FAST);
    poke(FAST,0x53430000u);
    mode_off=peek(FAST);
    if ((mode_off>>16)!=0x5b00) retain(108);
    off=stamp();
    return ok && (mode_end>>16)==0x5b06;
}
static unsigned execute_once(void)
{
    mode_before=peek(FAST);
    if ((mode_before>>16)!=0x5b00) retain(109);
    if (!mapping(&cfg_before)) return 1;
    guard0=peek(CART-4);
    guard1=peek(CART+BACKING);
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,vector_in,768)) return 2;
    setup_end=stamp();
    unsigned bad=0;
    if (!command_sc('i',0,1)) bad=3;
    init_end=stamp();
    if (!bad && !mapping(&cfg_init)) bad=4;
    check_end=stamp();
    if (!bad && !command_sc('I',BAND_LBA,0)) bad=5;
    selected=stamp();
    if (!bad && !command_sc('s',CART,SECTORS)) bad=6;
    ready=stamp();
    if (!bad && !transfer_once()) bad=7;
    /* INIT may acquire the SD lock even when it reports failure. */
    if (!command_sc('i',0,0)) retain(110);
    released=stamp();
    if (!mapping(&cfg_end) || cfg_before!=cfg_end ||
        peek(CART-4)!=guard0 || peek(CART+BACKING)!=guard1) return 8;
    return bad;
}
int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_staged_gate","tblp28");
    debug_init_isviewer();
    debug_init_usblog();
    if (!sc64aux_ready() || !BAND_LBA) {
        debugf("TBLP,NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    t64_status_update(&(t64_status_data){.phase="Staged gate"});
    memset(&stage,0xa5,sizeof stage);
    memset(&result,0xa5,sizeof result);
    for (unsigned i=0;i<768;++i) vector_in[i]=i%256 ? (int)((73*i+19)%253)-126 : -127;
    require_idle();
    if (timing_tuple()!=BOOT) retain(111);
    bool cart_irq=(C0_STATUS()&C0_INTERRUPT_CART)!=0;
    bool pi_irq=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_CART_interrupt(0);
    set_PI_interrupt(0);
    if (C0_STATUS()&C0_INTERRUPT_CART) retain(112);
    epoch=sc64aux_pi_reset_count();
    origin=tbpt_count();
    unsigned bad=execute_once();
    require_idle();
    if (timing_tuple()!=BOOT || (peek(FAST)>>16)!=0x5b00) retain(113);
    set_PI_interrupt(pi_irq);
    set_CART_interrupt(cart_irq);
    checked=stamp();
    if (!bad && !tb_pk_project(&sp,&prepared,stage.payload,VALID,64,result.output)) bad=9;
    projected=stamp();
    if (!tb_pk_drain(&sp) || sp.failed || sp.loaded) retain(114);
    drained=stamp();
    unsigned mismatch=0;
    for (unsigned i=0;i<64;++i) {
        uint32_t v;
        memcpy(&v,result.output+i,4);
        mismatch+=v!=reference_bits[i];
    }
    for (unsigned i=0;i<16;++i)
        mismatch+=stage.lo[i]!=0xa5a5a5a5u || stage.hi[i]!=0xa5a5a5a5u;
    for (unsigned i=0;i<4;++i)
        mismatch+=result.low[i]!=0xa5a5a5a5u || result.high[i]!=0xa5a5a5a5u;
    verified=stamp();
    require_idle();
    if (!bad && (mismatch || sc64aux_pi_reset_count()!=epoch || timing_tuple()!=BOOT)) bad=10;
    debugf("TBLP,MEDIA,build=tblp28,lba=%u,cart=0x%08x,c1=%u,init=%u,after=%u,aux=%u\n",
           BAND_LBA,CART,cfg_before,cfg_init,cfg_end,(unsigned)sc64aux_ready());
    debugf("TBLP,MODE,before=0x%08x,on=0x%08x,end=0x%08x,off=0x%08x,tuned=0x%08x,restored=0x%08x\n",
           mode_before,mode_on,mode_end,mode_off,tuned,restored);
    debugf("TBLP,SD,setup=%u,init=%u,config=%u,select=%u,ready=%u,cache=%u\n",
           setup_end,init_end,check_end,selected,ready,clean);
    debugf("TBLP,PI,issue=%u,post=%u,first=%u,last=%u,idle=%u,join=%u,polls=%u,raw=%u,final=%u\n",
           on,post,first,last,idle,joined,count_polls,first_raw,idle_raw);
    debugf("TBLP,USE,restore=%u,release=%u,check=%u,project=%u,drain=%u,verify=%u,bad=%u\n",
           off,released,checked,projected,drained,verified,mismatch);
    if (bad) debugf("TBLP,FAIL,reason=%u,raw=%u\n",bad,last_status);
    else debugf("TBLP,END,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1\n");
    t64_status_idle(NULL,"tinybrain_staged_gate","tblp28",bad?"FAILED":"DONE");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
