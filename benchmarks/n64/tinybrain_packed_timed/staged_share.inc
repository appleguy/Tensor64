/* One source, two independent cartridge landings. A stays read-only.
 * Only the descriptor and control register words are written by PIO. */
enum { B = CART + 0x10000, LIST = 0x1fff0050, TAIL = 0x1fff0054,
       RING = 0x1fff0800, ON = 0x80000000u, BUSY = 0x8000u, RUNS = 4 };
#ifndef SHARE_USE
#define SHARE_USE 0
#define TAG "TBLQ"
#define BUILD_ID "tblq28"
#define TARGET "tinybrain_staged_share"
#endif
typedef struct {
    unsigned start, cache, arm, publish, posted, enter, issue, post, last, idle, join, boot;
    unsigned observe, first, head, before, project, drain, end, stop, settled, checked;
    unsigned raw, final, polls, first_head, final_head, reads, mode, end_mode, off, tuple;
} trial;
static trial logbook[RUNS];
static unsigned guards[4], initial, initialized, released, flags, setup, finish;
typedef struct { unsigned lo[16]; uint8_t bytes[BACKING]; unsigned hi[16]; } image;
static _Alignas(64) image staged_reference, witness;

static bool bounds(image *p)
{
    for (unsigned i=0;i<16;i++)
        if (p->lo[i]!=0xa5a5a5a5u || p->hi[i]!=0xa5a5a5a5u) return false;
    return true;
}
static bool stage_sd(unsigned lba, unsigned dst, unsigned sectors)
{
    return command_sc('I',lba,0) && command_sc('s',dst,sectors);
}
static unsigned arm(void)
{
    if ((peek(FAST)>>16)!=0x5b00) retain(120);
    poke(FAST,0x53430006u);
    unsigned v=peek(FAST);
    if ((v>>16)!=0x5b06) retain(121);
    return v;
}
static unsigned disarm(void)
{
    poke(FAST,0x53430000u);
    unsigned v=peek(FAST);
    if ((v>>16)!=0x5b00) retain(122);
    return v;
}
static bool payload(trial *t, void *dst, unsigned src, unsigned n)
{
    t->enter=stamp();
    t->tuple=set_tuple(PWD_ZERO);
    if (t->tuple!=PWD_ZERO) retain(123);
    require_idle();
    t->issue=stamp();
    dma_read_raw_async(dst,src,n);
    t->post=stamp();
    for (;;) {
        unsigned lo=stamp(), raw=*PI_STATUS, hi=stamp();
        last_status=raw;
        if (!t->polls++) t->raw=raw;
        if (raw&4u || hi-t->post>TICKS_FROM_MS(250)) retain(124);
        if (raw&1u) t->last=lo;
        if (!(raw&3u)) { t->idle=hi; t->final=raw; break; }
    }
    *PI_STATUS=2;
    MEMORY_BARRIER();
    require_idle();
    t->join=stamp();
    if (timing_tuple()!=PWD_ZERO || set_tuple(BOOT)!=BOOT) retain(125);
    t->boot=stamp();
    return (t->raw&1) && t->last>=t->post;
}
static bool audit_read(image *p, unsigned src)
{
    trial audit={0};
    memset(p,0xa5,sizeof *p);
    data_cache_hit_writeback_invalidate(p->bytes,BACKING);
    arm();
    bool ok=payload(&audit,p->bytes,src,BACKING);
    unsigned mode=peek(FAST);
    disarm();
    return ok && (mode>>16)==0x5b06 && bounds(p);
}
static bool prefill_swapped(void)
{
    if (!stage_sd(BAND_LBA+28,B,28) || !stage_sd(BAND_LBA,B+28*512,28) ||
        !audit_read(&witness,B)) return false;
    for (unsigned i=0;i<56;i++) {
        uint8_t *p=witness.bytes+512*i;
        if (!memcmp(p,staged_reference.bytes+512*i,512) ||
            memcmp(p,staged_reference.bytes+512*((i+28)%56),512)) return false;
    }
    return true;
}
static bool cart_bounds(bool save)
{
    const unsigned address[]={CART-4,CART+BACKING,B-4,B+BACKING};
    for (unsigned i=0;i<4;i++) {
        unsigned v=peek(address[i]);
        if (save) guards[i]=v;
        else if (guards[i]!=v) return false;
    }
    return true;
}
static bool wait_head(trial *t)
{
    t->observe=stamp();
    for (;;) {
        unsigned v=peek(LIST), tick=stamp();
        if (!t->reads++) { t->first_head=v; t->first=tick; }
        if (!(v&ON) || (v&0x70000000u) || (v&63)!=1 || ((v>>16)&63)>1 ||
            tick-t->posted>TICKS_FROM_MS(1000)) return false;
        if ((v>>16)&1) {
            t->head=tick;
            t->final_head=v;
            return !(v&BUSY);
        }
    }
}
static void stop_list(trial *t)
{
    poke(LIST,0);
    unsigned start=stamp();
    while (peek(LIST)&(ON|BUSY))
        if (stamp()-start>TICKS_FROM_MS(500)) retain(126);
    t->stop=stamp();
    wait_ticks(TICKS_FROM_MS(5));
    t->settled=stamp();
}
static bool consume(trial *t)
{
    t->before=stamp();
    bool ok=tb_pk_project(&sp,&prepared,stage.payload,VALID,64,result.output);
    t->project=stamp();
    if (!tb_pk_drain(&sp) || sp.failed || sp.loaded) retain(127);
    t->drain=stamp();
    return ok;
}
static bool compare(void)
{
    if (memcmp(stage.payload,staged_reference.bytes,VALID) ||
        memcmp(result.output,reference_bits,sizeof reference_bits)) return false;
    for (unsigned i=0;i<16;i++)
        if (stage.lo[i]!=0xa5a5a5a5u || stage.hi[i]!=0xa5a5a5a5u) return false;
    for (unsigned i=0;i<4;i++)
        if (result.low[i]!=0xa5a5a5a5u || result.high[i]!=0xa5a5a5a5u) return false;
    return audit_read(&witness,B) && !memcmp(witness.bytes,staged_reference.bytes,BACKING) &&
           cart_bounds(false);
}
static unsigned run_trial(unsigned i)
{
    trial *t=logbook+i;
    bool middle=i==1 || i==2;
    bool serial=!SHARE_USE && !middle, early=SHARE_USE && middle;
    if (!prefill_swapped() || !cart_bounds(false)) return 4;
    memset(&stage,0xa5,sizeof stage);
    memset(&result,0xa5,sizeof result);
    if (peek(LIST)&(ON|BUSY)) retain(128);
    t->start=stamp();
    data_cache_hit_writeback_invalidate(stage.payload,VALID);
    t->cache=stamp();
    t->mode=arm();
    t->arm=stamp();
    poke(LIST,0x5353);
    bool ok=peek(LIST)==ON;
    if (ok) {
        poke(RING,((SECTORS-1)<<4)|5);
        poke(RING+4,B-0x10000000);
        poke(RING+8,BACKING);
        poke(RING+12,BAND_LBA);
        t->publish=stamp();
        poke(TAIL,1);
        t->posted=stamp();
        if (serial) ok=wait_head(t);
        if (ok) ok=payload(t,stage.payload,CART,VALID);
        if (ok && early) ok=consume(t);
        if (ok && !serial) ok=wait_head(t);
        if (ok && !early) ok=consume(t);
    }
    t->end=stamp();
    stop_list(t);
    t->end_mode=peek(FAST);
    t->off=disarm();
    if (!ok || t->end_mode>>16!=0x5b06) return 5;
    if (!compare()) return 6;
    t->checked=stamp();
    return 0;
}

static unsigned run_all(void)
{
    if ((peek(FAST)>>16)!=0x5b00 || (peek(LIST)&(ON|BUSY))) retain(129);
    if (!mapping(&initial) || !cart_bounds(true) ||
        !tb_pk_prepare(&prepared,TB_PK_Q4,vector_in,768)) return 1;
    unsigned bad=0;
    if (!command_sc('i',0,1) || !command_sc('i',0,2) ||
        ((flags=peek(A1))&7)!=7 || !mapping(&initialized)) bad=2;
    if (!bad && (!stage_sd(BAND_LBA,CART,SECTORS) || !audit_read(&staged_reference,CART))) bad=3;
    setup=stamp();
    for (unsigned i=0;!bad && i<RUNS;i++) bad=run_trial(i);
    if (!command_sc('i',0,0)) retain(130);
    if (!mapping(&released) || initial!=released || !cart_bounds(false)) return 7;
    return bad;
}
static void report(unsigned i)
{
    trial *t=logbook+i;
    debugf(TAG ",RUN,i=%u,start=%u,cache=%u,arm=%u,publish=%u,posted=%u,enter=%u,issue=%u,post=%u,last=%u,idle=%u,join=%u,boot=%u\n",
        i,t->start,t->cache,t->arm,t->publish,t->posted,t->enter,t->issue,t->post,t->last,t->idle,t->join,t->boot);
    debugf(TAG ",USE,i=%u,observe=%u,first=%u,head=%u,before=%u,project=%u,drain=%u,end=%u,stop=%u,settled=%u,checked=%u\n",
        i,t->observe,t->first,t->head,t->before,t->project,t->drain,t->end,t->stop,t->settled,t->checked);
    debugf(TAG ",BUS,i=%u,raw=%u,final=%u,polls=%u,first=0x%08x,head=0x%08x,reads=%u,on=0x%08x,end=0x%08x,off=0x%08x,tuple=0x%08x\n",
        i,t->raw,t->final,t->polls,t->first_head,t->final_head,t->reads,t->mode,t->end_mode,t->off,t->tuple);
}
int main(void)
{
    t64_crash_recovery_install();
    t64_status_init(TARGET,BUILD_ID);
    debug_init_isviewer();
    debug_init_usblog();
    if (!sc64aux_ready()) {
        debugf(TAG ",NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    t64_status_update(&(t64_status_data){.phase="Staged sharing"});
    for (unsigned i=0;i<768;++i) vector_in[i]=i%256 ? (int)((73*i+19)%253)-126 : -127;
    require_idle();
    if (timing_tuple()!=BOOT) retain(131);
    bool cart_irq=(C0_STATUS()&C0_INTERRUPT_CART)!=0;
    bool pi_irq=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_CART_interrupt(0);
    set_PI_interrupt(0);
    if (C0_STATUS()&C0_INTERRUPT_CART) retain(132);
    epoch=sc64aux_pi_reset_count();
    origin=tbpt_count();
    unsigned bad=run_all();
    require_idle();
    if (timing_tuple()!=BOOT || (peek(FAST)>>16)!=0x5b00 || (peek(LIST)&(ON|BUSY))) retain(133);
    set_PI_interrupt(pi_irq);
    set_CART_interrupt(cart_irq);
    finish=stamp();
    if (sc64aux_pi_reset_count()!=epoch || timing_tuple()!=BOOT) bad=8;
    debugf(TAG ",MEDIA,build=" BUILD_ID ",lba=%u,a=0x%08x,b=0x%08x,c1=%u,init=%u,after=%u,flags=%u,setup=%u,finish=%u,aux=%u\n",
           BAND_LBA,CART,B,initial,initialized,released,flags,setup,finish,(unsigned)sc64aux_ready());
    for (unsigned i=0;i<RUNS;i++) report(i);
    if (bad) debugf(TAG ",FAIL,reason=%u,raw=%u\n",bad,last_status);
    else debugf(TAG ",END,runs=4,sectors=56,bytes=28416,rows=64,bad=0,drain=1,release=1\n");
    t64_status_idle(NULL,TARGET,BUILD_ID,bad?"FAILED":"DONE");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
