extern const uint8_t code_start[], code_end[];
static _Alignas(16) uint8_t dmem_guard[16];
enum { DMA_FLAGS = SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL,
       DONE_FLAGS = SP_STATUS_HALTED | SP_STATUS_BROKE };

static inline unsigned hint_count(void)
{
    unsigned t;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(t) :: "memory");
    return t;
}

static void fail(const char *reason)
{
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    debugf("V6J,FAIL,reason=%s\n",reason);
    t64_status_update(&(t64_status_data){.phase="Done",.verification="FAIL"});
    for (;;) wait_ms(10);
}

static inline void wait_status(unsigned mask, unsigned value)
{
    if ((*SP_STATUS & mask) == value)
        return;
    const unsigned start = hint_count();
    while ((*SP_STATUS & mask) != value)
        if (hint_count()-start > TICKS_FROM_MS(250))
            fail("sp_timeout");
}

static inline void transfer(unsigned addr, const void *p, unsigned bytes, bool output)
{
    *SP_DMA_SPADDR = addr;
    *SP_DMA_RAMADDR = PhysicalAddr(p);
    if (output)
        *SP_DMA_WRLEN = bytes-1;
    else
        *SP_DMA_RDLEN = bytes-1;
    wait_status(DMA_FLAGS,0);
}

static inline void drain(unsigned s, unsigned t)
{
    transfer(OUT_AT,raw.tiles[s][t],sizeof raw.tiles[s][t],true);
    data_cache_hit_invalidate(raw.tiles[s][t],sizeof raw.tiles[s][t]);
}

static __attribute__((noinline)) void work(void)
{
    for (unsigned s = 0; s < STRIPS; ++s) {
        transfer(ACT_AT,act[s],sizeof act[s],false);
        for (unsigned t = 0; t < TILES; ++t) {
            transfer(0,weight[s][t],sizeof weight[s][t],false);
            *SP_PC = 0;
            *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                         SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_INTR_BREAK;
            wait_status(DONE_FLAGS,DONE_FLAGS);
            if (s+1 != STRIPS || t+1 != TILES)
                drain(s,t);
        }
    }
}

typedef struct { unsigned start, act, setup, work, drain, end; } Stamps;

static __attribute__((noinline,noclone)) Stamps measure(unsigned code_bytes)
{
    const unsigned start = SNAPSHOT(hint_begin);
    prepare_act();
    data_cache_hit_writeback(act,sizeof act);
    const unsigned act_end = SNAPSHOT(hint_act_end);
    transfer(0x1000,code_start,code_bytes,false);
    const unsigned setup_end = SNAPSHOT(hint_setup_end);
    work();
    const unsigned work_end = SNAPSHOT(hint_work_end);
    drain(STRIPS-1,TILES-1);
    const unsigned drain_end = SNAPSHOT(hint_drain_end);
    rank_hint();
    const unsigned end = SNAPSHOT(hint_end);
    return (Stamps){start,act_end,setup_end,work_end,drain_end,end};
}

static void cal(void)
{
    unsigned min = UINT32_MAX, max = 0;
    for (unsigned i = 0; i < 32; ++i) {
        const unsigned start = hint_count();
        const unsigned elapsed = hint_count()-start;
        if (elapsed < min)
            min = elapsed;
        if (elapsed > max)
            max = elapsed;
    }
    debugf("V6J,CAL,min=%u,max=%u\n",min,max);
}

static void reset_cold(void)
{
    memset(dmem_guard,0xa5,sizeof dmem_guard);
    data_cache_hit_writeback_invalidate(dmem_guard,sizeof dmem_guard);
    transfer(GUARD_AT,dmem_guard,sizeof dmem_guard,false);
    memset(&raw,0xa5,sizeof raw);
    memset(&out,0xa5,sizeof out);
    data_cache_hit_writeback_invalidate(&raw,sizeof raw);
    data_cache_hit_writeback_invalidate(&out,sizeof out);
    data_cache_hit_writeback_invalidate(residual,sizeof residual);
    data_cache_hit_writeback_invalidate(weight,sizeof weight);
    data_cache_hit_writeback_invalidate(row_scale,sizeof row_scale);
    data_cache_hit_writeback_invalidate(act,sizeof act);
    MEMORY_BARRIER();
}

int main(void)
{
    const char *const names[] = {"regular","edge","zero"};
    const unsigned code_bytes = (unsigned)((uintptr_t)code_end-(uintptr_t)code_start);
    t64_crash_recovery_install();
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_init("v6_router_hint","v6hint28");
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!code_bytes || code_bytes > 4096 || (code_bytes&7))
        fail("imem_extent");
    debugf("V6J,BOOT,build=v6hint28,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(),CASES);
    debugf("V6J,PLAN,rows=24,cols=768,k=8,wbytes=18432,scale_bytes=96,act_bytes=1536,strips=3,tiles=3,code_bytes=%u\n",
           code_bytes);
    cal();
    unsigned errors = 0;
    for (unsigned f = 0; f < 3; ++f) {
        fixture_pack(f);
        for (unsigned j = 0; j < REPS; ++j) {
            unsigned id = f*REPS+j;
            reset_cold();
            const Stamps t = measure(code_bytes);
            transfer(GUARD_AT,dmem_guard,sizeof dmem_guard,true);
            data_cache_hit_invalidate(dmem_guard,sizeof dmem_guard);
            Errors c = verify(f);
            c.guard += guard_bad(dmem_guard,sizeof dmem_guard);
            const bool ok = passed(c);
            errors += !ok;
            debugf("V6J,CASE,id=%u,fixture=%s,cold=1,act=%u,setup=%u,work=%u,drain=%u,rank_count=%u,wall=%u\n",
                   id,names[f],t.act-t.start,t.setup-t.act,t.work-t.setup,
                   t.drain-t.work,t.end-t.drain,t.end-t.start);
            debugf("V6J,STAMP,id=%u,start=%u,act_end=%u,setup_end=%u,work_end=%u,drain_end=%u,end=%u\n",
                   id,t.start,t.act,t.setup,t.work,t.drain,t.end);
            debugf("V6J,CHECK,id=%u,rank=%u/%u/%u/%u/%u/%u/%u/%u,act_bad=%u,partial_bad=%u,dot_bad=%u,score_bad=%u,rank_bad=%u,guard_bad=%u,ok=%u\n",
                   id,out.ids[0],out.ids[1],out.ids[2],out.ids[3],out.ids[4],out.ids[5],
                   out.ids[6],out.ids[7],c.act,c.partial,c.dot,c.score,c.rank,c.guard,ok);
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6J,END,cases=%u,errors=%u\n",CASES,errors);
    for (;;) wait_ms(10);
}
