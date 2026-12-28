
enum { DMA_FLAGS = SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL,
       RSP_DONE = SP_STATUS_HALTED | SP_STATUS_BROKE };
static unsigned completed;

#define STAMP(name) ({ \
    unsigned stamp; \
    __asm__ volatile (".set push\n.set noreorder\n" \
        ".globl v6_stream_" #name "\nv6_stream_" #name ":\n" \
        "mfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop" : "=r"(stamp) :: "memory"); \
    stamp; \
})

static inline unsigned count(void)
{
    unsigned t;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(t) :: "memory");
    return t;
}

static __attribute__((noreturn)) void finish(unsigned errors)
{
    if (errors) {
        *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
        const unsigned start = count();
        while ((*SP_STATUS & DMA_FLAGS) && count()-start < TICKS_FROM_MS(250)) {}
    }
    t64_status_update(&(t64_status_data){
        .phase="Done", .verification=errors ? "FAIL" : "PASS",
    });
    debugf("V6S,END,cases=%u,errors=%u\n",completed,errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}

static __attribute__((noreturn,noinline)) void fail(const char *why)
{
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    debugf("V6S,FAIL,reason=%s\n",why);
    finish(1);
}

static __attribute__((noinline)) void wait_slow(unsigned mask, unsigned target)
{
    const unsigned start = count();
    while ((*SP_STATUS & mask) != target) {
        if (count()-start > TICKS_FROM_MS(250))
            fail("sp_timeout");
    }
}

static inline void wait_sp(unsigned mask, unsigned target)
{
    if ((*SP_STATUS & mask) != target)
        wait_slow(mask,target);
}

/* Only the CPU issues SP DMA. FULL denotes one active plus one pending.
 * Prior completion is proved by BUSY|FULL becoming clear, never FULL alone. */
static inline void submit(unsigned sp, const void *ram, unsigned bytes, bool output)
{
    wait_sp(SP_STATUS_DMA_FULL,0);
    *SP_DMA_SPADDR = sp;
    *SP_DMA_RAMADDR = PhysicalAddr(ram);
    if (output)
        *SP_DMA_WRLEN = bytes-1;
    else
        *SP_DMA_RDLEN = bytes-1;
}

static inline const void *act_ptr(shape p, unsigned slab)
{
    return p.q6 ? (const void *)&acts6[slab] : &acts4[slab];
}

static inline const void *weight_ptr(shape p, unsigned tile)
{
    return p.q6 ? packed.q6[tile].bytes : packed.q4[tile].bytes;
}

static inline void launch(const placement *m, unsigned act, unsigned bank)
{
    SP_DMEM[CONFIG_AT/4] = m->a[act];
    SP_DMEM[CONFIG_AT/4+1] = m->w[bank];
    SP_DMEM[CONFIG_AT/4+2] = m->o[bank];
    SP_DMEM[CONFIG_AT/4+3] = m->pc ? 16 : 8;
    *SP_PC = m->pc;
    *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                 SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
}

static inline void return_tile(const placement *m, unsigned bank, unsigned tile)
{
    submit(m->o[bank],returned[tile].words,m->out,true);
}

static inline void invalidate(const placement *m, unsigned tile)
{
    data_cache_hit_invalidate(returned[tile].words,m->out);
}

/* Single bank matches the .24.6 order: prefill current, run it while
 * reducing tile i-1, then fetch current before its successor can launch. */
static void single_body(shape p, const placement *m, unsigned n)
{
    for (unsigned i = 0; i < n; ++i) {
        if (i) {
            if (i % ROW_TILES == 0) {
                submit(m->a[0],act_ptr(p,i/ROW_TILES),m->act,false);
                wait_sp(DMA_FLAGS,0);
            }
            submit(m->w[0],weight_ptr(p,i),m->tile,false);
            wait_sp(DMA_FLAGS,0);
        }
        launch(m,0,0);
        if (i)
            reduce(p,i-1);
        wait_sp(RSP_DONE,RSP_DONE);
        if (i+1 < n) {
            return_tile(m,0,i);
            wait_sp(DMA_FLAGS,0);
            invalidate(m,i);
        }
    }
}

/* At launch both banks' outstanding DMA has joined. While i runs, SP
 * writes/reads the other bank and CPU consumes joined output i-2. */
static void dual_body(shape p, const placement *m, unsigned n)
{
    for (unsigned i = 0; i < n; ++i) {
        const unsigned next = i+1;
        const unsigned bank = weight_bank(i);
        launch(m,act_bank(i),bank);
        if (next < n)
            submit(m->w[bank^1u],packed.q4[next].bytes,m->tile,false);
        if (i)
            return_tile(m,bank^1u,i-1);
        if (next < n && next % ROW_TILES == 0)
            submit(m->a[act_bank(next)],act_ptr(p,next/ROW_TILES),m->act,false);
        if (i >= 2)
            reduce(p,i-2);
        wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
        if (i)
            invalidate(m,i-1);
    }
}

typedef struct { unsigned start, prime_end, tail_start, end; } endpoints;

static __attribute__((noinline,noclone)) endpoints sweep(shape p, const placement *m)
{
    const unsigned n = tile_count(p);
    const bool dual = m->banks == 2;
    __asm__ volatile ("" : : "r"(n), "r"(dual) : "memory");
    const unsigned start = STAMP(start);
    submit(m->a[0],act_ptr(p,0),m->act,false);
    wait_sp(DMA_FLAGS,0);
    submit(m->w[0],weight_ptr(p,0),m->tile,false);
    wait_sp(DMA_FLAGS,0);
    const unsigned prime_end = STAMP(prime_end);
    if (dual)
        dual_body(p,m,n);
    else
        single_body(p,m,n);
    const unsigned tail_start = STAMP(tail_start);
    return_tile(m,dual ? weight_bank(n-1) : 0,n-1);
    if (dual)
        reduce(p,n-2);
    wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
    invalidate(m,n-1);
    reduce(p,n-1);
    const unsigned end = STAMP(end);
    MEMORY_BARRIER();
    return (endpoints){start,prime_end,tail_start,end};
}

static unsigned pattern_word(unsigned off)
{
    return 0x51c0b17du ^ (off * 0x9e3779b9u);
}

static void poison_dmem(void)
{
    for (unsigned off = 0; off < DMEM_BYTES; off += 4)
        SP_DMEM[off/4] = pattern_word(off);
}

static unsigned dmem_check(shape p, const placement *m, unsigned n)
{
    unsigned errors = 0;
    for (unsigned off = 0; off < DMEM_BYTES; off += 4)
        if (!owned(m,off))
            errors += SP_DMEM[off/4] != pattern_word(off);
    for (unsigned i = 0; i < (p.q6 ? sizeof q6_const : sizeof q4_const); i += 4) {
        uint32_t want;
        memcpy(&want,(const uint8_t *)(p.q6 ? q6_const : q4_const)+i,sizeof want);
        errors += SP_DMEM[(CONST_AT+i)/4] != want;
    }
    unsigned b = m->banks == 2 ? weight_bank(n-1) : 0;
    unsigned a = m->banks == 2 ? act_bank(n-1) : 0;
    errors += (SP_DMEM[CONFIG_AT/4] != m->a[a]) + (SP_DMEM[CONFIG_AT/4+1] != m->w[b]) +
              (SP_DMEM[CONFIG_AT/4+2] != m->o[b]) + (SP_DMEM[CONFIG_AT/4+3] != (p.q6 ? 16u : 8u));
    return errors;
}

static uint32_t digest(const void *p, unsigned size, uint32_t h)
{
    const volatile uint8_t *data = UncachedAddr(p);
    for (unsigned i = 0; i < size; ++i)
        h = (h ^ data[i])*16777619u;
    return h;
}

static uint32_t input_digest(shape p, const placement *m, unsigned packed_size)
{
    return digest(act_ptr(p,0),p.slabs*m->act,digest(&packed,packed_size,2166136261u));
}

static void log_dmem(const placement *m)
{
    debugf("V6S,DMEM,kind=%s,a0=0x%04x,a1=0x%04x,w0=0x%04x,w1=0x%04x,o0=0x%04x,o1=0x%04x,"
           "act=%u,tile=%u,out=%u,const=0x%04x,cfg=0x%04x\n",
           m->kind,m->a[0],m->a[1],m->w[0],m->w[1],m->o[0],m->o[1],
           m->act,m->tile,m->out,CONST_AT,CONFIG_AT);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_consumer_stream","v6strm27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 stream"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    debugf("V6S,BOOT,build=v6strm27,memory=%u\n",(unsigned)get_memory_size());
    debugf("V6S,PLAN,shapes=gate4/dn4/dn6,q4=sddsdssd,q6=ssss,cases=20,pi=0\n");
    log_dmem(&single4);
    log_dmem(&dual4);
    log_dmem(&single6);

    for (unsigned k = 0; k < sizeof shapes/sizeof shapes[0]; ++k) {
        const shape p = shapes[k];
        const placement *base = p.q6 ? &single6 : &single4;
        const unsigned n = tile_count(p);
        const unsigned packed_size = n*(p.q6 ? sizeof(tile6) : sizeof(tile4));
        const char *order = p.q6 ? "ssss" : "sddsdssd";
        make_fixture(p);
        unsigned mark = count();
        repack(p);
        data_cache_hit_writeback(&packed,packed_size);
        const unsigned pack_time = count()-mark;
        mark = count();
        prepare(p);
        data_cache_hit_writeback((void *)act_ptr(p,0),p.slabs*base->act);
        const unsigned act_time = count()-mark;
        mark = count();
        const uint8_t *code_start = p.q6 ? q6_start : q4_start;
        const uint8_t *code_end = p.q6 ? q6_end : q4_end;
        submit(0x1000,code_start,(unsigned)(code_end-code_start),false);
        wait_sp(DMA_FLAGS,0);
        const unsigned setup = count()-mark;
        reference(p);
        const uint32_t inputs_before = input_digest(p,base,packed_size);
        debugf("V6S,PREP,shape=%s,rows=%u,cols=%u,native=%u,packed=%u,repack=%u,act=%u,setup=%u\n",
               p.name,p.rows,p.slabs*K,n*LANES*block_bytes(p),packed_size,pack_time,act_time,setup);
        for (unsigned j = 0; order[j]; ++j) {
            const placement *m = order[j] == 'd' ? &dual4 : base;
            poison();
            data_cache_hit_writeback_invalidate(returned,sizeof returned);
            poison_dmem();
            submit(CONST_AT,p.q6 ? q6_const : q4_const,p.q6 ? sizeof q6_const : sizeof q4_const,false);
            wait_sp(DMA_FLAGS,0);
            if (*PI_STATUS & 3u)
                fail("pi_busy_before");
            const endpoints t = sweep(p,m);
            if (*PI_STATUS & 3u)
                fail("pi_busy_after");
            const unsigned guard = dmem_check(p,m,n);
            const unsigned input = input_digest(p,base,packed_size) != inputs_before;
            checks c = verify(p);
            const unsigned errors = c.raw+c.logits+c.guards+guard+input;
            debugf("V6S,CASE,id=%u,shape=%s,arm=%c,warm=%u,tiles=%u,acts=%u,in=%u,out=%u,launches=%u,"
                   "prime=%u,body=%u,tail=%u,wall=%u\n",completed,p.name,order[j],(unsigned)(j==0),n,p.slabs,
                   n*m->tile+p.slabs*m->act,n*m->out,n,t.prime_end-t.start,t.tail_start-t.prime_end,
                   t.end-t.tail_start,t.end-t.start);
            debugf("V6S,STAMP,id=%u,start=%u,prime_end=%u,tail_start=%u,end=%u\n",
                   completed,t.start,t.prime_end,t.tail_start,t.end);
            debugf("V6S,CHECK,id=%u,raw=%u,logits=%u,guards=%u,dmem=%u,input=%u,errors=%u,ok=%u\n",
                   completed,n*(p.q6 ? 8 : 16),p.rows,c.guards,guard,input,errors,!errors);
            if (errors) {
                debugf("V6S,FAIL,reason=oracle,raw=%u,logits=%u\n",c.raw,c.logits);
                finish(errors);
            }
            ++completed;
        }
    }
    finish(0);
}
#endif
