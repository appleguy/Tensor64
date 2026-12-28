
#line 1 "guest.inc"
#include <unistd.h>

extern char *__heap_top, *__heap_end, __bss_end[];
extern int __heap_total_size;

typedef struct {
    unsigned issue_start, len_end, issue_end, join_start, join_end, wr_len;
    unsigned issue_status, join_status;
    endpoints sp;
    unsigned select_start, select_end;
} band_time;

static _Alignas(16) slot stream_out[STREAM_TILES];
static _Alignas(16) float logits[STREAM_ROWS];
static pipe_profile profile;
static bool owned_profile, saved_pi_irq, all_restored = true;
static unsigned window_start, window_count, pending;
static uint16_t old_scale[MAX_TILES][LANES];

static uint8_t *uncached(unsigned addr) { return (uint8_t *)(0xa0000000u+addr); }
static tile6 *cached(unsigned addr) { return (tile6 *)(0x80000000u+addr); }

static bool setup_heap(void)
{
    if (get_memory_size() != 8388608 || sbrk(0) == (void *)-1 ||
        (uintptr_t)__heap_end >= 0x80600000u ||
        __heap_top != (char *)0x807f0000u)
        return false;
    disable_interrupts();
    __heap_top = (char *)0x80600000u;
    __heap_total_size = (int)((uintptr_t)__heap_top-(uintptr_t)__bss_end);
    enable_interrupts();
    return true;
}

static bool close_profile(void)
{
    if (!owned_profile)
        return true;
    if (!profile_pi_idle())
        profile_reset_pi();
    const bool ok = pipe_profile_leave(&profile);
    if (!ok)
        pipe_profile_recover();
    if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming)
        for (;;) {}
    set_PI_interrupt(saved_pi_irq);
    owned_profile = false;
    window_count = count()-window_start;
    return ok && profile.restored == profile_boot &&
        (profile_supported
         ? profile.data == PIPE_C_TUNED && (profile.fast_on >> 16) == 0x5b06 &&
           (profile.fast_end >> 16) == 0x5b06 && (profile.fast_off >> 16) == 0x5b00
         : profile.data == profile_boot);
}

static __attribute__((noreturn)) void hold(void)
{
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}

static void fail(const char *why)
{
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    close_profile();
    debugf("V6HS,FAIL,reason=%s\n",why);
    hold();
}

static void open_profile(void)
{
    if (owned_profile || pending || !profile_pi_idle() || t64_pi_read() != profile_boot)
        fail("profile_overlap");
    profile = (pipe_profile){0};
    window_start = count();
    saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    owned_profile = true;
    if (!pipe_profile_enter(&profile))
        fail("profile_enter");
}

static void emit_profile(const char *scope, unsigned id, bool ok)
{
    debugf("V6HS,PROFILE,scope=%s,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           scope,id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)profile.data,(unsigned)profile.restored,
           (unsigned)profile.fast_on,(unsigned)profile.fast_end,(unsigned)profile.fast_off,window_count,ok);
}

static void poison_parity(void)
{
    for (unsigned i = 0; i < 2; ++i)
        memset(uncached(STREAM_TARGET+i*STRIDE-STREAM_GUARD),0xa5,STREAM_CAPACITY+2*STREAM_GUARD);
    MEMORY_BARRIER();
}

static unsigned parity_errors(unsigned low_used, unsigned high_used)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < 2; ++i) {
        const volatile uint8_t *base = uncached(STREAM_TARGET+i*STRIDE-STREAM_GUARD);
        const unsigned used = i ? high_used : low_used;
        for (unsigned j = 0; j < STREAM_GUARD; ++j)
            bad += base[j] != 0xa5;
        for (unsigned j = STREAM_GUARD+used; j < STREAM_CAPACITY+2*STREAM_GUARD; ++j)
            bad += base[j] != 0xa5;
    }
    return bad;
}

static __attribute__((noinline,noclone)) void issue(char arm, unsigned b, unsigned n, band_time *t)
{
    const unsigned src = stream_source(arm,b), dst = stream_target(arm,b);
    const unsigned len = n-1;
    t->issue_start = count();
    t->issue_status = *PI_STATUS;
    if (!stream_legal(arm,b,n) || pending || (t->issue_status&7u) ||
        (len&0x00ffffffu)+1 != n)
        fail("pi_issue");
    const uint8_t *line = cached(dst)->bytes;
    for (unsigned off = Q6_DMA; off < n; off += sizeof(tile6))
        __asm__ volatile("cache 0x11,0(%0)" :: "r"(line+off) : "memory");
    MEMORY_BARRIER();
    *PI_DRAM_ADDR = dst;
    *PI_CART_ADDR = STREAM_CART+src;
    MEMORY_BARRIER();
    *PI_WR_LEN = len;
    t->len_end = count();
    t->wr_len = len;
    pending = n;
    t->issue_end = count();
}

static __attribute__((noinline,noclone)) void join(unsigned bytes, band_time *t)
{
    t->join_start = count();
    t->join_status = *PI_STATUS;
    if (pending != bytes || (t->join_status & 4u) ||
        ((t->join_status & 3u) && !profile_pi_idle()))
        fail("pi_join");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    pending = 0;
    t->join_end = count();
}

static unsigned setup_case(bool strip, unsigned *imem)
{
    const unsigned start = count();
    poison_parity();
    memset(stream_out,0xa5,sizeof stream_out);
    data_cache_hit_writeback_invalidate(stream_out,sizeof stream_out);
    memset(logits,0,sizeof logits);
    poison_dmem();
    submit(CONST_AT,q6_const,sizeof q6_const,false);
    wait_sp(DMA_FLAGS,0);
    const unsigned code_start = count();
    const uint8_t *code = strip ? strip_start : q6_start;
    const uint8_t *end = strip ? strip_end : q6_end;
    const unsigned bytes = (uintptr_t)end-(uintptr_t)code;
    if (!bytes || bytes > 4096 || (bytes&7))
        fail("imem");
    submit(0x1000,code,bytes,false);
    wait_sp(DMA_FLAGS,0);
    *imem = count()-code_start;
    return count()-start;
}

static checks stream_verify(char arm, unsigned nb, unsigned argmax, float best)
{
    const shape p = stream_shape(arm);
    checks c = {0};
    unsigned expected_argmax = 0;
    float expected_best = -__builtin_inff();
    for (unsigned b = 0; b < nb; ++b) {
        stream_native(arm,b);
        native_oracle(p);
        for (unsigned t = 0; t < tile_count(p); ++t)
            for (unsigned l = 0; l < LANES; ++l)
                c.raw += value(stream_out+b*tile_count(p)+t,0,l) != oracle[t][0][l];
        for (unsigned r = 0; r < p.rows; ++r) {
            const unsigned i = b*p.rows+r;
            c.logits += bits(logits[i]) != bits(expected[r]);
            if (expected[r] > expected_best) {
                expected_argmax = i;
                expected_best = expected[r];
            }
        }
    }
    c.logits += expected_argmax != argmax || bits(expected_best) != bits(best);
    for (unsigned i = 0; i < STREAM_TILES; ++i) {
        const slot *out = stream_out+i;
        for (unsigned j = 0; j < 8; ++j)
            c.guards += (out->before[j] != 0xa5a5) + (out->after[j] != 0xa5a5);
        const unsigned live = i < nb*tile_count(p) ? 16 : 0;
        for (unsigned j = live; j < 32; ++j)
            c.guards += out->words[j] != 0xa5a5;
    }
    for (unsigned i = nb*p.rows; i < STREAM_ROWS; ++i)
        c.guards += bits(logits[i]) != 0;
    return c;
}

static void emit_band(unsigned id, char arm, unsigned b, unsigned n, const band_time *t)
{
    debugf("V6HS,BAND,id=%u,b=%u,src=0x%08x,dst=0x%08x,bytes=%u,wr_len=%u,issue_start=%u,len_end=%u,issue_end=%u,join_start=%u,join_end=%u,work_start=%u,prime_end=%u,tail_start=%u,sp_end=%u,work_end=%u,select_end=%u,issue_status=0x%08x,join_status=0x%08x\n",
           id,b,STREAM_CART+stream_source(arm,b),stream_target(arm,b),n,t->wr_len,
           t->issue_start,t->len_end,t->issue_end,t->join_start,t->join_end,
           t->sp.start,t->sp.prime_end,t->sp.tail_start,t->sp.end,t->select_start,t->select_end,
           t->issue_status,t->join_status);
}

static bool stream_case(unsigned id)
{
    const char arm = stream_arms[id], impl = implementations[id];
    const shape p = stream_shape(arm);
    const unsigned nb = stream_bands(arm), n = p.rows*ROW_BYTES;
    const bool strip = impl == 'p';
    band_time time[STREAM_BANDS] = {0};
    unsigned imem, argmax = 0;
    float best = -__builtin_inff();
    stream_inputs(p);
    const unsigned setup = setup_case(strip,&imem);

    open_profile();
    const unsigned start = count();
    prepare(p);
    for (unsigned s = 0; s < p.slabs; ++s)
        if (!t64_q6_scale_prepare_vr4300(alpha[s],coefficient+s))
            fail("scale_prepare");
    reduce_tile = reduce_fixed;
    data_cache_hit_writeback(acts6,sizeof acts6);
    const unsigned prep = count()-start;
    issue(arm,0,n,time);
    for (unsigned b = 0; b < nb; ++b) {
        band_time *t = time+b;
        join(n,t);
        if (b+1 < nb)
            issue(arm,b+1,n,t+1);
        live_weight = cached(stream_target(arm,b));
        live_return = stream_out+b*tile_count(p);
        live_result = logits+b*p.rows;
        t->sp = strip ? sweep_strips(p) : sweep(p,&dual6);
        t->select_start = count();
        for (unsigned r = b*p.rows; r < (b+1)*p.rows; ++r)
            if (logits[r] > best) {
                best = logits[r];
                argmax = r;
            }
        t->select_end = count();
    }
    const unsigned end = count();
    const bool restored = close_profile();
    all_restored &= restored;
    unsigned dmem = strip ? strip_dmem_check() : dmem_check(p,&dual6,tile_count(p));
    checks c = stream_verify(arm,nb,argmax,best);
    c.guards += parity_errors(arm == 'b' ? n : 0,n);
    unsigned open = 0, joined = 0, work = 0, prime = 0, drain = 0, select = 0, len_bad = 0;
    for (unsigned b = 0; b < nb; ++b) {
        const band_time *t = time+b;
        open += t->issue_end-t->issue_start;
        joined += t->join_end-t->join_start;
        work += t->sp.end-t->sp.start;
        prime += t->sp.prime_end-t->sp.start;
        drain += t->sp.end-t->sp.tail_start;
        select += t->select_end-t->select_start;
        len_bad += t->wr_len != n-1;
    }
    const bool ok = restored && !(dmem|c.raw|c.logits|c.guards|len_bad);
    emit_profile("case",id,restored);
    debugf("V6HS,CASE,id=%u,arm=%c,impl=%c,rows=%u,bands=%u,bytes=%u,cmds=%u,setup=%u,imem=%u,prep=%u,pi_open=%u,pi_join=%u,work=%u,prime=%u,drain=%u,select=%u,total=%u,start=%u,end=%u\n",
           id,arm,impl,p.rows*nb,nb,n*nb,nb,setup,imem,prep,open,joined,work,prime,drain,select,end-start,start,end);
    for (unsigned b = 0; b < nb; ++b)
        if (b < 2 || b+1 == nb)
            emit_band(id,arm,b,n,time+b);
    debugf("V6HS,CHECK,id=%u,raw_bad=%u,logit_bad=%u,guard_bad=%u,dmem_bad=%u,len_bad=%u,argmax=%u,logit_bits=0x%08x,ok=%u\n",
           id,c.raw,c.logits,c.guards,dmem,len_bad,argmax+(arm == 't' ? 31928 : 0),(unsigned)bits(best),ok);
    return ok;
}

static bool transport(unsigned id, char arm, unsigned b)
{
    const shape p = stream_shape(arm);
    const unsigned n = p.rows*ROW_BYTES, dst = stream_target(arm,b);
    const unsigned tiles = tile_count(p);
    band_time t = {0};
    if (!stream_pack(arm,b))
        fail("transport_format");
    const volatile tile6 *alias = cached(dst);
    for (unsigned i = 0; i < tiles; ++i)
        for (unsigned j = 0; j < LANES; ++j)
            old_scale[i][j] = alias[i].halves[Q6_DMA/2+j];

    open_profile();
    issue(arm,b,n,&t);
    join(n,&t);
    const bool restored = close_profile();
    all_restored &= restored;
    unsigned bad = t.wr_len != n-1, changed = 0;
    const volatile uint8_t *in = uncached(dst);
    for (unsigned off = 0; off < n; ++off)
        bad += in[off] != packet_byte(off);
    for (unsigned i = 0; i < tiles; ++i)
        for (unsigned j = 0; j < LANES; ++j) {
            const uint16_t want = packed.q6[i].halves[Q6_DMA/2+j];
            changed += old_scale[i][j] != want;
            bad += alias[i].halves[Q6_DMA/2+j] != want;
        }
    bad += changed == 0;
    bad += parity_errors(b || arm == 't' ? 65520 : n, arm == 't' ? n : b ? n : 0);
    emit_profile("transport",id,restored);
    debugf("V6HS,TRANSPORT,id=%u,arm=%c,b=%u,src=0x%08x,dst=0x%08x,bytes=%u,wr_len=%u,alias_changed=%u,bad=%u\n",
           id,arm,b,STREAM_CART+stream_source(arm,b),dst,n,t.wr_len,changed,bad);
    return restored && !bad;
}

int main(void)
{
    if (!setup_heap())
        for (;;) {}
    t64_crash_recovery_install();
    t64_status_init("v6_head_signed_stream","v6hss28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 signed head stream"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    const unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (!vi || vi > 0x600000u-320u*512u*4u || !pipe_profile_init())
        fail("setup");
    debugf("V6HS,BOOT,build=v6hss28,memory=%u,schema=1,cases=10\n",(unsigned)get_memory_size());
    debugf("V6HS,PLAN,impl=%s,arms=%s,rows=104,bands=16,bytes=1048320\n",implementations,stream_arms);
    const unsigned claim = count();
    for (unsigned i = 0; i < 2; ++i)
        data_cache_hit_writeback_invalidate(cached(STREAM_TARGET+i*STRIDE-STREAM_GUARD),STREAM_CAPACITY+2*STREAM_GUARD);
    const unsigned claim_end = count();
    debugf("V6HS,INIT,claim=%u\n",claim_end-claim);
    unsigned errors = 0, id = 0;
    for (; stream_arms[id]; ++id)
        errors += !stream_case(id);

    poison_parity();
    for (unsigned b = 0; b < STREAM_BANDS; ++b)
        errors += !transport(b,'b',b);
    // Keep old aliases warm while clearing the tail's now-unused suffix.
    memset(uncached(STREAM_TARGET+STRIDE+72*ROW_BYTES),0xa5,STREAM_CAPACITY-72*ROW_BYTES);
    MEMORY_BARRIER();
    errors += !transport(STREAM_BANDS,'t',0);

    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6HS,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),id,errors,all_restored);
    hold();
}
