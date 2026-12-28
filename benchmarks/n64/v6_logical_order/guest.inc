
#include <unistd.h>

extern char *__heap_top, *__heap_end, __bss_end[];
extern int __heap_total_size;

static _Alignas(64) planes results;
static _Alignas(64) float residual[ROWS];
static _Alignas(16) act6 activation[RANKS][2];
static float rank_coefficient[RANKS][2];
static float reference_plane[RANKS][BAND];
static uint32_t packed_digest[RANKS];
static volatile unsigned warm_sink;
static volatile unsigned format = 420;

typedef struct {
    unsigned cart, rank;
    float *out;
    const act6 *act;
    const float *coef;
} dispatch;

typedef struct {
    unsigned start, lookup_end, exec_end, upkeep_end, combine_end, end;
    unsigned order, dispatch, issue, join, wire_busy, req, bytes;
} sample;

static uint8_t *uncached(unsigned address)
{
    return (uint8_t *)(0xa0000000u + address);
}

static bool claim(void)
{
    if (get_memory_size() != 8388608 || sbrk(0) == (void *)-1 ||
        (uintptr_t)__heap_end >= 0x80600000u || __heap_top != (char *)0x807f0000u)
        return false;
    const unsigned vi = *(volatile uint32_t *)0xa4400004u & 0xffffffu;
    if (vi >= 0x580000u)
        return false;
    disable_interrupts();
    __heap_top = (char *)0x80600000u;
    __heap_total_size = (int)((uintptr_t)__heap_top-(uintptr_t)__bss_end);
    enable_interrupts();
    return true;
}

static __attribute__((noinline,noclone)) unsigned choose(void)
{
    return select_order(depths,format);
}

static __attribute__((noinline,noclone)) void bind(dispatch *d, unsigned order, bool remap)
{
    for (unsigned s = 0; s < RANKS; ++s) {
        const unsigned r = remap ? logical(order,s) : s;
        d[s] = (dispatch){CART+source(r),r,results.plane[r],activation[r],rank_coefficient[r]};
    }
}

static __attribute__((noinline,noclone)) void issue(sample *t, unsigned cart, unsigned index)
{
    const unsigned start = count();
    const unsigned dram = target(index);
    if (*PI_STATUS&7u)
        fail("pi_issue");
    const uint8_t *cached = (const uint8_t *)(0x80000000u+dram);
    /* CPU reads only the cache-line-aligned 16-byte scale trailers.
     * RSP receives the rest via SP DMA. The guard lines are disjoint. */
    for (unsigned off = Q6_DMA; off < PACKET; off += sizeof(tile6))
        __asm__ volatile ("cache 0x11,0(%0)" :: "r"(cached+off) : "memory");
    MEMORY_BARRIER();
    *PI_DRAM_ADDR = dram;
    *PI_CART_ADDR = cart;
    *PI_WR_LEN = PACKET-1;
    MEMORY_BARRIER();
    t->issue += count()-start;
    ++t->req;
    t->bytes += PACKET;
}

static __attribute__((noinline,noclone)) void join(sample *t)
{
    const unsigned start = count();
    unsigned status = *PI_STATUS;
    t->wire_busy += (status&3u) != 0;
    while (status&3u) {
        if (count()-start > TICKS_FROM_MS(250))
            fail("pi_timeout");
        status = *PI_STATUS;
    }
    if (status&4u)
        fail("pi_status");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    t->join += count()-start;
}

static __attribute__((noinline,noclone)) sample measure(bool remap, bool active)
{
    sample t = {0};
    dispatch sequence[RANKS];
    t.start = count();
    t.order = remap ? choose() : 228;
    t.lookup_end = count();
    bind(sequence,t.order,remap);
    t.dispatch = count()-t.lookup_end;

    issue(&t,sequence[0].cart,0);
    join(&t);
    for (unsigned s = 0; s < RANKS; ++s) {
        const dispatch *current = &sequence[s];
        live_act = current->act;
        live_coefficient = current->coef;
        for (unsigned b = 0; b < BANDS; ++b) {
            const unsigned index = s*BANDS+b;
            const bool next = index+1 < PHASES;
            if (next) {
                issue(&t,sequence[(index+1)/BANDS].cart,index+1);
                if (!active)
                    join(&t);
            }
            live_weight = (const tile6 *)(0x80000000u+target(index));
            live_output = current->out + b*BAND;
            sweep(shapes[0],&dual6);
            if (next && active)
                join(&t);
        }
    }
    t.exec_end = count();
    /* Plane stays CPU-owned into combine. Ordering suffices here; cache
     * invalidation for PI and SP is already charged in issue and sweep. */
    MEMORY_BARRIER();
    t.upkeep_end = count();
    combine(residual,&results);
    t.combine_end = count();
    MEMORY_BARRIER();
    t.end = count();
    return t;
}

static void setup(void)
{
    memset(&results,0xa5,sizeof results);
    data_cache_hit_writeback_invalidate(&results,sizeof results);
    for (unsigned i = 0; i < ROWS; ++i)
        residual[i] = start_residual(i);
    for (unsigned b = 0; b < 2; ++b)
        memset(uncached(target(b)-GUARD),0xa5,PACKET+2*GUARD);
    MEMORY_BARRIER();
    poison();
    data_cache_hit_writeback_invalidate(returned,sizeof returned);
    poison_dmem();
    submit(CONST_AT,q6_const,sizeof q6_const,false);
    wait_sp(DMA_FLAGS,0);
}

static void seed_cache(bool warm)
{
    volatile const uint8_t *lookup = table420;
    if (warm) {
        unsigned sum = 0;
        for (unsigned r = 0; r < RANKS; ++r)
            for (unsigned i = 0; i < ROWS; i += 4)
                sum ^= bits(*(volatile const float *)&results.plane[r][i]);
        for (unsigned i = 0; i < ROWS; i += 4)
            sum ^= bits(*(volatile const float *)&residual[i]);
        for (unsigned r = 0; r < RANKS; ++r)
            for (unsigned i = 0; i < sizeof activation[r]; i += 16)
                sum ^= *((const volatile uint8_t *)activation[r] + i);
        warm_sink = sum ^ lookup[460] ^ select_order(depths,format);
    } else {
        data_cache_hit_writeback_invalidate(residual,sizeof residual);
        data_cache_hit_invalidate((void *)table420,sizeof table420);
        data_cache_hit_invalidate((void *)table288,sizeof table288);
        data_cache_hit_invalidate(activation,sizeof activation);
    }
}

/* All four independent sources are checked on the target before the paired
 * suite. The transport control has its own armed window per request. */
static unsigned verify_carrier(void)
{
    unsigned bad = 0;
    for (unsigned r = 0; r < RANKS; ++r) {
        sample t = {0};
        open_profile();
        if (!profile_pi_idle())
            fail("carrier_busy");
        *PI_STATUS = 2;
        MEMORY_BARRIER();
        issue(&t,CART+source(r),r);
        join(&t);
        bad += !close_profile();
        bad += digest(uncached(target(r)),PACKET,2166136261u) != packed_digest[r];
    }
    return bad;
}

static bool check(unsigned id, sample t, unsigned final_rank)
{
    unsigned raw = 0, plane = 0, out = 0, guard = dmem_check(shapes[0],&dual6,TILES), pi = 0;
    /* The normal output scratch is reused per band. Verify integer lanes on
     * the final sweep and every written float in all four complete planes. */
    packet(final_rank);
    reference(shapes[0]);
    for (unsigned tile = 0; tile < TILES; ++tile)
        for (unsigned l = 0; l < LANES; ++l)
            raw += value(&returned[tile],0,l) != oracle[tile][0][l];
    guard += verify(shapes[0]).guards;
    for (unsigned i = 0; i < ROWS; ++i) {
        for (unsigned r = 0; r < RANKS; ++r)
            plane += bits(results.plane[r][i]) != bits(reference_plane[r][i%BAND]);
        out += bits(residual[i]) != bits(oracle_score(reference_plane,i));
    }
    for (unsigned i = 0; i < GUARD/4; ++i)
        guard += (results.low[i] != 0xa5a5a5a5u)+(results.high[i] != 0xa5a5a5a5u);
    for (unsigned b = 0; b < 2; ++b) {
        const volatile uint8_t *begin = uncached(target(b)-GUARD);
        for (unsigned i = 0; i < GUARD; ++i)
            guard += (begin[i] != 0xa5)+(begin[GUARD+PACKET+i] != 0xa5);
        pi += digest((const void *)(begin+GUARD),PACKET,2166136261u) != packed_digest[final_rank];
    }
    pi += t.req != PHASES || t.bytes != PHASES*PACKET;
    bool ok = !(raw|plane|out|guard|pi);
    debugf("V6LO,CHECK,id=%u,raw_bad=%u,plane_bad=%u,out_bad=%u,guard_bad=%u,pi_bad=%u,ok=%u\n",
           id,raw,plane,out,guard,pi,ok);
    return ok;
}

int main(void)
{
    static const char arms[] = "ollolool";
    t64_crash_recovery_install();
    t64_status_init("v6_logical_order","v6logical1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 logical order"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!claim() || !pipe_profile_init() || choose() != 99)
        fail("setup");
    for (unsigned r = 0; r < RANKS; ++r) {
        packet(r);
        reference(shapes[0]);
        if (!select_format(shapes[0],true))
            fail("signed");
        memcpy(reference_plane[r],expected,sizeof reference_plane[r]);
        memcpy(activation[r],acts6,sizeof activation[r]);
        memcpy(rank_coefficient[r],coefficient,sizeof rank_coefficient[r]);
        data_cache_hit_writeback(&packed,PACKET);
        packed_digest[r] = digest(&packed,PACKET,2166136261u);
    }
    data_cache_hit_writeback(activation,sizeof activation);
    submit(0x1000,q6_start,(unsigned)(q6_end-q6_start),false);
    wait_sp(DMA_FLAGS,0);

    debugf("V6LO,BOOT,build=v6logical1,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(),CASES);
    debugf("V6LO,PLAN,rows=768,ranks=4,tiles=16,req=48,packet=26880,depth=3320,down=420,identity=228,lookup=99,arms=ollolool,modes=sc/sw/ac/aw\n");
    const unsigned transport = verify_carrier();
    debugf("V6LO,TRANSPORT,req=4,bytes=107520,bad=%u,ok=%u\n",transport,transport == 0);
    if (transport)
        fail("carrier");
    for (unsigned id = 0; id < CASES; ++id) {
        const unsigned group = id/8;
        const bool warm = group&1u, active = group&2u;
        const char arm = arms[id%8];
        const bool remap = arm == 'l';
        setup();
        open_profile();
        seed_cache(warm);
        const sample t = measure(remap,active);
        const bool restored = close_profile();
        all_restored &= restored;
        emit_profile(id,restored);
        debugf("V6LO,CASE,id=%u,arm=%c,pi=%c,cache=%c,depth=3320,order=%u,total=%u\n",
               id,arm,active ? 'a' : 's',warm ? 'w' : 'c',t.order,t.end-t.start);
        debugf("V6LO,STAMP,id=%u,start=%u,lookup_end=%u,exec_end=%u,upkeep_end=%u,combine_end=%u,end=%u\n",
               id,t.start,t.lookup_end,t.exec_end,t.upkeep_end,t.combine_end,t.end);
        debugf("V6LO,PART,id=%u,dispatch=%u,issue=%u,join=%u,wire_busy=%u,req=%u,bytes=%u\n",
               id,t.dispatch,t.issue,t.join,t.wire_busy,t.req,t.bytes);
        if (!check(id,t,logical(t.order,3)) || !restored || t.order != (remap ? 99u : 228u))
            fail("oracle");
        ++completed;
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf("V6LO,END,mode=%s,cases=%u,errors=0,restored=%u\n",
           pipe_profile_mode(),completed,all_restored);
    hold();
}
