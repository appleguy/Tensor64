#include <unistd.h>

typedef struct { unsigned issue,len,join,idle,end,status; } transfer;
static transfer pi[PARTS];
static uint32_t act_before;

static inline void start_pi(enum part part)
{
    const packet p = packets[part];
    transfer *t = &pi[part];
    t->issue = count();
    *PI_DRAM_ADDR = p.dst;
    *PI_CART_ADDR = BUS+p.src;
    MEMORY_BARRIER();
    *PI_WR_LEN = p.bytes-1;
    t->len = count();
}

static void finish_pi(enum part part, bool sampled, unsigned when, unsigned status)
{
    transfer *t = &pi[part];
    t->join = sampled ? when : count();
    t->status = sampled ? status : *PI_STATUS;
    unsigned final = t->status;
    while (final & 3u) {
        if (count()-t->join > TICKS_FROM_MS(250))
            fail("pi_timeout");
        final = *PI_STATUS;
    }
    t->idle = count();
    if (final & 4u)
        fail("pi_error");
    *PI_STATUS = 2;
    t->end = count();
}
static uint8_t *ram(unsigned physical)
{
    return (uint8_t *)(uintptr_t)(0x80000000u|physical);
}
static volatile uint8_t *uncached(unsigned physical)
{
    return (volatile uint8_t *)(uintptr_t)(0xa0000000u|physical);
}

static bool reserve_landings(void)
{
    const unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (get_memory_size() != 8388608 || !vi ||
        vi+320u*512u*4u > K2_DST-LEASE_GUARD)
        return false;
    // Reserve from the actual linked break. The four packet ranges live in
    // this raw arena and never become malloc blocks or alternate aliases.
    void *before = sbrk(0);
    const unsigned first = PhysicalAddr(before);
    if (before == (void *)-1 || first > K2_DST-LEASE_GUARD)
        return false;
    const unsigned length = ARENA_END-first;
    void *owner = sbrk((intptr_t)length);
    return owner == before && PhysicalAddr(sbrk(0)) == ARENA_END &&
           ARENA_END < 0x7b0000u;
}

static void setup(shape p)
{
    for (unsigned i = 0; i < sizeof owners/sizeof owners[0]; ++i) {
        const enum part part = owners[i];
        const unsigned dst = packets[part].dst-LEASE_GUARD;
        unsigned size = extent(part)+2*LEASE_GUARD;
        data_cache_hit_writeback_invalidate(ram(dst),size);
        volatile uint8_t *raw = uncached(dst);
        for (unsigned j = 0; j < size; ++j)
            raw[j] = 0xa5;
    }
    memset(slots,0xa5,sizeof slots);
    memset(results,0xa5,sizeof results);
    for (unsigned i = 0; i < 2; ++i)
        memset(results[i],0,p.rows*sizeof(float));
    data_cache_hit_writeback_invalidate(slots,sizeof slots);
    k_fixture(p,false);
    unsigned exceptions_seen;
    if (!classify_band(p,2,&exceptions_seen))
        fail("scale_class");
    selective_scale = true;
    prepare(p);
    set_value_fixture();
    data_cache_hit_writeback_invalidate(&vmap,sizeof vmap);
    data_cache_hit_writeback(acts4,p.slabs*dual4.act);
    act_before = digest(acts4,p.slabs*dual4.act,0);
    poison_dmem();
    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
    wait_sp(DMA_FLAGS,0);
    submit(CONST_AT,q4_const,sizeof q4_const,false);
    wait_sp(DMA_FLAGS,0);
    memset(pi,0,sizeof pi);

    // Cold reset and the already-paid K2/V0 fills are outside every paired wall.
    open_profile();
    if (!profile_pi_idle())
        fail("preload_pi");
    *PI_STATUS = 2;
    start_pi(K2);
    finish_pi(K2,false,0,0);
    start_pi(V0);
    finish_pi(V0,false,0,0);
    if (!close_profile())
        fail("preload_restore");
}

static endpoints run_k(shape p, enum part k)
{
    const unsigned rank = k == K3;
    live_q4 = (const tile4 *)ram(packets[k].dst);
    returned = slots[rank];
    actual = results[rank];
    return sweep(p,&dual4);
}

typedef struct {
    unsigned start,seam_lo,seam_hi,seam_status,hit,v_first_lo,v_first_hi;
    unsigned v_last_lo,v_last_hi,ready,end;
    endpoints k2,k3;
} case_trace;

static __attribute__((noinline,noclone)) case_trace measure(shape p, char arm)
{
    const bool carried = arm == 'p';
    const bool low_carry = arm == 'l';
    case_trace t = {0};
    const uint8_t *v0 = ram(V0_DST);
    if (!profile_pi_idle())
        fail("case_pi");
    *PI_STATUS = 2;
    t.start = count();
    start_pi(K3);
    t.k2 = run_k(p,K2);
    if (!carried) {
        finish_pi(K3,false,0,0);
        t.k3 = run_k(p,K3);
        start_pi(V1H);
    }
    t.v_first_lo = count();
    project_stripe(v0,vmap.out);
    t.v_first_hi = count();
    t.seam_lo = count();
    if (carried || low_carry)
        t.seam_status = *PI_STATUS;
    t.seam_hi = count();
    t.hit = (carried || low_carry) && !(t.seam_status & 3u);
    if (carried && t.hit) {
        finish_pi(K3,true,t.seam_lo,t.seam_status);
        start_pi(V1H);
        t.k3 = run_k(p,K3);
    }
    if (low_carry && t.hit) {
        finish_pi(V1H,true,t.seam_lo,t.seam_status);
        start_pi(V1L);
    }
    t.v_last_lo = count();
    project_stripe(v0+PAYLOAD/2,vmap.out+STRIPE);
    t.v_last_hi = count();
    if (carried && !t.hit) {
        finish_pi(K3,false,0,0);
        start_pi(V1H);
        t.k3 = run_k(p,K3);
    }
    if (!(low_carry && t.hit)) {
        finish_pi(V1H,false,0,0);
        start_pi(V1L);
    }
    finish_pi(V1L,false,0,0);
    t.ready = count();
    t.end = count();
    return t;
}

static checks check_k(shape p, unsigned rank)
{
    k_fixture(p,rank != 0);
    reference(p);
    returned = slots[rank];
    actual = results[rank];
    return verify(p);
}

static unsigned inspect(unsigned *guards)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < sizeof owners/sizeof owners[0]; ++i) {
        const enum part part = owners[i];
        const unsigned n = extent(part);
        const volatile uint8_t *data = uncached(packets[part].dst);
        if (part <= K3)
            k_fixture(shapes[0],part == K3);
        for (unsigned j = 0; j < n; ++j)
            bad += data[j] != (part <= K3 ? expected_k_byte(j) : projected_v_byte(j,part == V1L));
        for (unsigned j = 0; j < LEASE_GUARD; ++j) {
            *guards += data[(int)j-LEASE_GUARD] != 0xa5;
            *guards += data[n+j] != 0xa5;
        }
    }
    bad += digest((const void *)uncached(PhysicalAddr(acts4)),shapes[0].slabs*dual4.act,0) != act_before;
    for (unsigned s = 0; s < 3; ++s)
        for (unsigned i = 0; i < K; ++i)
            bad += bits(vmap.x[s*K+i]) != bits(inputs[s][i]);
    for (unsigned i = 0; i < 256; ++i)
        bad += bits(byte_float[i]) != bits((float)((int)i-(i >= 128 ? 256 : 0)));
    for (unsigned i = 0; i < sizeof vmap.middle; ++i)
        *guards += vmap.middle[i] != 0xa5;
    for (unsigned i = 0; i < sizeof vmap.high; ++i)
        *guards += vmap.high[i] != 0xa5;
    for (unsigned i = 0; i < sizeof vmap.guard; ++i)
        *guards += vmap.guard[i] != 0xa5;
    return bad;
}

int main(void)
{
    const shape p = shapes[0];
    t64_crash_recovery_install();
    t64_status_init("v6_k3_stripe","v6kvs28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 K3 stripe"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!valid_packets())
        fail("packet_geometry");
    if (!reserve_landings())
        fail("landing_lease");
    if (!pipe_profile_init())
        fail("profile_init");
    debugf("V6KV,BOOT,build=v6kvs28,memory=%u,schema=1,cases=12\n",(unsigned)get_memory_size());
    debugf("V6KV,PLAN,arms=%s,rows=64,cols=768,seam=32,k_bytes=28416,v_bytes=52224\n",arms);
    for (unsigned i = 0; i < PARTS; ++i) {
        const packet a = packets[i];
        debugf("V6KV,GEOM,part=%s,src=0x%08x,dst=0x%08x,bytes=%u,wr_len=%u\n",
               a.name,BUS+a.src,a.dst,a.bytes,a.bytes-1);
    }
    unsigned errors = 0;
    for (unsigned i = 0; arms[i]; ++i) {
        setup(p);
        open_profile();
        case_trace t = measure(p,arms[i]);
        const bool restored = close_profile();
        all_restored &= restored;
        emit_profile(i,restored);
        debugf("V6KV,CASE,id=%u,arm=%c,start=%u,seam_lo=%u,seam_hi=%u,seam_status=%u,hit=%u,"
               "k2_lo=%u,k2_hi=%u,k3_lo=%u,k3_hi=%u,v_first_lo=%u,v_first_hi=%u,"
               "v_last_lo=%u,v_last_hi=%u,ready=%u,end=%u\n",
               i,arms[i],t.start,t.seam_lo,t.seam_hi,t.seam_status,t.hit,
               t.k2.start,t.k2.end,t.k3.start,t.k3.end,t.v_first_lo,t.v_first_hi,
               t.v_last_lo,t.v_last_hi,t.ready,t.end);
        const enum part carried[] = {K3,V1H,V1L};
        for (unsigned j = 0; j < sizeof carried/sizeof carried[0]; ++j) {
            const enum part part = carried[j];
            const transfer a = pi[part];
            debugf("V6KV,PI,id=%u,part=%s,issue=%u,len=%u,join=%u,idle=%u,end=%u,status=%u\n",
                   i,packets[part].name,a.issue,a.len,a.join,a.idle,a.end,a.status);
        }
        const checks k2 = check_k(p,0), k3 = check_k(p,1);
        const unsigned v = v_oracle(vmap.out,false);
        unsigned guards = k2.guards+k3.guards;
        const unsigned bytes = inspect(&guards);
        const unsigned dmem = dmem_check(p,&dual4,tile_count(p));
        const bool ok = restored && !(k2.raw+k3.raw+k2.logits+k3.logits+v+bytes+guards+dmem);
        debugf("V6KV,CHECK,id=%u,kraw_bad=%u,kout_bad=%u,vout_bad=%u,bytes_bad=%u,guard_bad=%u,dmem_bad=%u,ok=%u\n",
               i,k2.raw+k3.raw,k2.logits+k3.logits,v,bytes,guards,dmem,ok);
        errors += !ok;
        completed++;
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6KV,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),completed,errors,all_restored);
    hold();
}
