#include <unistd.h>

typedef struct { unsigned issue,len,wr,idle,join; } part_time;
typedef struct {
    unsigned start,work_start,seam,probe_lo,probe_hi,resume,work_end,end;
    unsigned probe,terminal,ack_mid,ack_end;
    part_time prefix,suffix;
    bool hit;
} sample;

static uint8_t *cached(unsigned p)
{
    return (uint8_t *)(uintptr_t)(0x80000000u | p);
}
static volatile uint8_t *uncached(unsigned p)
{
    return (volatile uint8_t *)(uintptr_t)(0xa0000000u | p);
}

static bool claim(void)
{
    const unsigned min = PREV_DST < NEXT_DST ? PREV_DST : NEXT_DST;
    const unsigned max = PREV_DST > NEXT_DST ? PREV_DST : NEXT_DST;
    const unsigned last = max+CAPACITY+GUARD;
    const unsigned vi = *(volatile uint32_t *)0xa4400004u;
    void *old = sbrk(0);
    const unsigned begin = PhysicalAddr(old);
    if (get_memory_size() != 8388608 || !vi || old == (void *)-1 ||
        vi+320u*512u*4u > min-GUARD || begin > min-GUARD || last >= 0x7b0000u ||
        (max-min < CAPACITY+GUARD*2))
        return false;
    if (sbrk((intptr_t)(last-begin)) != old || PhysicalAddr(sbrk(0)) != last)
        return false;
    data_cache_hit_writeback_invalidate(cached(PREV_DST-GUARD),CAPACITY+2*GUARD);
    data_cache_hit_writeback_invalidate(cached(NEXT_DST-GUARD),CAPACITY+2*GUARD);
    pi_destination = uncached(NEXT_DST);
    gate_packet = (const tile4 *)cached(PREV_DST);
    return true;
}

/* Same SP placement and stock operations. At each slice return both SP
 * queues and the two outstanding CPU reductions have completed. */
static __attribute__((noinline,noclone)) void sweep_slice(shape p, const uint8_t *indices, unsigned n)
{
    const placement *m = &dual4;
    const unsigned tiles = n*p.slabs;
    unsigned slab = 0, next_slab_tile = n;
    submit(m->a[0],act_ptr(p,0),m->act,false);
    wait_sp(DMA_FLAGS,0);
    submit(m->w[0],weight_ptr(p,indices[0]),m->tile,false);
    wait_sp(DMA_FLAGS,0);
    for (unsigned i = 0; i < tiles; ++i) {
        const unsigned next = i+1;
        const unsigned bank = weight_bank(i);
        const unsigned activation = slab&1u;
        launch(m,activation,bank);
        if (next < tiles)
            submit(m->w[bank^1u],weight_ptr(p,indices[next]),m->tile,false);
        if (i)
            return_tile(m,bank^1u,indices[i-1]);
        if (next < tiles && next == next_slab_tile) {
            ++slab;
            next_slab_tile += n;
            submit(m->a[activation^1u],act_ptr(p,slab),m->act,false);
        }
        if (i >= 2)
            reduce(p,indices[i-2]);
        wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
        if (i)
            invalidate(m,indices[i-1]);
    }
    const unsigned last = indices[tiles-1];
    return_tile(m,weight_bank(tiles-1),last);
    reduce(p,indices[tiles-2]);
    wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
    invalidate(m,last);
    reduce(p,last);
}

static __attribute__((noinline,noclone))
void issue_part(part_time *part, unsigned offset, unsigned dest, unsigned bytes)
{
    part->issue = count();
    *PI_DRAM_ADDR = dest;
    *PI_CART_ADDR = CART+offset;
    part->wr = bytes-1;
    MEMORY_BARRIER();
    *PI_WR_LEN = part->wr;
    MEMORY_BARRIER();
    part->len = count();
}

static volatile unsigned contiguous_ack;

static __attribute__((noinline,noclone)) void retire(part_time *part, unsigned ack)
{
    part->idle = count();
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    if (ack)
        contiguous_ack = ack;
    part->join = count();
}

static __attribute__((noinline,noclone)) sample measure(shape p, char arm)
{
    if (!profile_pi_idle())
        fail("pi_preflight");
    *PI_STATUS = 2;
    contiguous_ack = ACK_START;
    MEMORY_BARRIER();
    sample t = {0};
    t.start = count();
    issue_part(&t.prefix,PREFIX_SRC,NEXT_DST,PREFIX);
    // B89 is already joined. Recreate a cold CPU scale reader every case.
    // RSP weights stream from physical memory and no CPU reads those lines.
    for (unsigned i = 0; i < GATE_TILES; ++i)
        data_cache_hit_invalidate((void *)(gate_packet[i].bytes+Q4_DMA),sizeof(tile4)-Q4_DMA);
    t.work_start = count();
    if (arm == 'u') {
        sweep(p,&dual4);
    } else {
        sweep_slice(p,first_rows,FIRST_TILES);
        t.seam = count();
        if (arm == 'c') {
            t.probe_lo = count();
            t.probe = *PI_STATUS;
            t.probe_hi = count();
            if (t.probe&4u)
                fail("checkpoint_status");
            t.hit = try_suffix(t.probe);
            if (t.hit) {
                retire(&t.prefix,ACK_PREFIX);
                issue_part(&t.suffix,SUFFIX_SRC,NEXT_DST+PREFIX,SUFFIX);
            }
        }
        t.resume = count();
        sweep_slice(p,last_rows,ROW_TILES_GATE-FIRST_TILES);
    }
    t.work_end = count();
    t.terminal = *PI_STATUS;
    wait_pi(t.terminal,t.work_end);
    if (!t.hit) {
        retire(&t.prefix,ACK_PREFIX);
        issue_part(&t.suffix,SUFFIX_SRC,NEXT_DST+PREFIX,SUFFIX);
        wait_pi(*PI_STATUS,t.suffix.len);
    }
    t.ack_mid = contiguous_ack;
    retire(&t.suffix,ACK_END);
    t.ack_end = contiguous_ack;
    t.end = count();
    return t;
}

static unsigned guard_errors(unsigned address)
{
    const volatile uint8_t *before = uncached(address-GUARD);
    const volatile uint8_t *after = uncached(address+CAPACITY);
    unsigned bad = 0;
    for (unsigned j = 0; j < GUARD; ++j) {
        bad += before[j] != 0xa5;
        bad += after[j] != 0xa5;
    }
    return bad;
}

static unsigned packet_check(const volatile uint8_t *p)
{
    unsigned bad = 0;
    for (unsigned j = 0; j < CAPACITY; ++j)
        bad += p[j] != packet_byte(j);
    return bad;
}

static void report(unsigned id, char arm, sample t, bool restored, uint32_t act_before)
{
    shape p = shapes[0];
    checks cmp = verify(p);
    const unsigned dmem = dmem_check(p,&dual4,GATE_TILES);
    const volatile uint8_t *prev = uncached(PREV_DST);
    unsigned guards = cmp.guards+guard_errors(PREV_DST)+guard_errors(NEXT_DST);
    for (unsigned j = 0; j < sizeof guarded_result.before; ++j) {
        guards += guarded_result.before[j] != 0xa5;
        guards += guarded_result.after[j] != 0xa5;
    }
    unsigned input = digest((const void *)uncached(PhysicalAddr(acts4)),
                            p.slabs*sizeof(act4),0) != act_before;
    fixture(false);
    input += packet_check(prev);
    fixture(true);
    const unsigned pi = packet_check(pi_destination);
    const bool ok = restored && t.ack_mid == ACK_PREFIX && t.ack_end == ACK_END &&
                    !(dmem|input|cmp.raw|cmp.logits|guards|pi);
    emit_profile(id,restored);
    debugf("V6G48,CASE,id=%u,arm=%c,warm=%u,hit=%u,total=%u\n",
           id,arm,id>=3,t.hit,t.end-t.start);
    debugf("V6G48,STAMP,id=%u,start=%u,work_start=%u,seam=%u,probe_lo=%u,probe_hi=%u,resume=%u,work_end=%u,end=%u\n",
           id,t.start,t.work_start,t.seam,t.probe_lo,t.probe_hi,t.resume,t.work_end,t.end);
    debugf("V6G48,PI,id=%u,prefix_issue=%u,prefix_len=%u,prefix_wr=%u,prefix_idle=%u,prefix_join=%u,"
           "suffix_issue=%u,suffix_len=%u,suffix_wr=%u,suffix_idle=%u,suffix_join=%u,"
           "probe=0x%08x,terminal=0x%08x,ack_mid=%u,ack_end=%u\n",
           id,t.prefix.issue,t.prefix.len,t.prefix.wr,t.prefix.idle,t.prefix.join,
           t.suffix.issue,t.suffix.len,t.suffix.wr,t.suffix.idle,t.suffix.join,
           t.probe,t.terminal,t.ack_mid,t.ack_end);
    debugf("V6G48,CHECK,id=%u,raw_bad=%u,logit_bad=%u,guard_bad=%u,dmem_bad=%u,input_bad=%u,pi_bad=%u,ok=%u\n",
           id,cmp.raw,cmp.logits,guards,dmem,input,pi,ok);
    if (!ok)
        fail("oracle");
}

int main(void)
{
    const shape p = shapes[0];
    t64_crash_recovery_install();
    t64_status_init("v6_gate48","v6g4828");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 gate48"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!claim() || !pipe_profile_init())
        fail("setup");
    const unsigned a = count();
    fixture(false);
    prepare(p);
    data_cache_hit_writeback(acts4,p.slabs*sizeof(act4));
    const unsigned b = count();
    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
    wait_sp(DMA_FLAGS,0);
    const unsigned c = count();
    reference(p);
    const uint32_t act = digest(acts4,p.slabs*sizeof(act4),0);
    memset((void *)uncached(PREV_DST-GUARD),0xa5,CAPACITY+2*GUARD);
    open_profile();
    *PI_STATUS = 2;
    part_time preload;
    issue_part(&preload,PREV_SRC,PREV_DST,CAPACITY);
    wait_pi(*PI_STATUS,preload.len);
    retire(&preload,0);
    if (!close_profile())
        fail("preload_restore");

    debugf("V6G48,BOOT,build=v6g4828,memory=%u,schema=1,cases=%u\n",(unsigned)get_memory_size(),CASES);
    debugf("V6G48,PLAN,arms=%s,rows=64,cols=768,tiles=24,cut=48,prefix=17408,suffix=11008,"
           "cart_prefix=0x%08x,cart_suffix=0x%08x,dram=0x%08x,ack_start=170496\n",
           arms,CART+PREFIX_SRC,CART+SUFFIX_SRC,NEXT_DST);
    debugf("V6G48,PREP,repack_act=%u,imem=%u\n",b-a,c-b);
    for (unsigned id = 0; id < CASES; ++id) {
        memset((void *)(pi_destination-GUARD),0xa5,CAPACITY+2*GUARD);
        MEMORY_BARRIER();
        memset(&guarded_result,0xa5,sizeof guarded_result);
        poison();
        data_cache_hit_writeback_invalidate(returned,sizeof returned);
        poison_dmem();
        submit(CONST_AT,q4_const,sizeof q4_const,false);
        wait_sp(DMA_FLAGS,0);
        open_profile();
        const sample t = measure(p,arms[id]);
        const bool restored = close_profile();
        all_restored &= restored;
        report(id,arms[id],t,restored,act);
        ++completed;
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf("V6G48,END,mode=%s,cases=%u,errors=0,restored=%u\n",pipe_profile_mode(),completed,all_restored);
    hold();
}
