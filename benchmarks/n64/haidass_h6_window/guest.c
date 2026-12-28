#include <libdragon.h>
#include <rsp.h>
#include <rspq.h>
#include "window.h"
#include "carrier.h"
#include "support.inc"

typedef struct {
    cut request;
    unsigned band, row, start, len0, len1, first, busy_lo, idle, last;
    bool seen;
} pi_span;

typedef struct {
    unsigned submit, flush, joined, invalidate, fold0, fold1, refined;
} band_span;

typedef struct {
    pi_span pi[PIECES];
    unsigned issued, completed, wall0, wall1;
    band_span b[3];
    int observed[3][ROWS];
    bool refined[2][ROWS];
    best_pair best;
    bool restored;
} receipt;

static receipt result;
static uint8_t expected[FULL];
static void *heap_owner;
static bool boot_owned;

static bool restore_boot(void)
{
    if (!boot_owned)
        return true;
    bool clean = profile_pi_idle() && t64_pi_read()==profile_boot && !profile_arming;
    if (!clean) {
        profile_reset_pi();
        pipe_profile_recover();
    }
    if (!profile_pi_idle() || t64_pi_read()!=profile_boot || profile_arming)
        for (;;) {}
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    set_PI_interrupt(saved_pi_irq);
    boot_owned = false;
    return clean;
}

static inline void *cached(unsigned address)
{
    return (void *)(uintptr_t)(0x80000000u | address);
}

static void launch(pi_span *s, cut c, unsigned band, unsigned row)
{
    if ((c.cart | c.dest | c.bytes) & 7u || !c.bytes ||
        c.bytes != next_cut(c.cart,c.bytes))
        failure("pi_geometry");
    *s = (pi_span){.request=c,.band=band,.row=row,.start=count_read()};
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    *PI_DRAM_ADDR = c.dest;
    *PI_CART_ADDR = 0x10000000u + c.cart;
    MEMORY_BARRIER();
    s->len0 = count_read();
    *PI_WR_LEN = c.bytes - 1;
    MEMORY_BARRIER();
    s->len1 = count_read();
}

static bool poll_pi(pi_span *s)
{
    unsigned lo = count_read();
    unsigned status = *PI_STATUS;
    unsigned hi = count_read();
    if (!s->seen) {
        s->seen = true;
        s->first = status;
    }
    if ((status & 4u) || hi-s->start > TICKS_FROM_MS(250))
        failure("pi_join");
    if (status & 3u) {
        s->busy_lo = lo;
        return false;
    }
    s->last = status;
    s->idle = hi;
    return true;
}

static void queue_next(receipt *v, cut c, unsigned band, unsigned row)
{
    if (v->issued >= PIECES || v->issued != v->completed)
        failure("pi_queue");
    launch(v->pi+v->issued++,c,band,row);
}

static void pump(receipt *v, enum format f)
{
    if (v->issued == v->completed)
        return;
    pi_span *p = v->pi+v->completed;
    if (!poll_pi(p))
        return;
    ++v->completed;
    if (p->row != ROWS)
        return;
    unsigned logical = p->band-10;
    unsigned offset = p->request.cart-cart_for(f,logical)+p->request.bytes;
    unsigned left = bytes_for(f)-offset;
    if (left) {
        unsigned cart = cart_for(f,logical)+offset;
        queue_next(v,(cut){cart,landing(f,logical)+offset,next_cut(cart,left)},p->band,ROWS);
    }
}

static void drain(receipt *v, enum format f)
{
    while (v->completed != v->issued)
        pump(v,f);
}

static void open_band(receipt *v, enum format f, unsigned band)
{
    unsigned i = band-10;
    unsigned cart = cart_for(f,i);
    queue_next(v,(cut){cart,landing(f,i),next_cut(cart,bytes_for(f))},band,ROWS);
}

static void boot_read(unsigned cart, unsigned dest, unsigned bytes)
{
    while (bytes) {
        unsigned take = next_cut(cart,bytes);
        pi_span p;
        launch(&p,(cut){cart,dest,take},0,ROWS);
        while (!poll_pi(&p)) {}
        cart += take;
        dest += take;
        bytes -= take;
    }
    *PI_STATUS = 2;
    MEMORY_BARRIER();
}

static rspq_syncpoint_t submit(enum format f, unsigned band, band_span *b)
{
    unsigned address = band==9 ? HELD : landing(f,band-10);
    b->submit = count_read();
    if (f == NATIVE)
        rspq_write(gemv_w8_id,2,address,ACT,raw_addr(band),0);
    else
        rspq_write(gemv_w8_id,3,address,ACT,raw_addr(band),f==WIDE);
    rspq_syncpoint_t fence = rspq_syncpoint_new();
    rspq_flush();
    b->flush = count_read();
    return fence;
}

static void join_rsp(receipt *v, enum format f, unsigned band, rspq_syncpoint_t fence, band_span *b)
{
    while (!rspq_syncpoint_check(fence)) {
        if (v)
            pump(v,f);
        if (count_read()-b->submit > TICKS_FROM_MS(250))
            failure("rsp_join");
    }
    b->joined = count_read();
    data_cache_hit_invalidate(cached(raw_addr(band)), ROWS*4);
    b->invalidate = count_read();
}

static int raw_dot(enum format f, unsigned band, unsigned row, activation_sums a)
{
    const void *raw = cached(raw_addr(band));
    if (f == NATIVE)
        return ((const int32_t *)raw)[row];
    const uint16_t *pair = (const uint16_t *)raw+(row/8)*16+row%8;
    int value = (int32_t)(((uint32_t)pair[8]<<16)|pair[0]);
    return (f==SIX ? 4*value : value)-a.sum;
}

static void fold(receipt *v, enum format f, unsigned band, activation_sums a,
                 const int16_t *act, enum format engine)
{
    band_span *b = v->b+band-9;
    unsigned address = band==9 ? HELD : landing(f,band-10);
    const float *scale = cached(address+bytes_for(f)-ROWS*4);
    b->fold0 = count_read();
    pump(v,engine);
    best_pair before = v->best;
    for (unsigned row = 0; row < ROWS; ++row) {
        unsigned id = band*ROWS+row;
        int dot = raw_dot(f,band,row,a);
        float coefficient = scale[row]*ACT_SCALE;
        if (f != SIX) {
            consider(&v->best,id,scaled(dot,coefficient));
        } else if (can_win(dot,a,coefficient,id,before)) {
            unsigned index = band-10;
            unsigned dest = LOW_DST+(index*ROWS+row)*LOW;
            drain(v,engine);
            queue_next(v,(cut){low_cart(index,row),dest,LOW},band,row);
            drain(v,engine);
            data_cache_hit_invalidate(cached(dest),LOW);
            dot += omitted_dot(cached(dest),act);
            consider(&v->best,id,scaled(dot,coefficient));
            v->refined[index][row] = true;
            ++b->refined;
        }
        v->observed[band-9][row] = dot;
        if ((row & 15u) == 15u)
            pump(v,engine);
    }
    b->fold1 = count_read();
}

static void reserve(void)
{
    if (get_memory_size() != 8*1024*1024)
        failure("memory");
    heap_owner = malloc_uncached_aligned(64,0x6f0000);
    unsigned lo = PhysicalAddr(heap_owner);
    unsigned vi = *(volatile unsigned *)0xa4400004u & 0xffffffu;
    if (!heap_owner || lo > RING_LO-GUARD || lo+0x6f0000 < ACT+COLS*2+GUARD ||
        vi > RING_LO-GUARD-320*512*4)
        failure("arena");
    debugf("H6W,MAP,heap=%u,end=%u,vi=%u,ring=%u,ring_end=%u,raw0=%u,raw1=%u,act=%u\n",
           lo,lo+0x6f0000,vi,RING_LO,RING_HI,RAW,RAW+RAW_STRIDE,ACT);
}

static int16_t *prepare(receipt *v, enum format f, bool refine)
{
    if (owned || !profile_pi_idle() || t64_pi_read()!=profile_boot)
        failure("boot_idle");
    profile = (pipe_profile){0};
    saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    boot_owned = true;
    /* Boot operations have a separate unarmed validation. Timed recovery
       owns the FAST proof only after profile entry. */
    data_cache_hit_writeback_invalidate(cached(RING_LO-GUARD),RING_HI-RING_LO+2*GUARD);
    data_cache_hit_writeback_invalidate(cached(RAW-GUARD),RAW_STRIDE+ROWS*4+2*GUARD);
    data_cache_hit_writeback_invalidate(cached(ACT-GUARD),COLS*2+2*GUARD);
    seed(RING_LO-GUARD,NULL,RING_HI-RING_LO+2*GUARD);
    seed(RAW-GUARD,NULL,RAW_STRIDE+ROWS*4+2*GUARD);
    seed(ACT-GUARD,NULL,COLS*2+2*GUARD);
    int16_t *act = cached(ACT);
    for (unsigned i=0;i<COLS;++i)
        act[i] = code_a(i);
    data_cache_hit_writeback(act,COLS*2);
    boot_read(seed_cart(refine),HELD,FULL);
    boot_read(cart_for(f,0),landing(f,0),bytes_for(f));
    packet(expected,NATIVE,9,refine);
    if (diff(HELD,expected,FULL))
        failure("seed_bytes");
    band_span *b = v->b;
    rspq_syncpoint_t fence = submit(NATIVE,9,b);
    join_rsp(NULL,NATIVE,9,fence,b);
    if (!restore_boot())
        failure("boot_return");
    return act;
}

static unsigned check(unsigned id, receipt *v, enum format f, bool refine, const int16_t *act)
{
    unsigned raw_bad = 0, dot_bad = 0, band_bad = 0;
    unsigned guard_bad = diff(RAW-GUARD,NULL,GUARD);
    guard_bad += diff(RAW+ROWS*4,NULL,RAW_STRIDE-ROWS*4);
    guard_bad += diff(RAW+RAW_STRIDE+ROWS*4,NULL,GUARD);
    guard_bad += diff(ACT-GUARD,NULL,GUARD)+diff(ACT+COLS*2,NULL,GUARD);
    activation_sums a = summarize(act);
    best_pair ref = {-FLT_MAX,0};
    for (unsigned k=0;k<COLS;++k)
        raw_bad += ((const volatile int16_t *)unc(ACT))[k] != code_a(k);
    for (unsigned i=0;i<3;++i) {
        packet(expected,f,i+10,false);
        band_bad += diff(landing(f,i),expected,bytes_for(f));
    }
    packet(expected,NATIVE,9,refine);
    unsigned refinements = 0;
    for (unsigned band=9;band<=11;++band) {
        best_pair previous = ref;
        for (unsigned row=0;row<ROWS;++row) {
            unsigned logical = band*ROWS+row;
            unsigned dest = LOW_DST+((band-10)*ROWS+row)*LOW;
            int exact = exact_dot(band,row);
            float scale = fp32(scale_bits(band,row,refine))*ACT_SCALE;
            bool split = f==SIX && band!=9;
            int coarse = exact;
            if (split) {
                uint8_t low[LOW];
                for (unsigned j=0;j<LOW;++j)
                    low[j] = low_byte(band,row,j);
                bool refined = v->refined[band-10][row];
                refinements += refined;
                coarse -= omitted_dot(low,act);
                dot_bad += refined != can_win(coarse,a,scale,logical,previous);
                const uint8_t *unwritten = dest<HELD+FULL ? expected+(dest-HELD) : NULL;
                band_bad += diff(dest,refined ? low : unwritten,LOW);
                dot_bad += v->observed[band-9][row] != (refined ? exact : coarse);
            } else {
                dot_bad += v->observed[band-9][row] != exact;
            }
            if (band!=9)
                raw_bad += raw_dot(f,band,row,a)!=coarse;
            consider(&ref,logical,scaled(exact,scale));
        }
    }
    unsigned seed_live = f==SIX ? landing(f,2)+HIGH : HELD;
    for (unsigned addr=HELD;addr<HELD+FULL;++addr) {
        if (addr<seed_live)
            continue;
        if (f!=SIX || addr<LOW_DST)
            band_bad += *unc(addr)!=expected[addr-HELD];
    }
    for (unsigned addr=RING_LO-GUARD;addr<RING_HI+GUARD;++addr) {
        bool held = addr>=HELD && addr<HELD+FULL;
        bool packet_live = addr>=landing(f,0) && addr<landing(f,2)+bytes_for(f);
        bool low_live = f==SIX && addr>=LOW_DST && addr<LOW_DST+ROWS*2*LOW;
        if (!(held || packet_live || low_live))
            guard_bad += *unc(addr)!=0xa5;
    }
    uint32_t bits;
    memcpy(&bits,&v->best.score,4);
    unsigned want = refine ? 11*ROWS+ROW11 : 9*ROWS;
    bool ok = !(raw_bad || dot_bad || band_bad || guard_bad) && v->restored &&
              ref.id==want && v->best.id==ref.id && !memcmp(&v->best.score,&ref.score,4) &&
              refinements==(f==SIX && refine ? 2u : 0u);
    debugf("H6W,CHECK,id=%u,refined=%u,raw_bad=%u,dot_bad=%u,band_bad=%u,guard_bad=%u,winner=%u,score=0x%08x,ok=%u\n",
           id,refinements,raw_bad,dot_bad,band_bad,guard_bad,v->best.id,(unsigned)bits,ok);
    return !ok;
}

static unsigned run(unsigned id)
{
    enum format f = formats[id]=='n' ? NATIVE : formats[id]=='w' ? WIDE : SIX;
    bool refine = seeds[id]=='r';
    receipt *v = &result;
    memset(v,0,sizeof(*v));
    v->best.score = -FLT_MAX;
    int16_t *act = prepare(v,f,refine);

    set_PI_interrupt(0);
    owned = true;
    if (!pipe_profile_enter(&profile))
        failure("profile_enter");
    v->wall0 = count_read();
    open_band(v,f,11);
    data_cache_hit_writeback(act,COLS*2);
    activation_sums a = {0};
    if (f!=NATIVE)
        a = summarize(act);
    rspq_syncpoint_t fence = submit(f,10,v->b+1);
    fold(v,NATIVE,9,a,act,f);
    join_rsp(v,f,10,fence,v->b+1);
    drain(v,f);
    open_band(v,f,12);
    fence = submit(f,11,v->b+2);
    fold(v,f,10,a,act,f);
    join_rsp(v,f,11,fence,v->b+2);
    fold(v,f,11,a,act,f);
    drain(v,f);
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    v->wall1 = count_read();
    v->restored = restore_profile();
    if (!v->restored)
        failure("profile_return");

    debugf("H6W,PROFILE,id=%u,boot=0x%08x,data=0x%08x,after=0x%08x,on=0x%08x,end=0x%08x,off=0x%08x,restored=%u\n",
           id,(unsigned)profile_boot,(unsigned)profile.data,(unsigned)profile.restored,
           (unsigned)profile.fast_on,(unsigned)profile.fast_end,(unsigned)profile.fast_off,v->restored);
    debugf("H6W,CASE,id=%u,format=%c,seed=%c,wall0=%u,wall1=%u,wall=%u,pieces=%u\n",
           id,formats[id],seeds[id],v->wall0,v->wall1,v->wall1-v->wall0,v->issued);
    for (unsigned i=0;i<v->issued;++i) {
        const pi_span *p=v->pi+i;
        debugf("H6W,PI,id=%u,piece=%u,band=%u,row=%u,cart=%u,dest=%u,bytes=%u,len0=%u,len1=%u,busy_lo=%u,idle=%u,first=%u,last=%u\n",
               id,i,p->band,p->row,p->request.cart,p->request.dest,p->request.bytes,
               p->len0,p->len1,p->busy_lo,p->idle,p->first,p->last);
    }
    for (unsigned i=0;i<3;++i) {
        const band_span *b=v->b+i;
        debugf("H6W,BAND,id=%u,band=%u,submit=%u,flush=%u,joined=%u,inv=%u,fold0=%u,fold1=%u,refined=%u\n",
               id,i+9,b->submit,b->flush,b->joined,b->invalidate,b->fold0,b->fold1,b->refined);
    }
    return check(id,v,f,refine,act);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_h6_window","h6win28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Haidass H6 window"});
    rspq_init();
    gemv_w8_init();
    if (!pipe_profile_init())
        failure("profile_init");
    debugf("H6W,BOOT,build=h6win28,memory=%u,schema=1,cases=12\n",(unsigned)get_memory_size());
    reserve();
    debugf("H6W,PLAN,arms=%s,rows=128,k=512,held=9/10,terminal=12,native=66048,high=49664,low=128\n",arms);
    unsigned errors = 0;
    for (unsigned i=0;i<CASES;++i)
        errors += run(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("H6W,END,mode=%s,cases=12,errors=%u,restored=1\n",pipe_profile_mode(),errors);
    hold();
}
