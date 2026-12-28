#include <errno.h>
#include <malloc.h>
#include <stdlib.h>
#include <unistd.h>

extern char __bss_end[];
extern char *__heap_top, *__heap_end;
extern int __heap_total_size;

/* Account for the full donor break as retained payload, then link this
 * fixture's own text, BSS and libraries on top as additional headroom stress. */
static _Alignas(64) struct {
    uint16_t keys[12][4][128][64], values[12][4][128][64];
    uint8_t states[32][22560], gate[32][828], down[32][828];
    float scores[3][128];
    uint8_t band[BAND_BYTES], other[OTHER_BYTES];
} v8;
_Static_assert(sizeof v8 >= DONOR_BREAK, "conservative linked V8 footprint");

static unsigned frame[2], frames, stack_low = RAM_END;
static unsigned high_break;

static void fail(const char *why)
{
    debugf("V6L,FAIL,reason=%s\n",why);
    for (;;) wait_ms(10);
}

surface_t __real_surface_alloc(tex_format_t, uint16_t, uint16_t);
surface_t __wrap_surface_alloc(tex_format_t fmt, uint16_t width, uint16_t height)
{
    surface_t s = __real_surface_alloc(fmt,width,height);
    if (fmt == FMT_RGBA16 && width == 640 && height == 240 && frames < 2) {
        if (!s.buffer || s.stride != 1280)
            fail("frame_shape");
        frame[frames++] = PhysicalAddr(s.buffer);
    }
    return s;
}

static unsigned stack_probe(void)
{
    uintptr_t sp;
    __asm__ volatile("move %0,$sp" : "=r"(sp));
    const unsigned p = PhysicalAddr((void *)sp);
    if (p < STACK_FLOOR || p >= RAM_END)
        fail("stack_window");
    if (p < stack_low)
        stack_low = p;
    return p;
}

static unsigned heap_sample(void)
{
    const unsigned end = PhysicalAddr(sbrk(0));
    if (end > HEAP_CAP || end < PhysicalAddr(__bss_end) ||
        __heap_top != (char *)(0x80000000u+HEAP_CAP))
        fail("heap_window");
    if (end > high_break)
        high_break = end;
    return end;
}

static void cap_heap(void)
{
    assert_memory_expanded();
    if (get_memory_size() != RAM_END || sbrk(0) == (void *)-1 ||
        __heap_top != (char *)(0x80000000u+STACK_FLOOR) ||
        (uintptr_t)__heap_end >= 0x80000000u+HEAP_CAP)
        fail("heap_abi");
    disable_interrupts();
    __heap_top = (char *)(0x80000000u+HEAP_CAP);
    __heap_total_size = (int)((uintptr_t)__heap_top-(uintptr_t)__bss_end);
    enable_interrupts();
}

static uint8_t *cache_at(unsigned phys) { return (uint8_t *)(0x80000000u+phys); }
static volatile uint8_t *uncached_at(unsigned phys) { return (volatile uint8_t *)(0xa0000000u+phys); }

static void touch_retained(void)
{
    volatile uint8_t *p = (volatile uint8_t *)&v8;
    for (unsigned i = 0; i < sizeof v8; i += 4096)
        p[i] = (uint8_t)(i/4096);
}

static void check_retained(void)
{
    const volatile uint8_t *p = (const volatile uint8_t *)&v8;
    for (unsigned i = 0; i < sizeof v8; i += 4096)
        if (p[i] != (uint8_t)(i/4096))
            fail("linked_sentinel");
}

static void dma_join(void)
{
    volatile uint32_t *status = (volatile uint32_t *)0xa4600010u;
    unsigned start = count();
    while (*status & 3u)
        if (count()-start > TICKS_FROM_MS(250))
            fail("pi_timeout");
    if (*status & 4u)
        fail("pi_error");
}

static void setup_sp(shape p)
{
    wait_sp(SP_STATUS_HALTED|DMA_FLAGS,SP_STATUS_HALTED);
    const bool h = p.q6;
    poison_dmem();
    const uint8_t *code = h ? q6_start : q4_start;
    submit(0x1000,code,(unsigned)((h ? q6_end : q4_end)-code),false);
    wait_sp(DMA_FLAGS,0);
    submit(CONST_AT,h ? q6_const : q4_const,h ? sizeof q6_const : sizeof q4_const,false);
    wait_sp(DMA_FLAGS,0);
}

static void consume(shape p, const placement *m)
{
    prepare(p);
    reference(p);
    poison();
    data_cache_hit_writeback((void *)act_ptr(p,0),p.slabs*m->act);
    data_cache_hit_writeback_invalidate(returned,sizeof returned);
    sweep(p,m); /* Includes final result join, invalidate and FP32 reduction. */
    wait_sp(RSP_DONE|DMA_FLAGS,RSP_DONE);
    const checks c = verify(p);
    const unsigned dmem = dmem_check(p,m,tile_count(p));
    debugf("V6L,SP,shape=%s,status=0x%08x,raw=%u,logits=%u,dmem_bad=%u,output_bad=%u\n",
           p.name,(unsigned)*SP_STATUS,tile_count(p)*(p.q6 ? 8 : 16),p.rows,
           dmem,c.raw+c.logits+c.guards);
    if (dmem || c.raw || c.logits || c.guards)
        fail("sp_oracle");
    stack_probe();
}

static unsigned inspect_slot(unsigned parity, unsigned live)
{
    const volatile uint8_t *p = uncached_at(slot_start(parity));
    unsigned bad = 0;
    for (unsigned i = 0; i < SLOT_BYTES; ++i) {
        const uint8_t want = i >= GUARD && i-GUARD < live
                           ? ((const uint8_t *)packed.q6)[i-GUARD] : 0xa5;
        bad += p[i] != want;
    }
    return bad;
}

static void poison_slots(void)
{
    for (unsigned parity = 0; parity < 2; ++parity) {
        data_cache_hit_writeback_invalidate(cache_at(slot_start(parity)),SLOT_BYTES);
        memset((void *)uncached_at(slot_start(parity)),0xa5,SLOT_BYTES);
    }
    MEMORY_BARRIER();
    /* Exercise the guard verifier with an explicitly committed cached write. */
    uint8_t *guard = cache_at(slot_start(0));
    *guard = 0x41;
    data_cache_hit_writeback_invalidate(guard,16);
    if (inspect_slot(0,0) != 1 || inspect_slot(1,0))
        fail("guard_negative");
    *uncached_at(slot_start(0)) = 0xa5;
}

static void launch_head(unsigned parity)
{
    const unsigned dest = target(parity);
    for (unsigned i = Q6_DMA; i < HEAD_BYTES; i += sizeof(tile6)) {
        const volatile uint16_t *scale = (const volatile uint16_t *)cache_at(dest+i);
        if (*scale != 0xa5a5)
            fail("stale_control");
        data_cache_hit_invalidate((void *)scale,16);
    }
    dma_read_raw_async((void *)uncached_at(dest),0x10000000u+ASSET+parity*PI_PAGE,HEAD_BYTES);
}

static void run_case(unsigned rows)
{
    unsigned sizes[REGIONS];
    workspace(rows,sizes);
    const unsigned bytes = workspace_total(sizes);
    uint8_t *arena = memalign(64,bytes);
    const unsigned phys = PhysicalAddr(arena);
    if (!arena || (phys&63) || phys < PhysicalAddr(__bss_end) || phys+bytes > HEAP_CAP)
        fail("prompt_arena");
    unsigned off = 0;
    for (unsigned i = 0; i < REGIONS; ++i) {
        memset(arena+off,0x30+i,sizes[i]);
        off += sizes[i];
    }
    const unsigned brk = heap_sample();
    errno = 0;
    if (sbrk((int)(HEAP_CAP-brk+1)) != (void *)-1 || errno != ENOMEM || heap_sample() != brk)
        fail("heap_crossing");
    debugf("V6L,WORK,rows=%u,start=0x%06x,end=0x%06x,bytes=%u,brk=0x%06x,stack=0x%06x,enomem=1\n",
           rows,phys,phys+bytes,bytes,brk,stack_probe());

    const shape gate = shapes[0], head = shapes[2];
    fixture_salt = rows;
    make_fixture(gate);
    repack(gate);
    data_cache_hit_writeback(&packed,tile_count(gate)*sizeof(tile4));
    setup_sp(gate);
    consume(gate,&dual4);
    poison_slots();
    setup_sp(head); /* Q4 joined, then release DMEM and install the head overlay. */

    launch_head(0);
    dma_join();
    if (inspect_slot(1,0))
        fail("next_parity_dirty");
    for (unsigned parity = 0; parity < 2; ++parity) {
        fixture_salt = parity*0x7423109u;
        make_fixture(head);
        repack(head);
        if (inspect_slot(parity,HEAD_BYTES))
            fail("pi_packet");

        if (parity == 0)
            launch_head(1);
        leased_head = (const tile6 *)cache_at(target(parity));
        consume(head,&dual6);
        leased_head = NULL;
        dma_join();
        debugf("V6L,PI,rows=%u,parity=%u,target=0x%06x,bytes=%u,guard_bad=0\n",
               rows,parity,target(parity),HEAD_BYTES);
        if (inspect_slot(parity,HEAD_BYTES))
            fail("parity_corruption");
    }
    off = 0;
    for (unsigned i = 0; i < REGIONS; ++i) {
        for (unsigned j = 0; j < sizes[i]; ++j)
            if (arena[off+j] != (uint8_t)(0x30+i))
                fail("workspace_sentinel");
        off += sizes[i];
    }
    check_retained();
    heap_sample();
    free(arena);
    ++completed;
}

int main(void)
{
    cap_heap();
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    debug_init(DEBUG_FEATURE_LOG_EMU);
    joypad_init();
    printf("V6 runtime lease\n");
    console_render();
    wait_ms(40);
    unsigned boot_vi = *(volatile uint32_t *)0xa4400004u;
    if (frames != 2 || frame[0]+FRAME_BYTES > HEAP_CAP || frame[1]+FRAME_BYTES > HEAP_CAP ||
        (frame[0] < frame[1]+FRAME_BYTES && frame[1] < frame[0]+FRAME_BYTES) ||
        (boot_vi != frame[0] && boot_vi != frame[1]))
        fail("frame_placement");
    debugf("V6L,BOOT,break=0x%06x,heap=0x%06x,cap=0x%06x,vi0=0x%06x,vi1=0x%06x,vi=0x%06x,frame_bytes=%u\n",
           (unsigned)PhysicalAddr(__bss_end),heap_sample(),HEAP_CAP,frame[0],frame[1],boot_vi,FRAME_BYTES);
    touch_retained();
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    run_case(32);
    run_case(43);
    debugf("V6L,END,cases=%u,errors=0,peak=0x%06x,stack_sample=0x%06x\n",
           completed,high_break,stack_low);
    for (;;) wait_ms(10);
}
