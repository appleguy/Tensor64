/* R1 and C2K DMA pressure. One owner of PI/SP, no RI or RDRAM timing writes.
 * The timer includes polling and the explicit refill policy, not setup or checks.
 */
#include <libdragon.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../common/t64_pi_profile.h"
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"

typedef struct { uint32_t pi, n, mask, other, crc; } task;
#include "fixture.h"

enum { CART=1, SIGNAL=2, CPU=4, CACHED=8, REPEAT=16, LIMIT=46875000, TRIALS=5 };
#define IO32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define UNC(p) ((volatile uint32_t *)(uintptr_t)(0xA0000000u | (p)))
#define PI_STAT IO32(0xA4600010u)
#define SP_STAT IO32(0xA4040010u)
#define BUSY 0xcu
#define UL(x) ((unsigned long)(x))
_Static_assert(TILE_BYTES % 8 == 0 && TILE_BYTES * 2 <= 4096, "DMEM slots");
_Static_assert(ARENA_START >= 2*1024*1024 && ARENA_END < 8*1024*1024, "island");

static uint32_t cart, crc_table[256], cpu_expect;
static volatile uint32_t stuck;
static void *arena;

static inline void fence(void) { __asm__ volatile ("sync" ::: "memory"); }

static void init_crc(void) {
    for (uint32_t i=0; i<256; ++i) {
        uint32_t a=i;
        for (unsigned bit=0; bit<8; ++bit) a=(a>>1)^((0u-(a&1u))&0xedb88320u);
        crc_table[i]=a;
    }
}

static uint32_t crc32_of(uint32_t dest, uint32_t bytes) {
    const volatile uint32_t *p=UNC(dest);
    uint32_t c=0xffffffffu;
    for (uint32_t j=0; j<bytes/4; ++j) {
        uint32_t w=p[j];
        for (int b=24; b>=0; b-=8) c=crc_table[(c^(w>>b))&255]^(c>>8);
    }
    return ~c;
}

static uint32_t pattern(uint32_t i) { return 0x9723e1a5u + i*0xa876d2b3u; }

#if CACHE_PANEL
_Static_assert(HOT_WORDS == 1024 && HOT_WORDS % 32 == 0, "aligned 4 KiB ring");
static volatile uint32_t warm_sink;
static inline volatile uint32_t *cached_words(void) {
    return (volatile uint32_t *)(uintptr_t)(0x80000000u | CPU_BASE);
}
#endif

static void prepare(const task *t) {
#if CACHE_PANEL
    if (t->mask&CPU)
        data_cache_hit_writeback_invalidate((void *)cached_words(), t->other);
#endif
    if (t->mask&CART) {
        volatile uint32_t *dest=UNC(t->pi-PAD);
        for (unsigned i=0; i<(t->n+2u*PAD)/4; ++i) dest[i]=0xbaad1eafu;
    }
    cpu_expect=0;
    for (unsigned j=0; j<t->other/4; ++j) {
        if (t->mask&SIGNAL) UNC(SP_BASE)[j]=pattern(j);
        if (t->mask&CPU) {
            uint32_t v=pattern(CACHE_PANEL ? j&(HOT_WORDS-1) : j)^0x5ac1f0a3u;
            UNC(CPU_BASE)[j]=v;
            cpu_expect+=v;
        }
    }
    if (t->mask&SIGNAL)
        for (unsigned j=0; j<4096/4; ++j) UNC(0x4000000u)[j]=0xababababu;
    fence();
#if CACHE_PANEL
    if (t->mask&CPU) {
        // All four variants warm the same addresses. Streaming leaves the first
        // 4 KiB warm, then loads the remaining words exactly once.
        uint32_t acc=0;
        for (unsigned j=0; j<HOT_WORDS; ++j) acc+=cached_words()[j];
        warm_sink=acc;
        fence();
    }
#endif
}

typedef struct {
    uint32_t initial, boot, phase, restored, elapsed, observed_pi, observed_sp, cpu_end;
    uint32_t sp_count, sp_bytes, cpu_words, sum, crc, pi_status, sp_status;
    uint32_t sp_during_pi, cpu_during_both, slot_start[2], slot_len[2];
} sample;

static bool idle(void) {
    uint32_t start=TICKS_READ();
    while ((PI_STAT&3u) || (SP_STAT&BUSY)) {
        if ((uint32_t)(TICKS_READ()-start)>LIMIT) return false;
    }
    return true;
}

/* On a wedged PI no cart access or USB logging can be trusted. Leave a RAM
 * failure code, with the status screen already live. No bus-mode writes. */
__attribute__((noreturn)) static void park_fault(uint32_t why) {
    stuck=why;
    fence();
    for (;;) __asm__ volatile("nop" ::: "memory");
}

static bool run(const task *t, sample *s) {
    const uint32_t sp_target=(t->mask&SIGNAL)?t->other:0;
    const uint32_t cpu_target=(t->mask&CPU)?t->other/4:0;
#if CACHE_PANEL
    const volatile uint32_t *src=(t->mask&CACHED)?cached_words():UNC(CPU_BASE);
    const uint32_t mask=(t->mask&REPEAT)?(HOT_WORDS-1u):UINT32_MAX;
#endif
    bool ok=true, pi_live=t->mask&CART, sp_live=false;
    if (!idle()) park_fault(5);
    disable_interrupts();
    if (!idle()) park_fault(1);
    s->boot=t64_pi_read();
    uint32_t bs=SP_STAT, bp=PI_STAT;
    /* Sticky PI status may predate this row (boot/DragonFS or USB).
     * Record it. One idle-only clear is allowed before the first case.
     * Every error after that point fails closed. */
    static bool first=true;
    static uint32_t initial=0;
    if (first) {
        initial=bp;
        first=false;
        if (bp&4u) {
            PI_STAT=3;
            fence();
            if (!idle()) park_fault(6);
            bp=PI_STAT;
        }
    }
    s->initial=initial;
    if ((bp&4u) || !(bs&1u)) {
        enable_interrupts();
        debugf("PANEL,PREFAIL,%08lx,%08lx\n", UL(bs), UL(bp));
        return false;
    }
    s->phase=t64_pi_set(T64_PI_WINDOW);
    if (s->phase != T64_PI_WINDOW) {
        if (t64_pi_set(s->boot)!=s->boot) park_fault(2);
        enable_interrupts();
        return false;
    }
    uint32_t start=TICKS_READ();
    if (pi_live) {
        IO32(0xA4600000u)=t->pi;
        IO32(0xA4600004u)=cart;
        IO32(0xA460000cu)=t->n-1;
        fence();
    }
    do {
        if ((uint32_t)(TICKS_READ()-start)>LIMIT) { ok=false; break; }
        uint32_t ps=PI_STAT;
        if (ps&4u) { ok=false; break; }
        if (pi_live && !(ps&3u)) {
            s->observed_pi=TICKS_READ()-start;
            pi_live=false;
        }
        uint32_t ss=SP_STAT;
        if (sp_live && !(ss&BUSY)) {
            sp_live=false;
            if (s->sp_bytes==sp_target) s->observed_sp=TICKS_READ()-start;
        }
        if (!sp_live && s->sp_bytes<sp_target) {
            unsigned sl=s->sp_count&1u, n=sp_target-s->sp_bytes;
            if (n>TILE_BYTES) n=TILE_BYTES;
            s->slot_start[sl]=s->sp_bytes;
            s->slot_len[sl]=n;
            IO32(0xA4040000u)=sl*TILE_BYTES;
            IO32(0xA4040004u)=SP_BASE+s->sp_bytes;
            IO32(0xA4040008u)=n-1;
            fence();
            sp_live=true;
            s->sp_bytes+=n;
            ++s->sp_count;
            if (pi_live && (PI_STAT&1u)) ++s->sp_during_pi;
        }
        if (s->cpu_words<cpu_target) {
            if ((SP_STAT&BUSY) && (PI_STAT&1u)) ++s->cpu_during_both;
            unsigned stop=s->cpu_words+32;
            if (stop>cpu_target) stop=cpu_target;
#if CACHE_PANEL
            // Chunks start at multiples of 32, so even a final half chunk fits.
            const volatile uint32_t *p=src+(s->cpu_words&mask);
            while (s->cpu_words<stop) {
                s->sum+=*p++;
                ++s->cpu_words;
            }
#else
            while (s->cpu_words<stop) s->sum+=UNC(CPU_BASE)[s->cpu_words++];
#endif
            if (s->cpu_words==cpu_target) s->cpu_end=TICKS_READ()-start;
        }
    } while (pi_live || sp_live || s->sp_bytes<sp_target || s->cpu_words<cpu_target);
    s->elapsed=TICKS_READ()-start;
    if (!idle()) park_fault(3);
    s->pi_status=PI_STAT;
    s->sp_status=SP_STAT;
    if (t64_pi_read()!=s->phase) ok=false;
    s->restored=t64_pi_set(s->boot);
    if (s->restored!=s->boot) park_fault(4);
    enable_interrupts();
    return ok && s->elapsed<=LIMIT && !(s->pi_status&7u) && !(s->sp_status&BUSY)
        && s->sp_bytes==sp_target && s->cpu_words==cpu_target && s->sum==cpu_expect;
}
static bool validate(const task *t, sample *s) {
    if (t->mask&CART) {
        for (uint32_t j=0; j<PAD/4; ++j)
            if (UNC(t->pi-PAD)[j]!=0xbaad1eafu || UNC(t->pi+t->n)[j]!=0xbaad1eafu) return false;
        s->crc=crc32_of(t->pi,t->n);
        if (s->crc!=t->crc || !s->observed_pi) return false;
    }
    if (t->mask&SIGNAL) {
        if (!s->observed_sp || s->sp_count!=(t->other+TILE_BYTES-1)/TILE_BYTES) return false;
        /* The last two resident tiles are checked after the timer. Earlier
         * tiles are overwritten by the normal two-slot streaming protocol. */
        for (unsigned sl=0; sl<2; ++sl) {
            for (unsigned j=0; j<s->slot_len[sl]/4; ++j)
                if (UNC(0x4000000u+sl*TILE_BYTES)[j]!=pattern(s->slot_start[sl]/4+j)) return false;
        }
        for (unsigned j=2*TILE_BYTES/4; j<4096/4; ++j)
            if (UNC(0x4000000u)[j]!=0xababababu) return false;
    }
    return !(t->mask&CPU) || s->cpu_end;
}

static bool acquire(void) {
    if (get_memory_size()!=8*1024*1024) return false;
    const unsigned cap=0x610000;
    arena=malloc(cap);
    if (!arena) return false;
    unsigned begin=PhysicalAddr(arena);
    if (begin>ARENA_START || begin+cap<ARENA_END) return false;
    data_cache_hit_writeback_invalidate((void *)(uintptr_t)(0x80000000u|ARENA_START),
                                        ARENA_END-ARENA_START);
    return true;
}

static bool row(unsigned id, unsigned trial) {
    const task *t=&cases[id];
    sample s={0};
    prepare(t);
    bool ok=run(t,&s) && validate(t,&s);
    if (!id && !trial) debugf("PANEL,PRE,%08lx\n", UL(s.initial));
    debugf("PANEL,R,%u,%u,%lu,%08lx,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%08lx,%08lx,%08lx,%08lx,%u\n",
        id,trial,UL(t->mask),UL(t->pi),UL(t->n),UL(t->other),UL(s.elapsed),UL(s.observed_pi),
        UL(s.observed_sp),UL(s.cpu_end),UL(s.sp_count),UL(s.sp_bytes),UL(s.cpu_words),UL(s.sp_during_pi),
        UL(s.cpu_during_both),UL(s.crc),UL(s.sum),UL(s.boot),UL(s.phase),UL(s.restored),UL(s.sp_status),ok);
    return ok;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("T64 DMA v" PANEL_VERSION,SOURCE_TAG);
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    init_crc();
    bool ok=dfs_init(DFS_DEFAULT_LOCATION)==DFS_ESUCCESS;
    unsigned file_size=ok?dfs_rom_size("payload.bin"):0;
    cart=ok?(dfs_rom_addr("payload.bin")&0x1fffffffu):0;
    ok=ok && cart>=0x10000000u && !(cart&7u) && cart<=0x14000000u-SOURCE_BYTES
          && file_size==SOURCE_BYTES && acquire();
    debugf("PANEL,MAP,%u,%08lx,%lu\n", (unsigned)get_memory_size(), UL(PhysicalAddr(arena)), UL(file_size));
    debugf("PANEL,START," PANEL_VERSION "," T64_PI_REQUIRED "," SOURCE_TAG ",%08lx,%u,%u,%u\n",
           UL(cart),T64_DMA_SMOKE,N_CASES,ok);
    unsigned count=0;
    for (unsigned r=0; ok && r<(T64_DMA_SMOKE?1:TRIALS); ++r) {
        for (unsigned i=0; ok && i<N_CASES; ++i) {
            unsigned j=(r%2?N_CASES-1u-i:i);
            j=(j+17u*r)%N_CASES;
            if (T64_DMA_SMOKE && !(j==0 || j==1 || j==2 || j==3 || j==6 || j==26 || j==37 || j==44 || j==60 ||
                    (CACHE_PANEL && (j==61 || j==64 || j==93 || j==96 || j==125 || j==128 || j==156)))) continue;
            ok=row(j,r);
            ++count;
            sc64aux_poll();
        }
    }
    debugf("PANEL,DONE," PANEL_VERSION ",%u,%u\n",ok,count);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
