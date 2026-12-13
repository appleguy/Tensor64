/* E3fix 5/3/15/0. Only the second bus halfword has failed in two
 * localized reads. Inspect the DMA destination before releasing it.
 * The 2048-byte table is generated from the exact capsule at build.
 * This is NOT a checksum for the rest of a page. */
#include "page_heads.inc"
#if L1_CHECK_STARTS
#include "start_heads.h"
#endif
_Static_assert(sizeof(page_heads)==2048,"page head reservation");
typedef struct {
    uint32_t bus,dst,size;
    unsigned checks,fixes;
#if L1_WIRE
    unsigned restored;
#endif
    uint32_t corrected,address,got,want;
} l1_guard;
static l1_guard guard;

static void l1_guard_finish(void) {
    const unsigned page=1u<<17;
    unsigned stop=guard.bus+guard.size;
    for (unsigned a=(guard.bus+page-1)&~(page-1);a<stop;a+=page) {
        unsigned dst=guard.dst+(a-guard.bus);
        REQUIRE(a>=0x10000000u && a<0x14000000u && a+4<=stop && !(dst&3));
        volatile uint32_t *data=(volatile uint32_t *)(uintptr_t)(0xa0000000u|dst);
        uint32_t want=page_heads[(a-0x10000000u)>>17];
        uint32_t got=*data;
        guard.checks++;
#if L1_WIRE
        /* Inspect the physical word before changing it. Never count a
         * planned reconstruction as a corrected bus error. */
        unsigned mode=*(const volatile uint32_t *)&page_heads[2];
        REQUIRE(mode==1 || mode==2);
        if (mode==2) {
            uint32_t sent=(want&0xffff0000u)|(want>>16);
            REQUIRE(got==sent);
            if (sent!=want) {
                *data=want;
                __asm__ volatile("sync" ::: "memory");
                REQUIRE(*data==want);
                guard.restored++;
            }
            continue;
        }
#endif
        if (got!=want) {
            /* Fail closed on any new signature. Keep one complete record. */
            REQUIRE((got>>16)==(want>>16) && !guard.fixes);
            guard.corrected=a;
            guard.address=dst;
            guard.got=got;
            guard.want=want;
            guard.fixes++;
            *data=want;
            __asm__ volatile("sync" ::: "memory");
            REQUIRE(*data==want);
        }
    }
#if L1_CHECK_STARTS
    /* A start can be on a page boundary. Check its logical bytes after
     * the wire-2 reconstruction and before the bank reaches the SP. */
    l1_check_start(guard.bus,guard.dst,guard.size);
#endif
}
static void l1_guard_report(unsigned i) {
#if L1_CHECK_STARTS
    REQUIRE(l1_starts_seen==(i==128 ? 33u : 219u));
    debugf("LDEC,E,%u,%u,%u,%lx,%lx,%08lx,%08lx,%u,%u,V1,%u\n",i,guard.checks,guard.fixes,
           U(guard.corrected),U(guard.address),U(guard.got),U(guard.want),
           (unsigned)*(const volatile uint32_t *)&page_heads[2],guard.restored,l1_starts_seen);
    l1_starts_seen=0;
#else
#if L1_WIRE
    debugf("LDEC,E,%u,%u,%u,%lx,%lx,%08lx,%08lx,%u,%u\n",i,guard.checks,guard.fixes,
           U(guard.corrected),U(guard.address),U(guard.got),U(guard.want),
           (unsigned)*(const volatile uint32_t *)&page_heads[2],guard.restored);
#else
    debugf("LDEC,E,%u,%u,%u,%lx,%lx,%08lx,%08lx\n",i,guard.checks,guard.fixes,
           U(guard.corrected),U(guard.address),U(guard.got),U(guard.want));
#endif
#endif
    memset(&guard,0,sizeof(guard));
}
