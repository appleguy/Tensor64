/* Diagnostic build only. Inspect the first 16 logical bytes after PI
 * finishes each cold or streamed transfer. No extra cartridge reads. */
#include "start_heads.inc"
enum { L1_STARTS = sizeof(start_bus)/sizeof(start_bus[0]) };
_Static_assert(L1_STARTS==sizeof(start_word)/sizeof(start_word[0]),"start table length");
_Static_assert(sizeof(start_word[0])==16,"start check size");
static unsigned l1_starts_seen;

#ifndef L1_START_PTR
#define L1_START_PTR(dst) ((const volatile uint32_t *)(uintptr_t)(0xa0000000u|(dst)))
#endif

static void l1_check_start(uint32_t bus, uint32_t dst, unsigned bytes) {
    unsigned lo=0, hi=L1_STARTS;
    while (lo<hi) {
        unsigned m=lo+(hi-lo)/2;
        if (start_bus[m]<bus) lo=m+1;
        else hi=m;
    }
    if (lo==L1_STARTS || start_bus[lo]!=bus || bytes<16 || ((dst|bus|bytes)&7)) {
        debugf("LDEC,HU,%08lx,%lx,%u\n",U(bus),U(dst),bytes);
        l1_fail(__LINE__);
    }
    const volatile uint32_t *p=L1_START_PTR(dst);
    for (unsigned j=0;j<4;j++) {
        uint32_t got=p[j], want=start_word[lo][j];
        if (got!=want) {
            debugf("LDEC,HF,%08lx,%lx,%u,%u,%08lx,%08lx\n",
                   U(bus),U(dst),bytes,j,U(got),U(want));
            l1_fail(__LINE__);
        }
    }
    l1_starts_seen++;
}
