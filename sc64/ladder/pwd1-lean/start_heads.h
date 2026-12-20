/* Diagnostic build only. Inspect the first 16 logical bytes after PI
 * finishes each cold or streamed transfer. No extra cartridge reads. */
#include "start_heads.inc"
enum { L1_STARTS = sizeof(start_bus)/sizeof(start_bus[0]) };
_Static_assert(L1_STARTS==sizeof(start_word)/sizeof(start_word[0]),"start table length");
_Static_assert(sizeof(start_word[0])==16,"start check size");
static unsigned l1_starts_seen, hf_bad; static uint32_t hf_rec[6], hf_dbg[12]; static uint32_t hf_x[12] __attribute__((aligned(16)));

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
            if (!hf_bad) {hf_rec[0]=bus;hf_rec[1]=dst;hf_rec[2]=bytes;hf_rec[3]=j;hf_rec[4]=got;hf_rec[5]=want;}
            if (hf_bad==0) {
                uint32_t now[4]; for (unsigned q=0;q<4;q++) now[q]=p[q];
                for (unsigned r=0;r<2;r++) { data_cache_hit_writeback_invalidate(hf_x+4*r,16); t64_pi_set(0x000f0305u); dma_read_raw_async(hf_x+4*r,bus,16); dma_wait(); }
                t64_pi_set(T64_PI_WINDOW);
                volatile uint32_t *u=(volatile uint32_t *)(uintptr_t)(0xa0000000u|((uint32_t)(uintptr_t)hf_x&0x1fffffffu));
                for (unsigned q=0;q<8;q++) hf_x[8+(q&3)]=0;
                for (unsigned q=0;q<4;q++) hf_dbg[q]=now[q];
                for (unsigned q=0;q<8;q++) hf_dbg[4+q]=u[q];
            }
            hf_bad++;
        }
    }
    l1_starts_seen++;
}
