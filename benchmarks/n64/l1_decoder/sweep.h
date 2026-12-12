/* Compare every byte of a 32 B transfer at a real page or 4096 B later.
 * No repairs in this measurement. No controller writes between sites.
 * Never access the USB logger, program prefix, padding, or save region. */
#include "sweep.inc"
typedef struct { uint32_t ticks,dma,windows,bad,words,signature,alien,mask,bus,got; } sweep_row;
enum { SWEEP_BLOCKS=64, SWEEP_LAPS=32 };
static sweep_row sweep_stats[SWEEP_BLOCKS];
static void l1_sweep(void) {
    dma_wait();
    pi_before=t64_pi_read();
    uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    REQUIRE(fast==T64_PI_WINDOW);
    unsigned mode=*(const volatile uint32_t *)&page_heads[2];
    REQUIRE(mode==1 || mode==2);
    for (unsigned k=0;k<SWEEP_BLOCKS;k++) {
        unsigned g=k>>3,arm=(k+g)&7,interior=arm&1,cross=(arm>>1)&1;
        unsigned dst=((arm&4)?L1_BANK1:L1_BANK0)+0x1b00;
        const volatile uint32_t *raw=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|dst);
        sweep_row *s=sweep_stats+k;
        uint32_t tick=TICKS_READ();
        for (unsigned lap=0;lap<SWEEP_LAPS;lap++) {
            for (unsigned i=0;i<493;i++) {
                const uint32_t *a=sweep_words[(lap^g)&1?492-i:i];
                if (cross && a[1]) continue;
                unsigned bus=0x10000000u+(a[0]<<17)+4096*interior-16*cross;
                const uint32_t *ref=a+2+interior*12+4-4*cross;
                uint32_t t=TICKS_READ();
                dma_read_raw_async(l1_ram(dst),bus,32);
                dma_wait();
                pi_err|=PI_STATE&7;
                REQUIRE(!pi_err);
                s->dma+=TICKS_READ()-t;
                unsigned errors=0;
                s->windows++;
                for (unsigned w=0;w<8;w++) {
                    uint32_t got=raw[w],want=ref[w];
                    if (!interior && mode==2 && w==4*cross)
                        want=(want&0xffff0000u)|(want>>16);
                    uint32_t diff=got^want;
                    if (!diff) continue;
                    if (!s->words) {s->bus=bus+4*w; s->got=got;}
                    ++errors;
                    ++s->words;
                    if (w!=4*cross || (diff>>16)) continue;
                    ++s->signature;
                    s->mask|=diff;
                    s->alien+=(diff&~(want^(want>>16)))!=0;
                }
                s->bad+=(errors!=0);
            }
        }
        s->ticks=TICKS_READ()-tick;
    }
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
    REQUIRE(fast==end && restore==pi_before && !pi_err);
    for (unsigned k=0;k<SWEEP_BLOCKS;k++) {
        sweep_row *s=sweep_stats+k;
        debugf("LDEC,Y,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%04lx,%lx,%08lx,%lx,%lx,%lx,%lx,%lx\n",
            k,mode,U(s->windows),U(s->ticks),U(s->dma),U(s->bad),U(s->words),U(s->signature),
            U(s->alien),U(s->mask),U(s->bus),U(s->got),U(pi_before),U(fast),U(end),U(restore),U(pi_err));
    }
}
