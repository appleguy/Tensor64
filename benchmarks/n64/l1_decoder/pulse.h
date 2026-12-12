/* Stock RDRAM, fixed PI, no cart logger or firmware changes. Only the first
 * 16 bits change. The adjacent 126+128 bytes and compiled code are invariant.
 * Each source window is touched at a page edge and at an aligned interior.
 * A mismatch is observed, never repaired, during this test. */
typedef struct {
    uint32_t ticks, dma, bad, first, got, sig, words, alien, ever, up, down;
} pulse_row;
enum { PULSE_BLOCKS=64, PULSE_WINDOWS=4096 };
static pulse_row pulse_rows[PULSE_BLOCKS];

static void pulse_dma(uint32_t src, uint32_t dst, uint32_t n) {
    dma_read_raw_async(l1_ram(dst),src,n);
    dma_wait();
    pi_err |= PI_STATE & 7;
    REQUIRE(!pi_err);
}
static void l1_pulse(void) {
    dma_wait();
    pi_before=t64_pi_read();
    uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    REQUIRE(fast==T64_PI_WINDOW);
    const volatile uint32_t *tag=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|L1_BANK0);
    pulse_dma(0x10122000u,L1_BANK0,64);
    uint32_t head=tag[0];
    REQUIRE(head==0x55555555u || head==0xaaaa5555u || head==0xffff5555u || head==0x00005555u);
    for (unsigned j=1;j<16;j++) REQUIRE(tag[j]==head);
    uint32_t oracle[64];
    for (unsigned i=0;i<64;i++) oracle[i]=0x391fbfa5u ^ (0x10204081u*i);
    oracle[32]=head;
    for (unsigned k=0;k<PULSE_BLOCKS;k++) {
        unsigned r=k>>3, site=(k+r)&7;
        unsigned split=((site>>1)^(r>>1))&1;
        uint32_t bus=0x10120000u+4096u*(site>>2);
        uint32_t dst=((site&1)?L1_BANK1:L1_BANK0)+0x1b00;
        const volatile uint32_t *raw=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|(dst-128));
        pulse_row *s=&pulse_rows[k];
        uint32_t t=TICKS_READ();
        for (unsigned j=0;j<PULSE_WINDOWS;j++) {
            uint32_t u=TICKS_READ();
            if (split) {
                pulse_dma(bus-128,dst-128,128);
                pulse_dma(bus,dst,128);
            } else pulse_dma(bus-128,dst-128,256);
            s->dma+=TICKS_READ()-u;
            unsigned errors=0;
            for (unsigned i=0;i<64;i++) {
                uint32_t got=raw[i], diff=got^oracle[i];
                if (!diff) continue;
                if (!s->words) { s->first=64*j+i; s->got=got; }
                ++s->words;
                ++errors;
                if (i!=32 || diff>>16) continue;
                ++s->sig;
                s->ever|=diff;
                if (diff & ~(head^(head>>16))) ++s->alien;
                while (diff) {
                    uint32_t bit=diff & (0u-diff);
                    s->up+=(bit & 0x5555u)!=0;
                    s->down+=(bit & 0xaaaau)!=0;
                    diff &= diff-1;
                }
            }
            s->bad+=(errors!=0);
        }
        s->ticks=TICKS_READ()-t;
    }
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
    REQUIRE(fast==end && restore==pi_before && !pi_err);
    for (unsigned k=0;k<PULSE_BLOCKS;k++) {
        pulse_row *s=&pulse_rows[k];
        debugf("LDEC,X,%u,%08lx,%lu,%lu,%lu,%lu,%08lx,%lu,%lu,%lu,%04lx,%lu,%lu,%lx,%lx,%lx,%lx,%lx\n",
            k,U(head),U(s->ticks),U(s->dma),U(s->bad),U(s->first),U(s->got),U(s->sig),U(s->words),
            U(s->alien),U(s->ever),U(s->up),U(s->down),U(pi_before),U(fast),U(end),U(restore),U(pi_err));
    }
}
