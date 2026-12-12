/* Probe the first 16 bytes after all 491 interior page transitions.
 * All command starts and ends remain inside the same model segment.
 * Keep page, cartridge data and the two destination banks identical.
 * This probe observes errors, it cannot recover a model from them. */
#include "sweep.inc"
typedef struct {uint32_t total,dma,bad,words,first,got,count[8];} distance_row;
static distance_row passes[64];
static const unsigned distance[16]={0,8,16,24,32,48,64,96,112,120,128,144,224,256,304,512};
static void l1_distance(void) {
    dma_wait();
    pi_before=t64_pi_read();
    uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    REQUIRE(fast==T64_PI_WINDOW);
    unsigned mode=*(const volatile uint32_t *)&page_heads[2];
    REQUIRE(mode==1 || mode==2);
    for (unsigned k=0;k<64;k++) {
        unsigned g=k>>4,lead=distance[(k*5+g)&15],tail=(g&1)?128:16;
        unsigned dst=((g&2)?L1_BANK1:L1_BANK0)+0x1b00;
        const volatile uint32_t *raw=(const volatile uint32_t *)(uintptr_t)(0xa0000000u|(dst+lead));
        distance_row *s=passes+k;
        uint32_t tick=TICKS_READ();
        for (unsigned lap=0;lap<32;lap++) {
            for (unsigned i=0;i<493;i++) {
                const uint32_t *a=sweep_words[(lap^g)&1?492-i:i];
                if (a[1]) continue;
                uint32_t head=0x10000000u+(a[0]<<17);
                uint32_t t=TICKS_READ();
                dma_read_raw_async(l1_ram(dst),head-lead,lead+tail);
                dma_wait();
                pi_err|=PI_STATE&7;
                REQUIRE(!pi_err);
                s->dma+=TICKS_READ()-t;
                unsigned err=0;
                for (unsigned w=0;w<4;w++) {
                    uint32_t got=raw[w],want=a[6+w];
                    if (mode==2 && !w) want=(want&0xffff0000u)|(want>>16);
                    uint32_t diff=got^want;
                    if (!diff) continue;
                    if (!s->words) {s->first=head+4*w;s->got=got;}
                    ++err;
                    ++s->words;
                    s->count[2*w]+=(diff>>16)!=0;
                    s->count[2*w+1]+=(diff&65535)!=0;
                }
                s->bad+=err!=0;
            }
        }
        s->total=TICKS_READ()-tick;
    }
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
    REQUIRE(fast==end && restore==pi_before && !pi_err);
    for (unsigned k=0;k<64;k++) {
        distance_row *s=passes+k;
        debugf("LDEC,Z,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lx,%08lx,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lx,%lx,%lx,%lx,%lx\n",
            k,mode,distance[(k*5+(k>>4))&15],(k&16)?128:16,U(s->total),U(s->dma),U(s->bad),U(s->words),
            U(s->first),U(s->got),U(s->count[0]),U(s->count[1]),U(s->count[2]),U(s->count[3]),
            U(s->count[4]),U(s->count[5]),U(s->count[6]),U(s->count[7]),
            U(pi_before),U(fast),U(end),U(restore),U(pi_err));
    }
}
