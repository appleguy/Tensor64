/* Optional PI page experiment. The SP reads only the bank opposite PI.
 * Run separately from cold boot and token timing. All compared memory is
 * DMA-only except for diagnostics through KSEG1. No automatic repairs. */
#include "page_test.inc"
typedef struct {
    uint32_t bad,signature,words,at,got,ticks,submit,sp,tail;
} l1_study_result;
enum { L1_STUDY_BLOCKS=48 };
static l1_study_result study[L1_STUDY_BLOCKS];
DEFINE_RSP_UCODE(rsp_dma_loop);
_Static_assert(L1_BANK0_BYTES>=65536 && L1_BANK1_BYTES>=65536,"SP ring");
static const uint32_t banks[]={L1_BANK0,L1_BANK1};
static const uint32_t pages[]={0x12cc0000,0x13c20000,0x11c60000};
static const uint32_t offsets[]={0x1300,0x1d00,0x1b00};

/* Same preparation and checking addresses regardless of arm. The SP walks
 * 32 x 2 KiB in a ring. Verify the whole final DMEM transfer after draining. */
static uint32_t l1_sp_word(unsigned block,unsigned i) {
    return 0xb8240000u^(block<<16)^i;
}
static unsigned l1_start_load(unsigned k,unsigned src,unsigned busy) {
    volatile uint32_t *ring=(volatile uint32_t *)(uintptr_t)(0xa0000000u|src);
    for (unsigned i=0;i<16384;i++) ring[i]=l1_sp_word(k,i);
    __asm__ volatile("sync" ::: "memory");
    REQUIRE(*SP_STATUS&SP_STATUS_HALTED);
    if (!busy) return 0;
    SP_DMEM[0x7f0/4]=0;
    SP_DMEM[0x7f4/4]=src;
    *SP_STATUS=SP_WSTATUS_CLEAR_SIG0;
    rsp_run_async();
    uint32_t t=TICKS_READ();
    while (SP_DMEM[0x7f0/4]<4) REQUIRE(TICKS_READ()-t<46875000u);
    return SP_DMEM[0x7f0/4];
}
static void l1_stop_load(unsigned k,unsigned start,l1_study_result *s) {
    unsigned end=SP_DMEM[0x7f0/4];
    REQUIRE(!(*SP_STATUS&SP_STATUS_HALTED) && end>start);
    *SP_STATUS=SP_WSTATUS_SET_SIG0;
    uint32_t t=TICKS_READ();
    while (!(*SP_STATUS&SP_STATUS_HALTED)) REQUIRE(TICKS_READ()-t<46875000u);
    *SP_STATUS=SP_WSTATUS_CLEAR_SIG0;
    unsigned n=SP_DMEM[0x7f0/4];
    REQUIRE(n>=end && !(*SP_STATUS&0x0c));
    for (unsigned i=0;i<512;i++)
        REQUIRE(SP_DMEM[0x800/4+i]==l1_sp_word(k,((n-1)&31)*512+i));
    s->sp=end-start;
    s->tail=n;
}

static void l1_pump(unsigned src,unsigned dst,unsigned n) {
    dma_read_raw_async(l1_ram(dst),src,n);
    dma_wait();
    pi_err|=PI_STATE&7;
    REQUIRE(!pi_err);
}
static void l1_exercise_pages(void) {
    /* Idle ABBA, active BAAB. Each half exercises all four arms per site. */
    static const unsigned loaded[]={0,1,1,0,0,1,1,0};
    rsp_load(&rsp_dma_loop);
    dma_wait();
    pi_before=t64_pi_read();
    uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    REQUIRE(fast==T64_PI_WINDOW);
    /* Eight rounds, rotate exact (page,bank) pairs throughout.
     * Each block compares all 64 words of 4096 windows before any USB log. */
    for (unsigned k=0;k<L1_STUDY_BLOCKS;k++) {
        unsigned round=k/6,site=(k+round)%6,p=site>>1;
        unsigned split=(round^(round>>2))&1;
        uint32_t edge=pages[p],target=banks[site&1]+offsets[p];
        const volatile uint32_t *raw=(const volatile uint32_t *)(uintptr_t)
            (0xa0000000u|(target-128));
        l1_study_result *s=&study[k];
        unsigned start=l1_start_load(k,banks[1-(site&1)],loaded[round]);
        uint32_t t=TICKS_READ();
        for (unsigned j=0;j<4096;j++) {
            uint32_t u=TICKS_READ();
            if (split) {
                l1_pump(edge-128,target-128,128);
                l1_pump(edge,target,128);
            } else l1_pump(edge-128,target-128,256);
            s->submit+=TICKS_READ()-u;
            unsigned bad=0,sig=0;
            for (unsigned i=0;i<64;i++) {
                uint32_t got=raw[i],want=window_words[p][i];
                if (got!=want) {
                    if (!s->words) {s->at=j*64+i;s->got=got;}
                    s->words++;
                    bad++;
                    sig+=(i==32 && got>>16==want>>16);
                }
            }
            s->bad+=bad>0;
            s->signature+=(bad==1 && sig==1);
        }
        s->ticks=TICKS_READ()-t;
        if (loaded[round]) l1_stop_load(k,start,s);
    }
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
    REQUIRE(fast==end && restore==pi_before && !pi_err);
    rsp_load(&rsp_l1w4);
    for (unsigned k=0;k<L1_STUDY_BLOCKS;k++) {
        unsigned round=k/6,site=(k+round)%6,p=site>>1;
        l1_study_result *s=&study[k];
        debugf("LDEC,S,%u,%lx,%lx,%u,%lu,%lu,%lu,%lu,%08lx,%lu,%lu,%lx,%lx,%lx,%lx,%lx,%u,%lu,%lu\n",
           k,U(pages[p]),U(banks[site&1]+offsets[p]),(round^(round>>2))&1,
           U(s->bad),U(s->signature),U(s->words),U(s->at),U(s->got),U(s->submit),U(s->ticks),
           U(pi_before),U(fast),U(end),U(restore),U(pi_err),loaded[round],U(s->sp),U(s->tail));
    }
}
