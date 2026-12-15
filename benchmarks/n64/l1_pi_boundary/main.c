/* Measure the data returned by the first DMA. No CPU reread or repair.
 * Read both far and near samples before any log traffic or validation.
 * The far read conditions the next access, without claiming a cold row. */
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "probe_core.h"

#define PIB_U(x) ((unsigned long)(x))
#define PIB_SAMPLE 8192u
#define PIB_A 0x010f0505u
#define PIB_B 0x000f0305u
#define PIB_EDGE 4u
#define PIB_BODY (PROBE_FAR_BYTES / 4u)
#define PIB_MAX_EDITS 32u
#define PIB_CYCLES 2u
#define PIB_NTRIALS 16u
#define PIB_NGRP (2u * 4u * PIB_CYCLES)
#define PIB_FIXTURE_ID "e22802cad2c2575d4ff364b7f3fd8691b6b20e0d14484bee6d3207b60a766562"

_Static_assert(PROBE_CART_BASE == 0x10200000 && (PROBE_CART_BASE % PROBE_BOUNDARY) == 0, "fixture");
_Static_assert(PROBE_BOUNDARY == 131072 && PROBE_FIXTURE_SPAN == 1114112, "fixture size");
_Static_assert(PROBE_FAR_BYTES >= PIB_SAMPLE && (PIB_SAMPLE % 16) == 0, "buffers");
typedef struct {uint32_t words[PIB_BODY + 2*PIB_EDGE];} slab_t;
static slab_t pib_sample __attribute__((aligned(64))), far_buf __attribute__((aligned(64)));
static uint32_t expected[PROBE_CHUNK_WORDS], crc_table[256];
static int32_t cached = -1;
static unsigned measured, bad_words, edits, side_errors;
static const uint32_t windows[4] = {PIB_A, PIB_B, PIB_B, PIB_A};

#ifdef PROBE_HOST
#include "mock.h"
#else
#include <libdragon.h>
#include "../common/t64_pi_profile.h"
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
_Static_assert(T64_PI_WINDOW == PIB_B, "E3fix window");
#define REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))
#define PIB_STATE REG32(0xa4600010u)
#define PIB_RESET() (PIB_STATE=1)
#define PIB_SYNC() __asm__ volatile("sync" ::: "memory")
#define PIB_LIMIT 93750000u
static bool pib_idle(void) {
    uint32_t start = TICKS_READ();
    while (PIB_STATE & 3u) {
        if ((uint32_t)(TICKS_READ() - start) >= PIB_LIMIT) return false;
    }
    PIB_SYNC();
    return (PIB_STATE & 7u) == 0;
}
static bool pib_transfer(uint32_t addr, uint32_t *dst, uint32_t bytes, uint32_t *ticks) {
    if (!pib_idle()) return false;
    uint32_t then = TICKS_READ();
    REG32(0xa4600000u) = (uint32_t)(uintptr_t)dst & 0x1fffffffu;
    REG32(0xa4600004u) = addr;
    PIB_SYNC();
    REG32(0xa460000cu) = bytes - 1;
    PIB_SYNC();
    if (!pib_idle()) return false;
    *ticks = (uint32_t)(TICKS_READ() - then);
    return *ticks != 0 && *ticks < PIB_LIMIT;
}
#endif

static uint32_t pib_sentry(unsigned i, unsigned ordinal) {
    return 0x2ac0017bu ^ (i * 0x94d049bbu) ^ (ordinal * 0x632be5abu);
}
static void pib_arm(slab_t *s, unsigned bytes, unsigned ordinal) {
    unsigned count = bytes/4;
    for (unsigned i=0;i<2*PIB_EDGE+count;i++) s->words[i]=pib_sentry(i,ordinal);
    data_cache_hit_writeback_invalidate(s,bytes+2*PIB_EDGE*4);
}
static bool check_edges(slab_t *s, unsigned bytes, unsigned ordinal) {
    unsigned count = bytes/4;
    data_cache_hit_invalidate(s,bytes+2*PIB_EDGE*4);
    for (unsigned i=0;i<PIB_EDGE;i++) {
        unsigned last = i+PIB_EDGE+count;
        if (s->words[i]!=pib_sentry(i,ordinal) || s->words[last]!=pib_sentry(last,ordinal)) return false;
    }
    return true;
}

static void pib_crc_init(void) {
    for (unsigned i=0;i<256;i++) {
        uint32_t x=i;
        for (unsigned k=0;k<8;k++) x=(x>>1)^((x&1u)?0xedb88320u:0);
        crc_table[i]=x;
    }
}
static uint32_t pib_crc(const uint32_t *p, unsigned n) {
    uint32_t v=0xffffffffu;
    for (unsigned i=0;i<n;i++)
        for (int k=24;k>=0;k-=8)
            v=(v>>8)^crc_table[(v^(p[i]>>k))&255u];
    return v^0xffffffffu;
}

static bool pib_record(unsigned ordinal, unsigned pib_far, uint32_t addr, uint32_t ticks,
                   uint32_t bytes, int head, const uint32_t *got) {
    unsigned count=bytes/4;
    probe_span_result_t e=probe_compare_span(got,addr,count,head,expected,&cached);
    unsigned wrong=e.within+((e.r1||e.b1)?1u:0u);
    uint32_t sum=pib_crc(got,count);
    debugf("PIB,D,%u,%u,%08lx,%lu,%ld,%lu,%08lx,%lu,%lu,%lu,%u\n",
           ordinal,pib_far,PIB_U(addr),PIB_U(bytes),(long)head,PIB_U(ticks),PIB_U(sum),PIB_U(e.r1),PIB_U(e.b1),PIB_U(e.within),wrong);
    measured++;
    bad_words+=wrong;
    if (wrong>PIB_MAX_EDITS) return false;
    if (!wrong) return true;
    unsigned emitted=0;
    for (unsigned i=0;i<count;i++) {
        uint32_t a=addr+4*i, value=probe_expected_word_cached(a,expected,&cached);
        if (got[i]==value) continue;
        debugf("PIB,X,%u,%u,%u,%08lx,%08lx\n",ordinal,pib_far,i,PIB_U(got[i]),PIB_U(value));
        emitted++;
    }
    edits+=emitted;
    return emitted==wrong;
}

/* Each trial has a within-page read or one page edge at an exact displacement.
 * At displacement zero the transaction starts on the edge. */
static bool pib_trial(unsigned group,unsigned slot) {
    static const unsigned displacement[5]={0,8,24,4096,8184};
    unsigned ordinal=group*PIB_NTRIALS+slot;
    unsigned pib_near=slot ? displacement[(slot-1)%5] : 0;
    unsigned edge=slot ? 1+(slot-1)/5 : 0;
    uint32_t addr=PROBE_CART_BASE+(edge?edge*PROBE_BOUNDARY-pib_near:0x3000u);
    uint32_t other=PROBE_CART_BASE+PROBE_FAR_OFF;
    int head=edge?(int)(pib_near/4):-1;
    bool pib_far=((group/4)&1u) && edge;
    uint32_t mode=windows[group%4], t=0,ft=0;
    if ((addr & 7u) || addr+PIB_SAMPLE>PROBE_CART_BASE+PROBE_FIXTURE_BYTES) return false;
    pib_arm(&pib_sample,PIB_SAMPLE,ordinal);
    if (pib_far) pib_arm(&far_buf,PROBE_FAR_BYTES,ordinal);
    if (!pib_idle()) return false;
    uint32_t before=t64_pi_read();
    uint32_t start=t64_pi_set(mode);
    bool ok=(start==mode);
    if (ok && pib_far) ok=pib_transfer(other,far_buf.words+PIB_EDGE,PROBE_FAR_BYTES,&ft);
    if (ok) ok=pib_transfer(addr,pib_sample.words+PIB_EDGE,PIB_SAMPLE,&t);
    uint32_t end=t64_pi_read(),state=PIB_STATE;
    if (state&7u) {
        /* Never issue another measurement after a timeout or PI error.
         * Quiesce before restoring the caller's profile and reporting. */
        PIB_RESET();
        PIB_SYNC();
        ok=false;
        if (!pib_idle()) return false;
    }
    uint32_t restored=t64_pi_set(before);
    if (!ok || end!=mode || restored!=before) return false;
    if (!check_edges(&pib_sample,PIB_SAMPLE,ordinal) ||
        (pib_far && !check_edges(&far_buf,PROBE_FAR_BYTES,ordinal))) {
        side_errors++;
        return false;
    }
    debugf("PIB,G,%u,%u,%u,%08lx,%08lx,%08lx,%08lx,%08lx\n",
           ordinal,group,slot,PIB_U(before),PIB_U(start),PIB_U(end),PIB_U(restored),PIB_U(state));
    if (pib_far && !pib_record(ordinal,1,other,ft,PROBE_FAR_BYTES,-1,far_buf.words+PIB_EDGE)) return false;
    return pib_record(ordinal,0,addr,t,PIB_SAMPLE,head,pib_sample.words+PIB_EDGE);
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("PI boundaries","raw v1");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    wait_ms(3000);
    if ((PIB_STATE&7u)==4u) {PIB_RESET(); PIB_SYNC();}
    if (!pib_idle()) return 1;
    pib_crc_init();
    debugf("PIB,START,1,E3fix-ceea59df," PIB_FIXTURE_ID ",%08lx,%u,%u,%u\n",
           PIB_U(PROBE_CART_BASE),PIB_NGRP,PIB_NTRIALS,PIB_MAX_EDITS);
    bool ok=probe_cart_base_ok(PROBE_CART_BASE);
    unsigned trials=0;
    for (unsigned g=0;ok && g<PIB_NGRP;g++) {
        for (unsigned j=0;ok && j<PIB_NTRIALS;j++) {
            ok=pib_trial(g,j);
            if (ok) trials++;
        }
        if (ok) sc64aux_poll();
    }
    if (!pib_idle()) return 1;
    /* The first bit means a complete instrumented capture. The second means
     * zero raw mismatches. A dirty capture is successful evidence of a fault. */
    ok=ok && trials==PIB_NGRP*PIB_NTRIALS && measured==376 && !side_errors && edits==bad_words;
    debugf("PIB,DONE,1,%u,%u,%u,%u,%u,%u,%u\n",ok,ok&&!bad_words,trials,measured,bad_words,edits,side_errors);
#ifdef PROBE_HOST
    return ok?0:1;
#else
    for (;;) {sc64aux_poll();wait_ms(10);}
#endif
}
