/* HOST build / UNCLEAN. No timing-register writes or RDRAM-register reads.
 * Compact samples stay in RDRAM; all USB logging follows all timed samples. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "cases_gen.h"

#ifndef PROBE_BUILD_ID
#define PROBE_BUILD_ID "unbuilt"
#endif
#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define VI_CONTROL V32(0xa4400000u)
typedef struct { uint32_t start, end, value; } raw_sample;
typedef struct { raw_sample raw; uint32_t ci, rep, role, status; } saved_sample;
extern void cpu_measure(uintptr_t fn, uintptr_t data, uint32_t seed_flags, raw_sample *out);
static uint32_t data_words[16] __attribute__((aligned(8192)));
static saved_sample samples[PROBE_REPS * PROBE_CASES * 2];
static uint32_t transcript_crc;

static uint32_t rng(uint32_t x) { x ^= x << 13; x ^= x >> 17; return x ^ (x << 5); }
static uintptr_t cached(uintptr_t x) { return (x & 0x1fffffffu) | 0x80000000u; }
static uintptr_t uncached(uintptr_t x) { return (x & 0x1fffffffu) | 0xa0000000u; }

static void emit(const char *line)
{
    uint32_t c = ~transcript_crc;
    for (const unsigned char *p=(const unsigned char *)line; *p; ++p) {
        c ^= *p;
        for (unsigned j=0; j<8; ++j) c=(c>>1) ^ (0xedb88320u & (uint32_t)-(int32_t)(c&1u));
    }
    transcript_crc=~c;
    debugf("%s", line);
}

static void init_data(void)
{
    for (unsigned j=0; j<16; ++j) data_words[j]=0x1234u;
    data_cache_hit_writeback_invalidate(data_words, sizeof(data_words));
}

static void take(unsigned ci, unsigned rep, unsigned role, saved_sample *out)
{
    const probe_case *c=&cases[ci];
    uintptr_t fn=(uintptr_t)(role ? c->target : c->control);
    uint32_t size=role ? c->target_size : c->control_size;
    uintptr_t data=c->data_uncached ? uncached((uintptr_t)data_words) : cached((uintptr_t)data_words);
    init_data();
    uint32_t flags=c->data_uncached ? 2u : (role && c->d_cold ? 1u : 0u);
    if (role && c->i_cold) flags |= 4u;
    /* Assembly performs warm call, reset, cache preparation and Count bracket
       without returning to C between preparation and the timed entry. */
    cpu_measure(c->code_uncached ? uncached(fn) : cached(fn), data,
                7u | (flags<<16) | ((size/4u)<<20), &out->raw);
    uint32_t expected=role ? c->target_value : c->control_value;
    bool ok=out->raw.value==expected && (uint32_t)(out->raw.end-out->raw.start)>0u &&
            (uint32_t)(out->raw.end-out->raw.start)<0x40000000u;
    /* Check all data/guards through the data alias, outside Count bracket. */
    volatile uint32_t *p=(volatile uint32_t *)data;
    for (unsigned j=0; j<16; ++j) {
        uint32_t word=(j==0 && role && c->stores) ? 7u : 0x1234u;
        if (p[j]!=word) ok=false;
    }
    out->ci=ci; out->rep=rep; out->role=role; out->status=ok ? 1u : 0u;
}

static void pi_read(uint32_t out[4])
{
    for (unsigned i=0; i<4; ++i) out[i]=V32(0xa4600014u+4u*i);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("numerics_bench_v1", "");
    bool usb=debug_init_usblog();
    bool emulator_log=debug_init_emulog();
    sc64aux_init(NULL);
    wait_ms(3000);
    uint32_t prid;
    __asm__ volatile("mfc0 %0,$15" : "=r"(prid));
    uint32_t pi_boot[4], pi_end[4];
    pi_read(pi_boot);
    VI_CONTROL=0; /* Scanout control only; no VI timing register is changed. */
    unsigned completed=0, errors=0;
    if ((usb || emulator_log) && get_memory_size()==8u*1024u*1024u && VI_CONTROL==0) {
        for (unsigned rep=0; rep<PROBE_REPS; ++rep) {
            unsigned order[PROBE_CASES];
            for (unsigned i=0; i<PROBE_CASES; ++i) order[i]=i;
            uint32_t state=PROBE_SEED ^ (0x9e3779b9u*(rep+1u));
            for (unsigned i=PROBE_CASES-1u; i>0; --i) {
                state=rng(state); unsigned j=state%(i+1u);
                unsigned tmp=order[i]; order[i]=order[j]; order[j]=tmp;
            }
            for (unsigned i=0; i<PROBE_CASES; ++i) {
                unsigned ci=order[i];
                bool null_first=(rng(PROBE_SEED ^ (rep*65537u) ^ ci)&1u)!=0;
                disable_interrupts();
                take(ci, rep, null_first ? 0u : 1u, &samples[completed++]);
                take(ci, rep, null_first ? 1u : 0u, &samples[completed++]);
                enable_interrupts();
            }
        }
    } else ++errors;
    pi_read(pi_end);
    for (unsigned i=0; i<4; ++i) if (pi_boot[i]!=pi_end[i]) ++errors;
    char line[800];
    snprintf(line,sizeof(line),"T64CPU,START,schema=t64_numerics_cpu_v1,build=%s,case_sha=%s,seed=%" PRIu32
             ",reps=%u,cases=%u,prid=%08" PRIx32 ",memory=%u,vi_off=%u,pi=%u:%u:%u:%u,pi_end=%u:%u:%u:%u\n",
             PROBE_BUILD_ID,CASE_SHA,(uint32_t)PROBE_SEED,PROBE_REPS,PROBE_CASES,prid,(unsigned)get_memory_size(),(unsigned)(VI_CONTROL==0u),
             (unsigned)pi_boot[0],(unsigned)pi_boot[1],(unsigned)pi_boot[2],(unsigned)pi_boot[3],
             (unsigned)pi_end[0],(unsigned)pi_end[1],(unsigned)pi_end[2],(unsigned)pi_end[3]);
    emit(line);
    for (unsigned i=0; i<completed; ++i) {
        saved_sample *r=&samples[i]; const probe_case *c=&cases[r->ci];
        if (!r->status) ++errors;
        uintptr_t fn=(uintptr_t)(r->role ? c->target : c->control);
        snprintf(line,sizeof(line),"T64CPU,SAMPLE,seq=%u,rep=%u,case=%u,role=%s,start=%" PRIu32 ",end=%" PRIu32
                 ",ticks=%" PRIu32 ",value=%" PRIu32 ",status=%u,pc=%08" PRIx32 ",data=%08" PRIx32 "\n",
                 i,(unsigned)r->rep,(unsigned)r->ci,r->role ? "case" : "null",r->raw.start,r->raw.end,
                 (uint32_t)(r->raw.end-r->raw.start),r->raw.value,(unsigned)r->status,
                 (uint32_t)(c->code_uncached ? uncached(fn) : cached(fn)),
                 (uint32_t)(c->data_uncached ? uncached((uintptr_t)data_words) : cached((uintptr_t)data_words)));
        emit(line);
    }
    debugf("T64CPU,DONE,samples=%u,errors=%u,crc32=%08" PRIx32 "\n",completed,errors,transcript_crc);
    fflush(stderr);
    for (;;) {
        uint32_t msg=sc64aux_poll();
        if (msg==T64_AUX_REBOOT_ALT || msg==SC64_AUX_REBOOT) sc64aux_reboot();
        wait_ms(5);
    }
}
