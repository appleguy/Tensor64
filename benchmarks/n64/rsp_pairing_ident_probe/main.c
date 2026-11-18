/* HOST-built RSP identification instrument. Raw runtime source is UNBOUND.
 * No RDRAM/RI/PI timing access, no SP DMA, no cartridge/AUX recovery protocol.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "cases_gen.h"
#include "../common/t64_status.h"

#ifndef PAIR_BUILD_ID
#define PAIR_BUILD_ID "unbuilt"
#endif
#define ROM_ID "t64_rsp_pairing_ident_v1"
#define MMIO(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define STATUS MMIO(0xA4040010u)
#define PC MMIO(0xA4080000u)
#define VI_CONTROL MMIO(0xA4400000u)
#define LOCAL_DATA ((volatile uint32_t *)(uintptr_t)0xA4000000u)
#define LOCAL_CODE ((volatile uint32_t *)(uintptr_t)0xA4001000u)
#define SAMPLE_TIMEOUT 10000000u
#define SETUP_STATUS (SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_BROKE | \
                      SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP | \
                      SP_WSTATUS_CLEAR_INTR_BREAK)

void t64_crash_recovery_install(void);
static uint8_t input[4096] __attribute__((aligned(16)));
typedef struct {
    uint32_t start, end, ticks, hash, status, pc, load_ok, complete, timeout;
} row_t;
static row_t rows[PAIR_REPS][PAIR_CASES][2];
static uint32_t stream_crc;
static unsigned completed_pairs;
static bool failed;

static inline void barrier(void) { __asm__ volatile("sync" ::: "memory"); }
static inline uint32_t count_read(void)
{
    __asm__ volatile("" ::: "memory");
    uint32_t value = C0_COUNT();
    __asm__ volatile("" ::: "memory");
    return value;
}

static uint32_t step32(uint32_t s)
{
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static void init_input(void)
{
    uint32_t state = PAIR_SEED;
    for (unsigned i=0; i<sizeof(input); ++i) {
        state = step32(state); input[i] = state & 255u;
    }
    for (unsigned r=0; r<32; ++r) {
        for (unsigned lane=0; lane<8; ++lane) {
            int value = r==31 ? 0 : (int)((r*37u+lane*101u+PAIR_SEED)%1009u)-504;
            input[16*r+2*lane] = (uint16_t)value >> 8;
            input[16*r+2*lane+1] = (uint16_t)value & 255u;
        }
    }
}

static uint32_t input_word(unsigned i)
{
    return (uint32_t)input[4*i] << 24 | (uint32_t)input[4*i+1] << 16 |
           (uint32_t)input[4*i+2] << 8 | input[4*i+3];
}

static uint32_t hash_dmem(void)
{
    uint32_t h=2166136261u;
    for (unsigned i=0; i<1024; ++i) {
        uint32_t word=LOCAL_DATA[i];
        for (int shift=24; shift>=0; shift-=8) {
            h ^= (word >> shift) & 255u;
            h *= 16777619u;
        }
    }
    return h;
}

static bool measure(unsigned id, unsigned role, row_t *row)
{
    const pair_case_t *c=&pair_cases[id];
    memset(row,0,sizeof(*row));
    if (STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)) return false;
    STATUS=SETUP_STATUS;
    barrier();
    if (!(STATUS & SP_STATUS_HALTED)) return false;
    for (unsigned i=0; i<1024; ++i) {
        LOCAL_CODE[i]=c->image[role][i];
        LOCAL_DATA[i]=input_word(i);
    }
    barrier();
    row->load_ok=1;
    for (unsigned i=0; i<1024; ++i) {
        if (LOCAL_CODE[i]!=c->image[role][i] || LOCAL_DATA[i]!=input_word(i))
            row->load_ok=0;
    }
    PC=0;
    barrier();
    if (!row->load_ok) return false;

    disable_interrupts();
    row->start=count_read();
    STATUS=SP_WSTATUS_CLEAR_HALT;
    barrier();
    while (!((row->status=STATUS) & SP_STATUS_HALTED)) {
        if ((uint32_t)(count_read()-row->start)>SAMPLE_TIMEOUT) {
            row->timeout=1;
            break;
        }
    }
    row->end=count_read();
    row->ticks=row->end-row->start;
    enable_interrupts();

    if (row->timeout) {
        STATUS=SP_WSTATUS_SET_HALT;
        barrier();
        return false; /* Stop the entire experiment; do not read live DMEM. */
    }
    barrier();
    row->pc=PC & 0xFFCu;
    row->hash=hash_dmem();
    row->complete=(LOCAL_DATA[0xA8Cu/4]==0x5041u);
    return row->ticks>0 && row->ticks<=SAMPLE_TIMEOUT && row->complete &&
           (row->status & (SP_STATUS_HALTED | SP_STATUS_BROKE)) ==
               (SP_STATUS_HALTED | SP_STATUS_BROKE) && row->hash==c->hash[role];
}

static void emit(bool checksum, const char *line)
{
    debugf("%s\n",line);
    if (!checksum) return;
    /* Same incremental IEEE CRC32 as Python zlib.crc32, including newline. */
    uint32_t crc=~stream_crc;
    const unsigned char *p=(const unsigned char *)line;
    for (;;) {
        unsigned char b=*p ? *p++ : '\n';
        crc ^= b;
        for (unsigned i=0; i<8; ++i)
            crc=(crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
        if (b=='\n') break;
    }
    stream_crc=~crc;
}

static void emit_rows(void)
{
    char line[700];
    unsigned seq=0;
    for (unsigned rep=0; rep<PAIR_REPS; ++rep) {
        for (unsigned slot=0; slot<PAIR_CASES; ++slot) {
            if (rep*PAIR_CASES+slot>=completed_pairs) return;
            unsigned id=pair_order[rep][slot];
            for (unsigned order=0; order<2; ++order) {
                unsigned role=pair_null_first[rep][id] ? 1u-order : order;
                const row_t *r=&rows[rep][slot][order];
                const pair_case_t *c=&pair_cases[id];
                snprintf(line,sizeof(line),"T64RSPPAIR,SAMPLE,seq=%u,rep=%u,slot=%u,case=%u,name=%s,"
                         "role=%s,order=%u,retired=%u,start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32
                         ",hash=%08" PRIx32 ",expected=%08" PRIx32 ",sp_status=%08" PRIx32
                         ",pc=%03" PRIx32 ",load_ok=%" PRIu32 ",complete=%" PRIu32 ",timeout=%" PRIu32,
                         seq++,rep,slot,id,c->name,role ? "null":"case",order,c->retired,
                         r->start,r->end,r->ticks,r->hash,c->hash[role],r->status,r->pc,
                         r->load_ok,r->complete,r->timeout);
                emit(true,line);
            }
        }
    }
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable statement; local no-timing-write implementation. */
    t64_status_init("rsp_pairing_ident_probe", "");
    bool usb=debug_init_usblog();
    debug_init_emulog();
    VI_CONTROL=0; /* Disable scanout only; no VI refresh/sync or memory timing changes. */
    init_input();
    char line[700];
    emit(true,"T64RSPPAIR,START,rom=" ROM_ID);
    snprintf(line,sizeof(line),"T64RSPPAIR,META,schema=t64_rsp_pairing_capture_v1,build_id=%s,"
             "manifest=%s,seed=%08x,cases=%u,reps=%u,usb=%u,vi_control=%08" PRIx32
             ",clock=CP0_Count,interval=start_to_halt,source=UNBOUND",
             PAIR_BUILD_ID,PAIR_MANIFEST_SHA,PAIR_SEED,PAIR_CASES,PAIR_REPS,(unsigned)usb,VI_CONTROL);
    emit(true,line);
    /* No logging, AUX, allocation, cache/DMA API or video work throughout
     * collection. Each pair is contiguous, and every output is checked outside
     * its Count bracket. All rows are buffered until collection finishes. */
    for (unsigned rep=0; rep<PAIR_REPS && !failed; ++rep) {
        for (unsigned slot=0; slot<PAIR_CASES && !failed; ++slot) {
            unsigned id=pair_order[rep][slot];
            for (unsigned order=0; order<2; ++order) {
                unsigned role=pair_null_first[rep][id] ? 1u-order : order;
                if (!measure(id,role,&rows[rep][slot][order])) { failed=true; break; }
            }
            ++completed_pairs;
        }
    }
    emit_rows();
    snprintf(line,sizeof(line),"T64RSPPAIR,DONE,status=%s,pairs=%u,rows=%u,crc32=%08" PRIx32,
             failed ? "failed":"passed",completed_pairs,2*completed_pairs,stream_crc);
    emit(false,line);
    for (;;) { __asm__ volatile("nop"); }
}
