/* HOST-built RSP opcode conformance probe.
 * Measures VMULQ, VMACQ, VRNDP, VRNDN, and neighboring reserved VU codes
 * against NOP null controls, capturing vd, ACC_H/M/L, VCO/VCC/VCE, and Count ticks.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "cases_gen.h"
#include "../common/t64_status.h"

#ifndef PROBE_BUILD_ID
#define PROBE_BUILD_ID "unbuilt"
#endif
#define ROM_ID "t64_rsp_opcode_probe_v1"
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
    uint32_t vd[4], acc_h[4], acc_m[4], acc_l[4];
    uint16_t vco, vcc, vce;
} row_t;

static row_t rows[PROBE_REPS][PROBE_CASES][2];
static uint32_t stream_crc;
static unsigned completed_pairs;
static bool failed;

static const uint16_t special_vecs[8][8] = {
    {0x4000u, 0xC000u, 0x7FFFu, 0x8000u, 0x0001u, 0xFFFFu, 0x1234u, 0xEDCCu},
    {0x7FFFu, 0x8000u, 0x0002u, 0xFFFFu, 0x5555u, 0xAAAAu, 0x0100u, 0xFF00u},
    {0x8001u, 0x0003u, 0xFFFEu, 0x4000u, 0xC001u, 0x0010u, 0xFFF0u, 0x0000u},
    {0x0001u, 0x0002u, 0x0004u, 0x0008u, 0x0010u, 0x0020u, 0x0040u, 0x0080u},
    {0x0010u, 0x0020u, 0x0030u, 0x0040u, 0x0050u, 0x0060u, 0x0070u, 0x0080u},
    {0x0101u, 0x0202u, 0x0303u, 0x0404u, 0x0505u, 0x0606u, 0x0707u, 0x0808u},
    {0xFFE0u, 0xFFD0u, 0xFFC0u, 0xFFB0u, 0xFFA0u, 0xFF90u, 0xFF80u, 0xFF70u},
    {0x8000u, 0x4000u, 0x2000u, 0x1000u, 0x0800u, 0x0400u, 0x0200u, 0x0100u},
};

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
    uint32_t state = PROBE_SEED;
    for (unsigned i = 0; i < sizeof(input); ++i) {
        state = step32(state);
        input[i] = state & 255u;
    }
    for (unsigned r = 0; r < 32; ++r) {
        for (unsigned lane = 0; lane < 8; ++lane) {
            uint16_t value;
            if (r == 31) {
                value = 0;
            } else if (r >= 16 && r <= 23) {
                value = special_vecs[r - 16][lane];
            } else {
                int s = (int)((r * 37u + lane * 101u + PROBE_SEED) % 1009u) - 504;
                value = (uint16_t)s;
            }
            input[16 * r + 2 * lane] = (uint8_t)(value >> 8);
            input[16 * r + 2 * lane + 1] = (uint8_t)(value & 255u);
        }
    }
}

static uint32_t input_word(unsigned i)
{
    return (uint32_t)input[4 * i] << 24 | (uint32_t)input[4 * i + 1] << 16 |
           (uint32_t)input[4 * i + 2] << 8 | input[4 * i + 3];
}

static uint32_t hash_dmem(void)
{
    uint32_t h = 2166136261u;
    for (unsigned i = 0; i < 1024; ++i) {
        uint32_t word = LOCAL_DATA[i];
        for (int shift = 24; shift >= 0; shift -= 8) {
            h ^= (word >> shift) & 255u;
            h *= 16777619u;
        }
    }
    return h;
}

static void read_vec_words(unsigned byte_offset, uint32_t out[4])
{
    unsigned base = byte_offset / 4u;
    for (unsigned i = 0; i < 4; ++i) {
        out[i] = LOCAL_DATA[base + i];
    }
}

static bool measure(unsigned id, unsigned role, row_t *row)
{
    const probe_case_t *c = &probe_cases[id];
    memset(row, 0, sizeof(*row));
    if (STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)) return false;
    STATUS = SETUP_STATUS;
    barrier();
    if (!(STATUS & SP_STATUS_HALTED)) return false;
    for (unsigned i = 0; i < 1024; ++i) {
        LOCAL_CODE[i] = c->image[role][i];
        LOCAL_DATA[i] = input_word(i);
    }
    barrier();
    row->load_ok = 1;
    for (unsigned i = 0; i < 1024; ++i) {
        if (LOCAL_CODE[i] != c->image[role][i] || LOCAL_DATA[i] != input_word(i))
            row->load_ok = 0;
    }
    PC = 0;
    barrier();
    if (!row->load_ok) return false;

    disable_interrupts();
    row->start = count_read();
    STATUS = SP_WSTATUS_CLEAR_HALT;
    barrier();
    while (!((row->status = STATUS) & SP_STATUS_HALTED)) {
        if ((uint32_t)(count_read() - row->start) > SAMPLE_TIMEOUT) {
            row->timeout = 1;
            break;
        }
    }
    row->end = count_read();
    row->ticks = row->end - row->start;
    enable_interrupts();

    if (row->timeout) {
        STATUS = SP_WSTATUS_SET_HALT;
        barrier();
        return false;
    }
    barrier();
    row->pc = PC & 0xFFCu;
    row->hash = hash_dmem();
    row->complete = (LOCAL_DATA[0xA8Cu / 4] == 0x4F50u);
    read_vec_words(0x800u + 16u * c->vd_reg, row->vd);
    read_vec_words(0xAC0u, row->acc_h);
    read_vec_words(0xAD0u, row->acc_m);
    read_vec_words(0xAE0u, row->acc_l);
    row->vco = (uint16_t)(LOCAL_DATA[0xA80u / 4] & 0xFFFFu);
    row->vcc = (uint16_t)(LOCAL_DATA[0xA84u / 4] & 0xFFFFu);
    row->vce = (uint16_t)(LOCAL_DATA[0xA88u / 4] & 0xFFFFu);

    bool ok = row->ticks > 0 && row->ticks <= SAMPLE_TIMEOUT && row->complete &&
              (row->status & (SP_STATUS_HALTED | SP_STATUS_BROKE)) ==
                  (SP_STATUS_HALTED | SP_STATUS_BROKE);
    if (role == 1 || c->oracle_known) {
        ok = ok && (row->hash == c->hash[role]);
    }
    return ok;
}

static void emit(bool checksum, const char *line)
{
    debugf("%s\n", line);
    if (!checksum) return;
    uint32_t crc = ~stream_crc;
    const unsigned char *p = (const unsigned char *)line;
    for (;;) {
        unsigned char b = *p ? *p++ : '\n';
        crc ^= b;
        for (unsigned i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
        if (b == '\n') break;
    }
    stream_crc = ~crc;
}

static void fmt_vec(char dst[33], const uint32_t w[4])
{
    snprintf(dst, 33, "%08" PRIx32 "%08" PRIx32 "%08" PRIx32 "%08" PRIx32,
             w[0], w[1], w[2], w[3]);
}

static void emit_rows(void)
{
    char line[1024];
    char vd_hex[33], ah_hex[33], am_hex[33], al_hex[33];
    unsigned seq = 0;
    for (unsigned rep = 0; rep < PROBE_REPS; ++rep) {
        for (unsigned slot = 0; slot < PROBE_CASES; ++slot) {
            if (rep * PROBE_CASES + slot >= completed_pairs) return;
            unsigned id = probe_order[rep][slot];
            for (unsigned order = 0; order < 2; ++order) {
                unsigned role = probe_null_first[rep][id] ? 1u - order : order;
                const row_t *r = &rows[rep][slot][order];
                const probe_case_t *c = &probe_cases[id];
                fmt_vec(vd_hex, r->vd);
                fmt_vec(ah_hex, r->acc_h);
                fmt_vec(am_hex, r->acc_m);
                fmt_vec(al_hex, r->acc_l);
                snprintf(line, sizeof(line),
                         "T64RSPOP,SAMPLE,seq=%u,rep=%u,slot=%u,case=%u,name=%s,"
                         "role=%s,order=%u,retired=%u,start=%" PRIu32 ",end=%" PRIu32 ",ticks=%" PRIu32
                         ",hash=%08" PRIx32 ",expected=%08" PRIx32
                         ",vd=%s,acc_h=%s,acc_m=%s,acc_l=%s,vco=%04x,vcc=%04x,vce=%04x"
                         ",sp_status=%08" PRIx32 ",pc=%03" PRIx32
                         ",load_ok=%" PRIu32 ",complete=%" PRIu32 ",timeout=%" PRIu32,
                         seq++, rep, slot, id, c->name, role ? "null" : "case", order, c->retired,
                         r->start, r->end, r->ticks, r->hash, c->hash[role],
                         vd_hex, ah_hex, am_hex, al_hex, r->vco, r->vcc, r->vce,
                         r->status, r->pc, r->load_ok, r->complete, r->timeout);
                emit(true, line);
            }
        }
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rsp_opcode_probe", "");
    bool usb = debug_init_usblog();
    debug_init_emulog();
    VI_CONTROL = 0;
    init_input();
    char line[1024];
    emit(true, "T64RSPOP,START,rom=" ROM_ID);
    snprintf(line, sizeof(line),
             "T64RSPOP,META,schema=t64_rsp_opcode_capture_v1,build_id=%s,"
             "manifest=%s,seed=%08x,cases=%u,reps=%u,usb=%u,vi_control=%08" PRIx32
             ",clock=CP0_Count,interval=start_to_halt,source=UNBOUND",
             PROBE_BUILD_ID, PROBE_MANIFEST_SHA, PROBE_SEED, PROBE_CASES, PROBE_REPS,
             (unsigned)usb, VI_CONTROL);
    emit(true, line);
    for (unsigned rep = 0; rep < PROBE_REPS && !failed; ++rep) {
        for (unsigned slot = 0; slot < PROBE_CASES && !failed; ++slot) {
            unsigned id = probe_order[rep][slot];
            for (unsigned order = 0; order < 2; ++order) {
                unsigned role = probe_null_first[rep][id] ? 1u - order : order;
                if (!measure(id, role, &rows[rep][slot][order])) {
                    failed = true;
                    break;
                }
            }
            ++completed_pairs;
        }
    }
    emit_rows();
    snprintf(line, sizeof(line), "T64RSPOP,DONE,status=%s,pairs=%u,rows=%u,crc32=%08" PRIx32,
             failed ? "failed" : "passed", completed_pairs, 2 * completed_pairs, stream_crc);
    emit(false, line);
    for (;;) { __asm__ volatile("nop"); }
}
