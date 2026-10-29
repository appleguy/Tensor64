/* HOST/guest shared wire contract. All words are big endian on cartridge. */
#ifndef T64_Q6_INTEGRATED_CONTRACT_H
#define T64_Q6_INTEGRATED_CONTRACT_H
#include "q6_contract.h"
enum {
    QI_MAGIC = 0x51364931, QI_VERSION = 1, QI_REPS = 8,
    QI_BANKS = 16, QI_CONDITIONS = 5, QI_MAX_CASES = 672,
    QI_WEIGHT_CART = 0x10100000, QI_CAPTURE_CART = 0x10200000,
    QI_CAPTURE_CAPACITY = 0x100000, QI_ROM_BYTES = 0x400000,
    QI_STATE_WORDS = 45, QI_SEED = 0x51683219,
    QI_NULL = 0, QI_SERIAL = 1, QI_PI = 2, QI_RESIDENT = 3, QI_OVERLAP = 4,
};
typedef struct {
    uint32_t pi_issue, pi_submitted, pi_done, rsp_issue, rsp_submitted, rsp_done;
    uint32_t output_hash, weight_hash, errors, pi_polls, pi_status, guards_ok;
} qi_block;
typedef struct {
    uint32_t seq, phase, rep, fixture, m, q, command, condition;
    uint32_t role, launch, start, end, prep_start, prep_end, validate_start, validate_end;
    uint32_t pi_requests, pi_bytes, sp_reads, sp_writes, sp_bytes, commands, errors, checksum;
    qi_block blocks[QI_BANKS];
} qi_case;
typedef struct {
    uint32_t magic, version, bytes, cases, complete, token_hi, token_lo, checksum;
    uint32_t seed, reps, case_bytes, state_words, boot_count, end_count, failure, reserved;
    uint32_t boot[QI_STATE_WORDS], end[QI_STATE_WORDS];
    uint32_t addresses[8];
    uint8_t build_id[64];
    qi_case rows[QI_MAX_CASES];
} qi_capture;
_Static_assert(sizeof(qi_capture) < QI_CAPTURE_CAPACITY, "capture capacity");
static inline uint32_t qi_hash(const void *data, size_t n) {
    const uint8_t *p = data; uint32_t h = 2166136261u;
    for (size_t i=0;i<n;i++) h=(h^p[i])*16777619u;
    return h;
}
/* Bank zero is byte-identical to the proven fixture. Other banks are unique,
 * so stale-buffer reuse cannot silently pass a stream's output checks. */
static inline void qi_fixture(unsigned fixture, unsigned bank, uint8_t *codes,
                              uint8_t *scales, int16_t act[8][512], int32_t sums[8][8]) {
    t64mp_build_fixture(fixture,codes,scales,act,sums);
    if (!bank) return;
    for(unsigned r=0;r<32;r++) for(unsigned c=0;c<512;c++) {
        unsigned w=(unsigned)(t64mp_load_code(codes,r,c)+8);
        t64mp_store_code(codes,r,c,(w+bank*(1u+(r%3u)))&15u);
    }
    /* Nonuniform scale indexing, with the extremal fixture kept int32 safe. */
    for(unsigned g=0;g<8;g++) for(unsigned r=0;r<4;r++) {
        unsigned s=t64mp_fixture_scale(fixture);
        if(s>1) s-=((g*17u+r*31u+bank*7u)%(s/2u));
        t64mp_be16(scales+(g*4+r)*2,(uint16_t)s);
    }
}
#endif
