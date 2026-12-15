/* Shared oracle core for the PI boundary probe (lane/opencode/tensor64.i15-probe).
 *
 * Address-dependent synthetic fixture: every byte is a function of its ABSOLUTE cart
 * address, so the ROM oracle and the host oracle are independent implementations of
 * the same fixed scheme and any data-path fault -- off-by-one, stale chunk, swapped
 * half, misplaced fixture -- is visible as a witness.
 *
 *   chunk index c = addr // 65536            (address-dependent, NOT a running stream)
 *   word index   w = (addr % 65536) // 4
 *   xorshift32 seeded with 0x9E3779B9 * (c + 1) mod 2^32
 *   word value at w = the (w+1)-th output of that chunk's stream
 *   byte layout = big-endian word bytes
 *
 * cart_base MUST be 128 KiB aligned (the build recipe pins 0x10200000) so every
 * interior 128 KiB PI boundary lands exactly on a chunk boundary.
 *
 * This header is compiled by the host validator (cc) against the fixture generator
 * to prove the two oracles agree; the ROM build uses the same header so the scheme
 * cannot drift between the two sides. Pure integer arithmetic only.
 */
#ifndef T64_PI_PROBE_CORE_H
#define T64_PI_PROBE_CORE_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>

#define PROBE_SEED 0x9E3779B9u
#define PROBE_CHUNK_BYTES 65536u
#define PROBE_CHUNK_WORDS (PROBE_CHUNK_BYTES / 4u)   /* 16384 */
#define PROBE_BOUNDARY (PROBE_CHUNK_BYTES * 2u)        /* 128 KiB PI page */
#ifndef PROBE_PAGES
#define PROBE_PAGES 4u                               /* 512 KiB fixture -> 3 boundaries */
#endif
#define PROBE_FIXTURE_BYTES (PROBE_PAGES * PROBE_BOUNDARY)

/* Far page: a 64 KiB row-disturbance target 1 MiB into the fixture, used by the
 * cold-row-touch arm (a PI DMA read of this far cart row between crossings). */
#define PROBE_FAR_OFF   0x00100000u                 /* 1 MiB */
#define PROBE_FAR_BYTES PROBE_CHUNK_BYTES           /* 64 KiB */
/* The fixture file is contiguous over the whole span (the gap is generated too
 * but never read), so the ROM can DMA any word in [0, PROBE_FIXTURE_SPAN). */
#define PROBE_FIXTURE_SPAN (PROBE_FAR_OFF + PROBE_FAR_BYTES) /* 1114112 bytes */

/* Absolute cartridge address, pinned by layout.py. */
#ifndef PROBE_CART_BASE
#define PROBE_CART_BASE 0x10200000u
#endif

/* xorshift32 next state (same recurrence as gen_payload.py in the repo). */
static inline uint32_t probe_xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= (x << 13);
    x ^= x >> 17;
    x ^= (x << 5);
    *s = x;
    return x;
}

/* Seed for chunk c at absolute cart address space. */
static inline uint32_t probe_chunk_seed(uint32_t c)
{
    return PROBE_SEED * (c + 1u);
}

/* Word value at absolute cart address addr (fixture-relative scheme is absolute).
 * Word w of a chunk is the (w+1)-th mutate output (gen_payload.py convention:
 * mutate first, then append), so this runs the recurrence w+1 times. */
static inline uint32_t probe_word_at_addr(uint32_t addr)
{
    uint32_t c = addr / PROBE_CHUNK_BYTES;
    uint32_t w = (addr % PROBE_CHUNK_BYTES) / 4u;
    uint32_t s = probe_chunk_seed(c);
    for (uint32_t i = 0; i <= w; i++) {
        probe_xorshift32(&s);
    }
    return s;
}

/* Big-endian byte at absolute cart address. */
static inline uint8_t probe_byte_at_addr(uint32_t addr)
{
    uint32_t w = probe_word_at_addr(addr & ~3u);
    return (uint8_t)(w >> (24u - 8u * (addr & 3u)));
}

/* First halfword (bytes A..A+1, the big-endian upper 16 bits) of the word at a
 * word-aligned address. This is the "r1" halfword at a 128 KiB boundary head beat. */
static inline uint16_t probe_halfword_first(uint32_t addr)
{
    return (uint16_t)(probe_word_at_addr(addr & ~3u) >> 16);
}

/* Second halfword (bytes A+2..A+3, the big-endian lower 16 bits) of the word at a
 * word-aligned address. This is the "b1" halfword at the following halfword beat. */
static inline uint16_t probe_halfword_second(uint32_t addr)
{
    return (uint16_t)(probe_word_at_addr(addr & ~3u) & 0xFFFFu);
}

/* The crux boundary comparison: given the 32-bit word actually read at a 128 KiB
 * boundary (word-aligned boundary address), return a bitmask of which halfwords are
 * wrong. bit0 = first halfword (r1) mismatch, bit1 = second halfword (b1) mismatch.
 * The known failure classes land here: stale-first-word / pad-stale sets bit0, a
 * swapped or second-word-empty beat sets bit1, a whole stale chunk sets both.
 * Pure integer arithmetic; the host validator compiles and exercises this exact code. */
static inline uint32_t probe_boundary_halfword_mismatch(uint32_t boundary_addr, uint32_t got_word)
{
    uint16_t exp_r1 = probe_halfword_first(boundary_addr);
    uint16_t exp_b1 = probe_halfword_second(boundary_addr + 2u);
    uint16_t got_r1 = (uint16_t)(got_word >> 16);
    uint16_t got_b1 = (uint16_t)(got_word & 0xFFFFu);
    uint32_t mm = 0u;
    if (got_r1 != exp_r1) mm |= 1u;
    if (got_b1 != exp_b1) mm |= 2u;
    return mm;
}

/* Chunk-cache oracle (the ROM's fast path): regenerate the cached chunk when the chunk
 * index changes; must equal probe_word_at_addr (the reference) at every word-aligned
 * address. The host validator compiles this exact code and cross-checks it against the
 * reference oracle and the fixture byte stream, so the performance path cannot drift. */
static inline uint32_t probe_expected_word_cached(uint32_t cart_addr, uint32_t *cache, int32_t *cache_chunk)
{
    uint32_t c = cart_addr / PROBE_CHUNK_BYTES;
    if ((int32_t)c != *cache_chunk) {
        uint32_t s = probe_chunk_seed(c);
        for (uint32_t i = 0; i < PROBE_CHUNK_WORDS; i++) {
            cache[i] = probe_xorshift32(&s);
        }
        *cache_chunk = (int32_t)c;
    }
    return cache[(cart_addr % PROBE_CHUNK_BYTES) / 4u];
}

/* Number of interior 128 KiB boundaries in the fixture extent. */
static inline uint32_t probe_boundary_count(void)
{
    return PROBE_PAGES - 1u;
}

/* Result of comparing one DMA'd span against the absolute-address oracle.
 * r1/b1 count bad first/second halfwords at the boundary head word (head_word >= 0);
 * within counts every other mismatched word. first_* is a raw first-fault witness.
 * Pure integer arithmetic: the host validator compiles this exact code against
 * synthetic got-arrays for each adversarial fault class (executable negative controls). */
typedef struct {
    uint32_t r1, b1, within;
    int32_t first_bad_word;   /* word index in the span, -1 = none */
    uint32_t first_got, first_exp, first_mm;
} probe_span_result_t;

/* Compare a DMA'd span (got[0..words-1], 32-bit big-endian words) against the oracle at
 * absolute cart addresses start_addr + 4*w. head_word >= 0 marks the boundary head word,
 * which is split into r1 (first halfword) and b1 (second halfword); every other mismatch
 * counts as within. NO repair: got[] is never written back. */
static inline probe_span_result_t probe_compare_span(const uint32_t *got, uint32_t start_addr,
                                                     uint32_t words, int32_t head_word,
                                                     uint32_t *cache, int32_t *cache_chunk)
{
    probe_span_result_t r;
    r.r1 = 0u; r.b1 = 0u; r.within = 0u;
    r.first_bad_word = -1; r.first_got = 0u; r.first_exp = 0u; r.first_mm = 0u;
    for (uint32_t w = 0; w < words; w++) {
        uint32_t addr = start_addr + 4u * w;
        uint32_t exp = probe_expected_word_cached(addr, cache, cache_chunk);
        if (got[w] != exp) {
            uint32_t mm = 0u;
            bool is_head = (head_word >= 0 && w == (uint32_t)head_word);
            if (is_head) {
                mm = probe_boundary_halfword_mismatch(addr, got[w]);
                r.r1 += (mm & 1u) ? 1u : 0u;
                r.b1 += (mm & 2u) ? 1u : 0u;
            } else {
                r.within++;
            }
            if (r.first_bad_word < 0) {
                r.first_bad_word = (int32_t)w;
                r.first_got = got[w];
                r.first_exp = exp;
                r.first_mm = mm;
            }
        }
    }
    return r;
}

static inline bool probe_cart_base_ok(uint32_t cart_base)
{
    return (cart_base % PROBE_BOUNDARY) == 0u;
}
#endif
