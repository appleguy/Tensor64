/* RSP W8 GEMV variant execution test — Ares only (no console, no SC64, no GPU).
 *
 * Runs one of three libdragon RSPQ overlays and compares every output word against an
 * int64 C reference, exactly as benchmarks/n64/falcon_decoder.c does for the production
 * W8 kernel (T64BENCH,W8RSP_SELFTEST). Cases cover random data plus the int8/int16
 * extremes, so a wrong LPV widening, a wrong accumulator order or a truncated partial
 * shows up as `bad > 0`.
 *
 * Control: out[r]        = int32(256 * sum_{k<32}  a[k]  * w[r*32+k])
 * 16x64  : out[r]        = int32(256 * sum_{k<64}  a[k]  * w[r*64+k])
 * 8x128  : out[r*2+g]    = int32(256 * sum_{k<64}  a[k]  * w[r*128+g*64+k])
 * (int32 wrap of the 64-bit dot, as gemv_w8.h documents for the production kernel)
 */
#include <libdragon.h>
#include <rspq.h>
#include <stdint.h>

#if defined(VARIANT_CONTROL)
#define TAG "W8RSP_ARES_CONTROL"
DEFINE_RSP_UCODE(rsp_gemv_w8);
#define UCODE (&rsp_gemv_w8)
enum { COLS = 32, OUT_PER_ROW = 1, GROUP_COLS = 32, ROW_ALIGN = 32 };
#elif defined(VARIANT_W8X64)
#define TAG "W8RSP_ARES_16X64"
DEFINE_RSP_UCODE(rsp_gemv_w8_16x64);
#define UCODE (&rsp_gemv_w8_16x64)
enum { COLS = 64, OUT_PER_ROW = 1, GROUP_COLS = 64, ROW_ALIGN = 16 };
#elif defined(VARIANT_FOLDFIX)
/* HEAD fold with lane-doubling qualifiers (+1, +2, +4 lanes) instead of .q1/.h2/.e4. */
#define TAG "W8RSP_ARES_FOLDFIX"
DEFINE_RSP_UCODE(rsp_gemv_w8_foldfix);
#define UCODE (&rsp_gemv_w8_foldfix)
enum { COLS = 32, OUT_PER_ROW = 1, GROUP_COLS = 32, ROW_ALIGN = 32 };
#elif defined(VARIANT_CTRLSCALAR)
/* Same 32-column contract as CONTROL, but with the pre-ed317b5ff scalar fold
 * (mfc2 per lane + addu). Isolates the vector-fold change from the MAC/VSAR path. */
#define TAG "W8RSP_ARES_CTRLSCALAR"
DEFINE_RSP_UCODE(rsp_gemv_w8_scalar);
#define UCODE (&rsp_gemv_w8_scalar)
enum { COLS = 32, OUT_PER_ROW = 1, GROUP_COLS = 32, ROW_ALIGN = 32 };
#elif defined(VARIANT_W8X128)
#define TAG "W8RSP_ARES_8X128"
DEFINE_RSP_UCODE(rsp_gemv_w8_8x128);
#define UCODE (&rsp_gemv_w8_8x128)
enum { COLS = 128, OUT_PER_ROW = 2, GROUP_COLS = 64, ROW_ALIGN = 8 };
#else
#error "define VARIANT_CONTROL, VARIANT_W8X64 or VARIANT_W8X128"
#endif

enum { ROWS = 128, CASES = 6 };

static uint32_t cmd_id;

static int32_t ref_word(const int16_t *a, const uint8_t *w, uint32_t r, uint32_t g)
{
    int64_t dot = 0;
    for (uint32_t k = 0; k < GROUP_COLS; ++k)
        dot += (int64_t)a[g * GROUP_COLS + k] * (int8_t)w[(size_t)r * COLS + g * GROUP_COLS + k];
    return (int32_t)(uint32_t)((uint64_t)dot * 256u);
}

int main(void)
{
    debug_init_isviewer();
    debug_init_usblog();

    rspq_init();
    cmd_id = rspq_overlay_register(UCODE);

    const uint32_t out_words = ROWS * OUT_PER_ROW;
    uint8_t *w = malloc_uncached((size_t)ROWS * COLS);
    int16_t *a = malloc_uncached(COLS * sizeof(int16_t));
    int32_t *o = malloc_uncached(out_words * sizeof(int32_t));
    if (!w || !a || !o) {
        debugf("T64BENCH,%s,alloc_failed,w=%p,a=%p,o=%p\n", TAG, (void *)w, (void *)a, (void *)o);
        while (1) { }
    }

    debugf("T64BENCH,%s,variant=%s,rows=%d,cols=%d,group_cols=%d,out_per_row=%d,cases=%d,ucode=%s\n",
           TAG, TAG + 11, (int)ROWS, (int)COLS, (int)GROUP_COLS, (int)OUT_PER_ROW, (int)CASES,
           UCODE->name);

    /* Address sanity: the RSP gets 24-bit physical words; both must be 8-byte aligned
     * and inside RDRAM, otherwise every case would read the wrong memory. */
    debugf("T64BENCH,%s_ADDR,w=%08x,a=%08x,o=%08x,align_w=%u,align_a=%u,align_o=%u\n",
           TAG, (unsigned)(PhysicalAddr(w) & 0xFFFFFF), (unsigned)(PhysicalAddr(a) & 0xFFFFFF),
           (unsigned)(PhysicalAddr(o) & 0xFFFFFF),
           (unsigned)(PhysicalAddr(w) & 7u), (unsigned)(PhysicalAddr(a) & 7u),
           (unsigned)(PhysicalAddr(o) & 7u));

    uint32_t seed = 12345u, bad = 0;
    /* Zero weights first: if the kernel reads the buffer it was given, every output word
     * must be exactly 0 and nothing can hide behind the previous case. */
    static const uint8_t order[CASES] = { 4, 0, 1, 2, 3, 5 };
    for (uint32_t ci = 0; ci < CASES; ++ci) {
        const uint32_t c = order[ci];
        for (uint32_t i = 0; i < (uint32_t)ROWS * COLS; ++i) {
            seed = seed * 1664525u + 1013904223u;
            w[i] = c == 0 ? (uint8_t)(seed >> 24)
                 : c == 1 ? 0x80u
                 : c == 2 ? 0x7Fu
                 : c == 3 ? ((i & 1u) ? 0x80u : 0x7Fu)
                 : c == 4 ? 0u
                          : (uint8_t)(seed >> 20);
        }
        for (uint32_t i = 0; i < COLS; ++i) {
            seed = seed * 1664525u + 1013904223u;
            a[i] = c == 0 ? (int16_t)(seed >> 16)
                 : (c == 1 || c == 2) ? (int16_t)-32768
                 : c == 3 ? (int16_t)((i & 1u) ? 32767 : -32768)
                 : c == 4 ? 1234
                          : (int16_t)(seed >> 18);
        }
        data_cache_hit_writeback_invalidate(w, (size_t)ROWS * COLS);
        data_cache_hit_writeback_invalidate(a, COLS * sizeof(int16_t));
        memset(o, 0xA5, out_words * sizeof(int32_t));
        data_cache_hit_writeback_invalidate(o, out_words * sizeof(int32_t));

        rspq_write(cmd_id, 0,
                   (uint32_t)(PhysicalAddr(w) & 0xFFFFFF),
                   (uint32_t)(PhysicalAddr(a) & 0xFFFFFF),
                   (uint32_t)(PhysicalAddr(o) & 0xFFFFFF),
                   (uint32_t)ROWS);
        rspq_wait();
        data_cache_hit_invalidate(o, out_words * sizeof(int32_t));

        uint32_t case_bad = 0;
        for (uint32_t r = 0; r < ROWS; ++r) {
            for (uint32_t g = 0; g < OUT_PER_ROW; ++g) {
                int32_t want = ref_word(a, w, r, g);
                int32_t got = o[r * OUT_PER_ROW + g];
                if (got != want) {
                    if (case_bad < 3)
                        debugf("T64BENCH,%s_BAD,case=%u,row=%u,group=%u,got=%d,want=%d\n",
                               TAG, (unsigned)c, (unsigned)r, (unsigned)g, (int)got, (int)want);
                    ++case_bad;
                    ++bad;
                }
            }
        }
        debugf("T64BENCH,%s_CASE,case=%u,bad=%u\n", TAG, (unsigned)c, (unsigned)bad);
    }

    /* One extra pass keyed on a single distinct weight so a stuck/zero output cannot pass. */
    for (uint32_t i = 0; i < (uint32_t)ROWS * COLS; ++i) w[i] = (uint8_t)(i & 0x3Fu);
    for (uint32_t i = 0; i < COLS; ++i) a[i] = (int16_t)(1 + (int)(i % 7));
    data_cache_hit_writeback_invalidate(w, (size_t)ROWS * COLS);
    data_cache_hit_writeback_invalidate(a, COLS * sizeof(int16_t));
    memset(o, 0, out_words * sizeof(int32_t));
    data_cache_hit_writeback_invalidate(o, out_words * sizeof(int32_t));
    rspq_write(cmd_id, 0,
               (uint32_t)(PhysicalAddr(w) & 0xFFFFFF),
               (uint32_t)(PhysicalAddr(a) & 0xFFFFFF),
               (uint32_t)(PhysicalAddr(o) & 0xFFFFFF),
               (uint32_t)ROWS);
    rspq_wait();
    data_cache_hit_invalidate(o, out_words * sizeof(int32_t));
    uint32_t ramp_bad = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t g = 0; g < OUT_PER_ROW; ++g) {
            if (o[r * OUT_PER_ROW + g] != ref_word(a, w, r, g)) ++ramp_bad;
        }
    }

    /* Repeat probe: identical zero-weight inputs, five back-to-back invocations. If the
     * first is exact and the rest are not, the failure is per-invocation state, not data. */
    for (uint32_t i = 0; i < (uint32_t)ROWS * COLS; ++i) w[i] = 0u;
    for (uint32_t i = 0; i < COLS; ++i) a[i] = 1234;
    data_cache_hit_writeback_invalidate(w, (size_t)ROWS * COLS);
    data_cache_hit_writeback_invalidate(a, COLS * sizeof(int16_t));
    for (uint32_t rep = 0; rep < 5; ++rep) {
        memset(o, 0xA5, out_words * sizeof(int32_t));
        data_cache_hit_writeback_invalidate(o, out_words * sizeof(int32_t));
        rspq_write(cmd_id, 0,
                   (uint32_t)(PhysicalAddr(w) & 0xFFFFFF),
                   (uint32_t)(PhysicalAddr(a) & 0xFFFFFF),
                   (uint32_t)(PhysicalAddr(o) & 0xFFFFFF),
                   (uint32_t)ROWS);
        rspq_wait();
        data_cache_hit_invalidate(o, out_words * sizeof(int32_t));
        uint32_t rep_bad = 0;
        for (uint32_t r = 0; r < ROWS; ++r)
            for (uint32_t g = 0; g < OUT_PER_ROW; ++g)
                if (o[r * OUT_PER_ROW + g] != ref_word(a, w, r, g)) ++rep_bad;
        debugf("T64BENCH,%s_REPEAT,rep=%u,bad=%u\n", TAG, (unsigned)rep, (unsigned)rep_bad);
    }

    /* Chunk probe: same random data at 1, 2, 3 and 4 chunks of rows. Separates an
     * arithmetic bug (bad grows with rows) from a pipelining/DMA-out bug (only
     * multi-chunk runs are bad) and from unwritten output (0xA5A5A5A5). */
    for (uint32_t i = 0; i < (uint32_t)ROWS * COLS; ++i) {
        seed = seed * 1664525u + 1013904223u;
        w[i] = (uint8_t)(seed >> 24);
    }
    for (uint32_t i = 0; i < COLS; ++i) {
        seed = seed * 1664525u + 1013904223u;
        a[i] = (int16_t)(seed >> 16);
    }
    data_cache_hit_writeback_invalidate(w, (size_t)ROWS * COLS);
    data_cache_hit_writeback_invalidate(a, COLS * sizeof(int16_t));
    for (uint32_t rows = ROW_ALIGN; rows <= ROWS; rows += ROW_ALIGN) {
        memset(o, 0xA5, out_words * sizeof(int32_t));
        data_cache_hit_writeback_invalidate(o, out_words * sizeof(int32_t));
        rspq_write(cmd_id, 0,
                   (uint32_t)(PhysicalAddr(w) & 0xFFFFFF),
                   (uint32_t)(PhysicalAddr(a) & 0xFFFFFF),
                   (uint32_t)(PhysicalAddr(o) & 0xFFFFFF),
                   rows);
        rspq_wait();
        data_cache_hit_invalidate(o, out_words * sizeof(int32_t));
        uint32_t chunk_bad = 0, chunk_stale = 0, first_bad_row = 0xFFFFFFFFu;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t g = 0; g < OUT_PER_ROW; ++g) {
                int32_t got = o[r * OUT_PER_ROW + g];
                if (got != ref_word(a, w, r, g)) {
                    if (chunk_bad == 0) first_bad_row = r;
                    ++chunk_bad;
                    if (got == (int32_t)0xA5A5A5A5) ++chunk_stale;
                }
            }
        }
        debugf("T64BENCH,%s_CHUNK,rows=%u,bad=%u,stale=%u,first_bad_row=%d\n",
               TAG, (unsigned)rows, (unsigned)chunk_bad, (unsigned)chunk_stale,
               (int)first_bad_row);
    }

    debugf("T64BENCH,%s,rows=%d,cols=%d,cases=%d,bad=%u,ramp_bad=%u,verdict=%s\n",
           TAG, (int)ROWS, (int)COLS, (int)CASES, (unsigned)bad, (unsigned)ramp_bad,
           (bad == 0 && ramp_bad == 0) ? "PASS" : "FAIL");
    debugf("T64BENCH,%s_DONE\n", TAG);

    while (1) { }
    return 0;
}
