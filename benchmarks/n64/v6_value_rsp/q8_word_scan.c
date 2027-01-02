#include "q8_word_scan.h"

#include <libdragon.h>
#include "tinybrain.h"
#include "inputs.h"
#ifdef TB_MODEL_RSP_Q8_PIECES
#include "q8_plain_rsp.h"
#ifdef TB_Q8_PIPELINE
#include "../tinybrain/sd_reader.h"
#endif
#endif

enum {
    SCAN_ROWS = 128, SCAN_STRIDE = TB_D / 32 * 34, SECTOR_BYTES = 512,
    LUT = 0xd80, COMMAND = 0xf80, STATUS = 0xf9c, TOP = 0xfa0, REPLAY_COUNT = 0xfb8
};
_Static_assert(TB_D == TB_WORD_SCAN_COLS && TB_VOCAB == TB_WORD_SCAN_ROWS &&
               TB_D % 128 == 0, "Q8 word scan build shape must match the model");

#define SCAN_IMAGE(format) \
    extern const uint8_t rsp_scan_##format##_start[], rsp_scan_##format##_end[]
SCAN_IMAGE(q8n);
SCAN_IMAGE(q8);
#undef SCAN_IMAGE

static _Alignas(16) uint8_t lut[512], fixed[2 * TB_D], raw[4 * TB_D];
static struct {
    uint64_t read, wait;
#ifdef TB_MODEL_RSP_Q8_PIECES
    uint64_t prepare, start;
#endif
    unsigned launches, replays, fallback;
} scan_ticks;



static float score_from_key(int32_t key)
{
    uint32_t bits = key < 0 ? 0x80000000u | (uint32_t)-(int64_t)key : (uint32_t)key;
    float score;
    memcpy(&score, &bits, sizeof score);
    return score;
}

#ifdef TB_MODEL_KEEP_260
static _Alignas(64) uint8_t scan_next[SCAN_ROWS * SCAN_STRIDE + 2 * SECTOR_BYTES];

static int scan_load(uint8_t *dst, unsigned offset, unsigned rows,
                     int (*read)(uint32_t, void *, size_t))
{
    unsigned skew = offset % SECTOR_BYTES;
    unsigned span = (skew + rows * SCAN_STRIDE + SECTOR_BYTES - 1) / SECTOR_BYTES * SECTOR_BYTES;
    uint64_t start = get_ticks();
    int rc = read(offset - skew, dst, span);
    scan_ticks.read += get_ticks() - start;
    return rc;
}
#endif

static int scan_pass(uint8_t *buffer, uint32_t offset, int (*read)(uint32_t, void *, size_t),
                     bool narrow, int ids[2], float scores[2]
#ifdef TB_Q8_LANDINGS
                     , bool queued
#endif
                     )
{
    const uint8_t *code = narrow ? rsp_scan_q8n_start : rsp_scan_q8_start;
    const uint8_t *end = narrow ? rsp_scan_q8n_end : rsp_scan_q8_end;
    rsp_load_code((void *)code, end - code, 0);
    rsp_load_data(lut, sizeof lut, LUT);
#ifdef TB_MODEL_KEEP_260
    uint8_t *source = buffer;
#ifdef TB_Q8_LANDINGS
    const unsigned block_bytes = SCAN_ROWS * SCAN_STRIDE;
    const bool ring = offset % SECTOR_BYTES == 0 && block_bytes % SECTOR_BYTES == 0 &&
                      block_bytes <= TB_Q8_SCAN_LANDING_BYTES;
    unsigned loaded = 1;
    if (ring)
        source = tb_sd_scan_landing(0);
#endif
    if (scan_load(source, offset, SCAN_ROWS, read)) return -1;
#endif
    for (unsigned base = 0; base < TB_VOCAB; base += SCAN_ROWS) {
        const unsigned rows = TB_VOCAB - base < SCAN_ROWS ? TB_VOCAB - base : SCAN_ROWS;
        const unsigned bytes = rows * SCAN_STRIDE;
        const unsigned skew = offset % SECTOR_BYTES;
#ifdef TB_MODEL_KEEP_260
        SP_DMEM[COMMAND / 4 + 0] = PhysicalAddr(source + skew);
#else
        const unsigned span = (skew + bytes + SECTOR_BYTES - 1) / SECTOR_BYTES * SECTOR_BYTES;
        uint64_t start = get_ticks();
        if (read(offset - skew, buffer, span)) return -1;
        scan_ticks.read += get_ticks() - start;
        SP_DMEM[COMMAND / 4 + 0] = PhysicalAddr(buffer + skew);
#endif
        SP_DMEM[COMMAND / 4 + 1] = base;
        SP_DMEM[COMMAND / 4 + 2] = rows;
        SP_DMEM[COMMAND / 4 + 3] = PhysicalAddr(fixed);
        SP_DMEM[COMMAND / 4 + 4] = PhysicalAddr(raw);
        SP_DMEM[COMMAND / 4 + 5] = narrow ? 7 : 30;
        SP_DMEM[COMMAND / 4 + 6] = 0;
        SP_DMEM[STATUS / 4] = 0;
        MEMORY_BARRIER();
        uint64_t begin = get_ticks();
#ifdef TB_MODEL_RSP_Q8_PIECES
        t64_q8_rsp_start();
        uint64_t waiting = get_ticks();
        scan_ticks.start += waiting - begin;
#ifdef TB_MODEL_KEEP_260
        int load_rc = 0;
        const unsigned remaining = TB_VOCAB - base - rows;
#ifdef TB_Q8_LANDINGS
        if (ring) {
            const unsigned current = base / SCAN_ROWS;
            const unsigned total = (TB_VOCAB + SCAN_ROWS - 1) / SCAN_ROWS;
            unsigned limit = current + (queued ? TB_Q8_SCAN_LANDINGS : 2);
            if (limit > total) limit = total;
            while (loaded < limit) {
                const unsigned row = loaded * SCAN_ROWS;
                const unsigned rows_left = TB_VOCAB - row;
                const unsigned count = rows_left < SCAN_ROWS ? rows_left : SCAN_ROWS;
                const unsigned off = offset + (loaded - current) * block_bytes;
                if (loaded == current + 1) {
                    load_rc = scan_load(tb_sd_scan_landing(loaded), off, count, read);
                    if (load_rc) break;
                } else {
                    const uint64_t start = get_ticks();
                    const int got = tb_sd_ahead_try_read_rsp(off, tb_sd_scan_landing(loaded),
                                                            count * SCAN_STRIDE);
                    scan_ticks.read += get_ticks() - start;
                    if (got < 0) load_rc = -1;
                    if (got <= 0) break;
                }
                ++loaded;
            }
            source = tb_sd_scan_landing(current + 1);
        } else
#endif
        if (remaining) {
            source = source == buffer ? scan_next : buffer;
            load_rc = scan_load(source, offset + bytes, remaining < SCAN_ROWS ? remaining : SCAN_ROWS, read);
        }
        waiting = get_ticks();
        bool rsp_ok = t64_q8_rsp_wait();
        if (!rsp_ok || load_rc) return -1;
        begin = waiting;
#else
        begin = waiting;
        if (!t64_q8_rsp_wait()) return -1;
#endif
#else
        rsp_run();
#endif
        scan_ticks.wait += get_ticks() - begin;
        ++scan_ticks.launches;
        if (SP_DMEM[STATUS / 4] != 1) return 1;
        offset += bytes;
    }
    scan_ticks.replays = SP_DMEM[REPLAY_COUNT / 4];
    for (unsigned r = 0; r < 2; ++r) {
        scores[r] = score_from_key((int32_t)SP_DMEM[TOP / 4 + 2 * r]);
        ids[r] = (int32_t)SP_DMEM[TOP / 4 + 2 * r + 1];
    }
    return 0;
}

int t64_q8_word_scan(uint8_t *buffer, uint32_t offset, const float *state,
                     int (*read)(uint32_t, void *, size_t), int ids[2], float scores[2])
{
#ifdef TB_MODEL_RSP_Q8_PIECES
    const uint64_t begin = get_ticks();
#endif
    if (offset % 8 || !ws_q8(fixed, raw, state, TB_D)) return 1;
    ws_lookup(lut);
    data_cache_hit_writeback(lut, sizeof lut);
    data_cache_hit_writeback(fixed, sizeof fixed);
    data_cache_hit_writeback(raw, sizeof raw);
#ifdef TB_MODEL_RSP_Q8_PIECES
    scan_ticks.prepare += get_ticks() - begin;
#else
    rsp_wait();
#endif
#ifdef TB_MODEL_KEEP_260
    data_cache_hit_writeback_invalidate(scan_next, sizeof scan_next);
#endif
#ifdef TB_Q8_PIPELINE
    const unsigned bytes = TB_VOCAB * SCAN_STRIDE;
    const struct tb_sd_span span = {.offset=offset, .bytes=bytes};
    const bool queued = offset % SECTOR_BYTES == 0 &&
                        SCAN_ROWS * SCAN_STRIDE % SECTOR_BYTES == 0 &&
                        bytes % SECTOR_BYTES == 0 &&
                        tb_sd_ahead_begin_cold_kept(&span, 1, SCAN_ROWS * SCAN_STRIDE / SECTOR_BYTES, true);
#endif
    int result = scan_pass(buffer, offset, read, true, ids, scores
#ifdef TB_Q8_LANDINGS
                           , queued
#endif
                           );
#ifdef TB_Q8_PIPELINE
    if (queued) tb_sd_ahead_end(result == 0);
#endif
    if (result == 1) {
        ++scan_ticks.fallback;
        result = scan_pass(buffer, offset, read, false, ids, scores
#ifdef TB_Q8_LANDINGS
                           , false
#endif
                           );
    }
    return result;
}

#ifdef TB_MODEL_RSP_Q8_PIECES
uint64_t t64_q8_scan_prepare_ticks(void)
{
    return scan_ticks.prepare;
}
#endif

void t64_q8_word_scan_report(unsigned token)
{
    debugf("TB_Q8_SCAN,%u,launches=%u,replays=%u,fallback=%u,read=%llu,run=%llu\n",
           token, scan_ticks.launches, scan_ticks.replays, scan_ticks.fallback,
           (unsigned long long)scan_ticks.read, (unsigned long long)scan_ticks.wait);
#ifdef TB_MODEL_RSP_Q8_PIECES
    debugf("TB_Q8_SCAN_CPU,%u,prepare=%llu,start=%llu\n", token,
           (unsigned long long)scan_ticks.prepare, (unsigned long long)scan_ticks.start);
#endif
    memset(&scan_ticks, 0, sizeof scan_ticks);
}
