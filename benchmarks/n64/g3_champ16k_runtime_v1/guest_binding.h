/* Included after the x5v6 chain helpers: all PI ownership stays on main thread. */
#include "g3_input_row.h"
static uint8_t *g3_factors;
static uint32_t g3_rows_rom;
static uint8_t g3_row[320] __attribute__((aligned(64)));
#ifndef G3_INPUT_ROW_CACHE
#define G3_INPUT_ROW_CACHE 0
#endif
#if G3_INPUT_ROW_CACHE
/* The existing DMA buffer doubles as a one-row cache: no extra row storage. */
static unsigned g3_cached_token = E_VOCAB;
#endif

enum { G3_AC = 128 * 512 / 2, G3_AS = 128 * 512 / 256,
       G3_BC = 16384 * 128 / 2, G3_BS = 16384 * 128 / 256,
       G3_FACTOR_BYTES = G3_AC + G3_AS + G3_BC + G3_BS };

static bool g3_read_input(void *ctx, unsigned token, float *out) {
    (void)ctx;
    if (token >= E_VOCAB || !g3_rows_rom) return false;
#if G3_INPUT_ROW_CACHE
    if (token == g3_cached_token) {
        /* No PI ownership is needed. A pending SD job is still consumed by
         * stream_prepare_layer/sd_pass1_ready before Engram executes. */
        g3_input_decode(g3_row, out);
        return true;
    }
    g3_cached_token = E_VOCAB; /* never retain a partially overwritten row */
#endif
#if X5V6_SD_BRAM
    /* A raw SC64 command may still be writing BRAM between PI gaps.  The
     * row DMA cannot claim that transport without a tested drain/handoff. */
    if (stream.policy == POL_SD_BRAM && bram.active) return false;
#endif
    bool irq = policy_irq(stream.policy);
    unsigned was_stopped = chain.stopped;
    if (irq) {
        if (!chain_quiesce()) return false;
    } else if (stream.pending) {
        fence_pending();
    }
    /* Run the actual deferred SD job with the chain stopped.  Its own
     * completion clears sd_hold, but cannot restart weight PI until we restore
     * stopped below. This deliberately moves the SD deadline earlier. */
    if (sd_pending && !sd_service(true)) {
        if (irq) {
            disable_interrupts(); chain.stopped = was_stopped;
            w7_chain_poll(&chain, &chain_hw); enable_interrupts();
        }
        return false;
    }
    uint32_t source = g3_rows_rom + token * G3_INPUT_ROW_BYTES;
    unsigned done = 0;
    bool ok = true;
    uint32_t reset_count = sc64aux_pi_reset_count();
    kernel_cache_wbi(g3_row, sizeof g3_row);
    while (done < G3_INPUT_ROW_BYTES) {
        unsigned n = g3_input_chunk(source, done);
        dma_read(g3_row + done, source + done, n);
        done += n;
        if (sc64aux_pi_reset_count() != reset_count) { ok = false; break; }
    }
    kernel_cache_inv(g3_row, sizeof g3_row);
    if (ok) g3_input_decode(g3_row, out);
#if G3_INPUT_ROW_CACHE
    if (ok) g3_cached_token = token;
#endif
    if (irq) {
        disable_interrupts(); chain.stopped = was_stopped;
        w7_chain_poll(&chain, &chain_hw); enable_interrupts();
    }
    return ok;
}
static bool g3_setup(e_model *m) {
    uint32_t addr, size;
    if (!file_info("g3_rows.bin", &addr, &size) || size != E_VOCAB * G3_INPUT_ROW_BYTES) return false;
    addr &= 0x1fffffffu;
    /* No ROM read may overlap the SC64 USB debug aperture. */
    if ((addr & 15u) || addr < 0x10000000u || (uint64_t)addr + size > 0x13fe0000u ||
        (addr < 0x13900000u && (uint64_t)addr + size > 0x13800000u)) return false;
    uint32_t head_addr, head_size;
    if (!file_info("z3_head.bin", &head_addr, &head_size) || head_size != G3_FACTOR_BYTES) return false;
    head_addr &= 0x1fffffffu;
    if (head_addr < 0x10000000u || (uint64_t)head_addr + head_size > 0x13fe0000u ||
        (head_addr < 0x13900000u && (uint64_t)head_addr + head_size > 0x13800000u)) return false;
    size_t n = 0;
    if (!load_asset("z3_head.bin", (void **)&g3_factors, &n) || n != G3_FACTOR_BYTES) return false;
    g3_rows_rom = addr;
#if G3_INPUT_ROW_CACHE
    g3_cached_token = E_VOCAB;
#endif
    m->g3_head_a = (e_mat){128, 512, g3_factors, g3_factors + G3_AC};
    m->g3_head_b = (e_mat){E_VOCAB, 128, g3_factors + G3_AC + G3_AS,
                           g3_factors + G3_AC + G3_AS + G3_BC};
    m->g3_read_input = g3_read_input; m->g3_input_ctx = NULL;
    return true;
}
static void g3_free(void) {
    free(g3_factors); g3_factors = NULL; g3_rows_rom = 0;
#if G3_INPUT_ROW_CACHE
    g3_cached_token = E_VOCAB;
#endif
    model.g3_read_input = NULL;
}
