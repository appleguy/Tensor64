/* Included after the x5v6 chain helpers: all PI ownership stays on main thread. */
#include "g3_input_row.h"
#if G3_TRAINED_ROUTER
#include "../e2e_decoder_v1/g3_trained_router.h"
static uint8_t *g3_router_blob;
enum { G3_ROUTER_FLOATS = 2*E_D + E_LAYERS*X5V6_MOE_E*E_D,
       G3_ROUTER_BYTES = 4*G3_ROUTER_FLOATS };
static void g3_router_native(uint8_t *p) {
    for (size_t i=0; i<G3_ROUTER_FLOATS; ++i) {
        uint8_t *b=p+4*i;
        uint32_t x=((uint32_t)b[0]<<24)|((uint32_t)b[1]<<16)|((uint32_t)b[2]<<8)|b[3];
        memcpy(b,&x,4);
    }
}
#endif
static uint8_t *g3_factors;
static uint32_t g3_rows_rom;
#ifdef G3_INPUT_SD
static uint8_t g3_sd_sect[1024] __attribute__((aligned(64)));
#endif
static uint8_t g3_row[(G3_INPUT_ROW_BYTES + 63) / 64 * 64] __attribute__((aligned(64)));
#ifndef G3_INPUT_ROW_CACHE
#define G3_INPUT_ROW_CACHE 0
#endif
#if G3_INPUT_ROW_CACHE
#ifndef G3_INPUT_CACHE_WAYS
#define G3_INPUT_CACHE_WAYS 1
#endif
#if G3_INPUT_CACHE_WAYS < 1 || G3_INPUT_CACHE_WAYS > 32
#error invalid input-row cache size
#endif
/* The existing DMA buffer doubles as a one-row cache: no extra row storage. */
static unsigned g3_cached_token = E_VOCAB;
#if G3_INPUT_CACHE_WAYS > 1
static uint8_t g3_cache_rows[G3_INPUT_CACHE_WAYS-1][G3_INPUT_ROW_BYTES];
static unsigned g3_cache_tokens[G3_INPUT_CACHE_WAYS-1];
static unsigned g3_cache_next;
static void g3_cache_clear(void) {
    g3_cached_token=E_VOCAB; g3_cache_next=0;
    for (unsigned i=0;i<G3_INPUT_CACHE_WAYS-1;i++) g3_cache_tokens[i]=E_VOCAB;
}
#else
static void g3_cache_clear(void) { g3_cached_token=E_VOCAB; }
#endif
#endif

enum { G3_AC = 128 * G3_INPUT_DIM / 2, G3_AS = 128 * G3_INPUT_DIM / 256,
       G3_BC = E_VOCAB * 128 / 2, G3_BS = E_VOCAB * 128 / 256,
       G3_FACTOR_BYTES = G3_AC + G3_AS + G3_BC + G3_BS };

#if G3_INPUT_PRIORITY
/* Cache hits require no PI access. Keep a pending SD job held, otherwise
 * release the token-start hold so the weight ISR can make progress. */
static void g3_input_priority_release(void) {
    if (stream.policy == POL_SD_HOLD || stream.policy == POL_SD_SCHED) {
        disable_interrupts();
        if (!sd_pending) { chain.sd_hold = 0; w7_chain_poll(&chain, &chain_hw); }
        enable_interrupts();
    }
}
#endif
static bool g3_read_input(void *ctx, unsigned token, float *out) {
    (void)ctx;
    if (token >= E_VOCAB || !g3_rows_rom) return false;
#if G3_INPUT_ROW_CACHE
    if (token == g3_cached_token) {
        /* No PI ownership is needed. A pending SD job is still consumed by
         * stream_prepare_layer/sd_pass1_ready before Engram executes. */
        g3_input_decode(g3_row, out);
#if G3_INPUT_PRIORITY
        g3_input_priority_release();
#endif
        return true;
    }
#if G3_INPUT_CACHE_WAYS > 1
    for (unsigned i=0;i<G3_INPUT_CACHE_WAYS-1;i++) {
        if (token == g3_cache_tokens[i]) {
            g3_input_decode(g3_cache_rows[i],out);
#if G3_INPUT_PRIORITY
            g3_input_priority_release();
#endif
            return true;
        }
    }
    /* Preserve the valid DMA row before it is overwritten. */
    if (g3_cached_token != E_VOCAB) {
        memcpy(g3_cache_rows[g3_cache_next],g3_row,G3_INPUT_ROW_BYTES);
        g3_cache_tokens[g3_cache_next]=g3_cached_token;
        g3_cache_next=(g3_cache_next+1)%(G3_INPUT_CACHE_WAYS-1);
    }
#endif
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
#if G3_INPUT_PRIORITY
            if (stream.policy == POL_SD_HOLD || stream.policy == POL_SD_SCHED) chain.sd_hold = 0;
#endif
            w7_chain_poll(&chain, &chain_hw); enable_interrupts();
        }
        return false;
    }
#ifdef G3_INPUT_SD
    bool ok = true;
    uint32_t reset_count = sc64aux_pi_reset_count();
    uint32_t lba; unsigned in, ns = g3_input_sd_span(token, g3_rows_rom, &lba, &in);
    kernel_cache_wbi(g3_sd_sect, sizeof g3_sd_sect);
    for (unsigned i = 0; i < ns && ok; i++) {
        if (cart_card_rd_dram(g3_sd_sect + 512 * i, lba + i, 1u) != 0) ok = false;
        if (sc64aux_pi_reset_count() != reset_count) ok = false;
    }
    kernel_cache_inv(g3_sd_sect, sizeof g3_sd_sect);
    if (ok) memcpy(g3_row, g3_sd_sect + in, G3_INPUT_ROW_BYTES);
#else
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
#endif
    if (ok) g3_input_decode(g3_row, out);
#if G3_INPUT_ROW_CACHE
    if (ok) g3_cached_token = token;
#endif
    if (irq) {
        disable_interrupts(); chain.stopped = was_stopped;
#if G3_INPUT_PRIORITY
        if (stream.policy == POL_SD_HOLD || stream.policy == POL_SD_SCHED) chain.sd_hold = 0;
#endif
        w7_chain_poll(&chain, &chain_hw); enable_interrupts();
    }
    return ok;
}
static bool g3_setup(e_model *m) {
    uint32_t addr, size;
#ifdef G3_INPUT_SD
    addr = G3_SD_ROWS_LBA; size = E_VOCAB * G3_INPUT_ROW_BYTES;
    if (cart_card_rd_dram(g3_sd_sect, addr, 1u) != 0) return false; /* SD present / geometry */
    kernel_cache_inv(g3_sd_sect, 512);
#else
    if (!file_info("g3_rows.bin", &addr, &size) || size != E_VOCAB * G3_INPUT_ROW_BYTES) return false;
    addr &= 0x1fffffffu;
#endif
    /* No ROM read may overlap the SC64 USB debug aperture. */
#ifndef G3_INPUT_SD
    if ((addr & 15u) || addr < 0x10000000u || (uint64_t)addr + size > 0x13fe0000u ||
        (addr < 0x13900000u && (uint64_t)addr + size > 0x13800000u)) return false;
#endif
    uint32_t head_addr, head_size;
    if (!file_info("z3_head.bin", &head_addr, &head_size) || head_size != G3_FACTOR_BYTES) return false;
    head_addr &= 0x1fffffffu;
    if (head_addr < 0x10000000u || (uint64_t)head_addr + head_size > 0x13fe0000u ||
        (head_addr < 0x13900000u && (uint64_t)head_addr + head_size > 0x13800000u)) return false;
    size_t n = 0;
    if (!load_asset("z3_head.bin", (void **)&g3_factors, &n) || n != G3_FACTOR_BYTES) return false;
    g3_rows_rom = addr;
#if G3_INPUT_ROW_CACHE
    g3_cache_clear();
#endif
    m->g3_head_a = (e_mat){128, G3_INPUT_DIM, g3_factors, g3_factors + G3_AC};
    m->g3_head_b = (e_mat){E_VOCAB, 128, g3_factors + G3_AC + G3_AS,
                           g3_factors + G3_AC + G3_AS + G3_BC};
    m->g3_read_input = g3_read_input; m->g3_input_ctx = NULL;
#if G3_TRAINED_ROUTER
    if (!load_asset("g3_router.bin", (void **)&g3_router_blob, &n) || n != G3_ROUTER_BYTES) return false;
    g3_router_native(g3_router_blob); m->g3_router_asset=(const float *)g3_router_blob;
    /* Initial layer routes must be published before the PI ring can prefetch. */
    float tmp[E_D], gates[E_LAYERS]; uint8_t ids[E_LAYERS];
    if (!g3_trained_route(m->g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,
                          m->g3_router_asset,true,1e-6f,tmp,ids,gates)) return false;
    for (unsigned l=0;l<E_LAYERS;++l) stream.routes[0][l]=ids[l];
    stream.route_ready[0]=1;
#endif
    return true;
}
static void g3_free(void) {
#if G3_TRAINED_ROUTER
    free(g3_router_blob); g3_router_blob=NULL; model.g3_router_asset=NULL;
#endif
    free(g3_factors); g3_factors = NULL; g3_rows_rom = 0;
#if G3_INPUT_ROW_CACHE
    g3_cache_clear();
#endif
    model.g3_read_input = NULL;
}
