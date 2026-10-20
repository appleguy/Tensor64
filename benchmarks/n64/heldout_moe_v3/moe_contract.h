#ifndef T64_HELDOUT_MOE_V3_CONTRACT_H
#define T64_HELDOUT_MOE_V3_CONTRACT_H
#include "e2e_core.h"

/* Held-out MoE v3: top-k routed experts (k<=2), expert hidden f_e, 8 experts per layer.
 * Bank layout per expert: gate (f_e x 512), up (f_e x 512), down (512 x f_e); each matrix = codes (rows*cols/2 B)
 * then scales (rows*cols/32 B: one 8x64-tile Q0.15 copy consumed by the RSP + 7 padding copies, as v2.3). */
enum { T64_MOE_EXPERTS = 8, T64_MOE_MAX_TOPK = 2 };
typedef struct t64_moe_context t64_moe_context;
typedef void (*t64_moe_issue_fn)(void *opaque, unsigned layer, unsigned expert, void *dst);
typedef void (*t64_moe_wait_fn)(void *opaque);
typedef void (*t64_moe_cache_fn)(void *opaque, void *slot, unsigned bytes);
typedef uint32_t (*t64_moe_clock_fn)(void *opaque);
typedef struct {
    t64_moe_issue_fn issue;      /* starts the DMA only */
    t64_moe_wait_fn wait;        /* fences the DMA only */
    t64_moe_cache_fn pre_cache;  /* before issue; NULL = none (cheap cache maintenance) */
    t64_moe_cache_fn post_cache; /* after the fence; NULL = none */
    t64_moe_clock_fn clock;
    void *opaque;
} t64_moe_io;

unsigned t64_moe_matrix_bytes(unsigned rows, unsigned cols);
unsigned t64_moe_bank_bytes(unsigned f_e);

struct t64_moe_context {
    unsigned experts, top_k, f_e, slot_bytes;
    uint8_t *slots[3][T64_MOE_MAX_TOPK];
    const uint8_t *router; /* [layer][expert][512] signed int8 */
    const uint8_t *all_banks; /* host oracle only, ordered layer/expert */
    float previous_hidden[3][E_D];
    unsigned route_cur[3][T64_MOE_MAX_TOPK], route_next[3][T64_MOE_MAX_TOPK], loaded_expert[3][T64_MOE_MAX_TOPK];
    bool have_hidden[3], loaded[3][T64_MOE_MAX_TOPK], next_routes_ready;
    bool decode_active, prefetch_next, dma_pending, routes_from_first;
    int dma_layer, dma_slot;
    unsigned dma_expert;
    unsigned inflight, max_inflight;
    uint32_t dma_start_tick, dma_issue_tick;
    uint64_t router_ticks, dma_wait_ticks, shared_ticks, expert_ticks;
    uint64_t shared_norm_ticks, shared_quant_ticks, shared_gemv_ticks;
    uint64_t shared_epilogue_ticks, shared_act_ticks;
    uint64_t expert_norm_ticks, expert_quant_ticks, expert_gemv_ticks;
    uint64_t expert_epilogue_ticks, expert_act_ticks;
    uint32_t pi_bytes, pi_fetches, reuse_saved;
    uint32_t prefetched_bytes, prefetched_fetches;
    uint64_t prefetched_pi_ticks, current_token_pi_ticks;
    uint64_t prefetched_wait_ticks, prefetched_router_ticks;
    uint32_t current_token_pi_bytes, current_token_fetches;
    uint64_t current_token_wait_ticks, current_token_router_ticks;
    uint32_t prefetched_reuse_saved, current_token_reuse_saved;
    bool current_from_first;
    /* cumulative since reset; the guest differences them around each decoded token */
    uint64_t cum_fence_ticks, cum_pi_fence_ticks, cum_pre_cache_ticks, cum_post_cache_ticks;
    uint64_t cum_router_ticks, cum_fetches;
    float shared_down[E_D];
    float expert_down[T64_MOE_MAX_TOPK][E_D];
    float router_scores[T64_MOE_EXPERTS];
    t64_moe_io io;
};

void t64_moe_reset(t64_moe_context *m);
/* Top-k by router score, ties broken by lower expert index; out[0] is the best. Fills m->router_scores. */
void t64_moe_route_topk(t64_moe_context *m, unsigned layer, const float *hidden, unsigned *out);
int t64_moe_ffn_override(void *ctx, const e_model *model, e_state *state,
                         const e_backend *backend, unsigned layer, unsigned loop);
bool t64_moe_after_layer(void *ctx, const e_model *model, e_state *state,
                         unsigned layer, unsigned loop);
bool t64_moe_prepare_first_token(t64_moe_context *m, const e_model *model,
                                 const t64_moe_io *io);
void t64_moe_begin_token(t64_moe_context *m);
void t64_moe_set_prefetch_next(t64_moe_context *m, bool enabled);
bool t64_moe_finish_pending(t64_moe_context *m, const t64_moe_io *io);
uint32_t t64_moe_crc32(uint32_t crc, const void *data, size_t bytes);
#endif
