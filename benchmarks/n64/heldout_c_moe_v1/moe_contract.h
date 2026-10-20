#ifndef T64_HELDOUT_C_MOE_CONTRACT_H
#define T64_HELDOUT_C_MOE_CONTRACT_H
#include "e2e_core.h"

enum { T64_MOE_EXPERT_BYTES = 417792, T64_MOE_MAX_EXPERTS = 32 };
typedef struct t64_moe_context t64_moe_context;
typedef void (*t64_moe_issue_fn)(void *opaque, unsigned layer, unsigned expert, void *dst);
typedef void (*t64_moe_wait_fn)(void *opaque);
typedef uint32_t (*t64_moe_clock_fn)(void *opaque);
typedef struct {
    t64_moe_issue_fn issue;
    t64_moe_wait_fn wait;
    t64_moe_clock_fn clock;
    void *opaque;
} t64_moe_io;

struct t64_moe_context {
    unsigned experts;
    unsigned slot_bytes;
    uint8_t *slots[3];
    const uint8_t *router; /* [layer][expert][512] signed int8 */
    const uint8_t *all_banks; /* host oracle only, ordered layer/expert */
    uint32_t rom_addr[3][T64_MOE_MAX_EXPERTS];
    float previous_hidden[3][E_D];
    unsigned route_cur[3], route_next[3], loaded_expert[3];
    bool have_hidden[3], loaded[3], next_routes_ready;
    bool decode_active, prefetch_next, dma_pending;
    int dma_layer;
    unsigned dma_expert;
    uint32_t dma_start_tick;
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
    float shared_down[E_D];
    float router_scores[T64_MOE_MAX_EXPERTS];
    t64_moe_io io;
};

void t64_moe_reset(t64_moe_context *m);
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
