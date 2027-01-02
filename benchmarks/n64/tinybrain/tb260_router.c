#include "tb260_router.h"

#include <libdragon.h>
#include <stdint.h>
#include <string.h>

#include "../v6_value_rsp/q8_matrix_guest.h"
#include "../v6_value_rsp/q8_plain_rsp.h"

enum { COLS = 512, PADDED = 40, LAYERS = 12, CONFIG = 0xfc0, PACKET = 2 * PADDED * (COLS + 1) };
extern const uint8_t tb260_router_code[], tb260_router_code_end[];
extern const uint8_t tb260_router_assets[], tb260_router_assets_end[];

static _Alignas(16) uint16_t input[COLS];
static _Alignas(16) float result[PADDED];

/* The same binary32 power-of-two bias and rounding as the V6 router. */
static bool code_input(const float *state, int *shift)
{
    uint32_t peak = 0;
    for (unsigned i = 0; i < COLS; ++i) {
        uint32_t bits;
        memcpy(&bits, &state[i], sizeof bits);
        bits &= 0x7fffffffu;
        if (bits && (bits < 0x2d800000u || bits > 0x477fe000u)) return false;
        if (bits > peak) peak = bits;
    }
    *shift = peak ? (int)((peak + 256) >> 23) - 141 : 0;
    const uint32_t bias_bits = ((uint32_t)(150 + *shift) << 23) | 0x400000u;
    float bias;
    memcpy(&bias, &bias_bits, sizeof bias);
    for (unsigned i = 0; i < COLS; ++i) {
        const float biased = state[i] + bias;
        uint32_t bits;
        memcpy(&bits, &biased, sizeof bits);
        input[i] = (uint16_t)bits;
    }
    return true;
}

bool tb260_router_begin(void)
{
    const size_t size = (uintptr_t)tb260_router_code_end - (uintptr_t)tb260_router_code;
    if (!size || size > 4096 || (size & 7) ||
        (uintptr_t)tb260_router_assets_end - (uintptr_t)tb260_router_assets != LAYERS * PACKET)
        return false;
    t64_q8_matrix_forget();
    rsp_init();
    rsp_load_code((void *)tb260_router_code, size, 0);
    return true;
}

bool tb260_router_scores(unsigned layer, bool keep_steps, const float *state, float *scores)
{
    int shift;
    if (layer >= LAYERS || !code_input(state, &shift)) return false;
    data_cache_hit_writeback(input, sizeof input);
    data_cache_hit_invalidate(result, sizeof result);
    SP_DMEM[CONFIG / 4] = PhysicalAddr(tb260_router_assets + layer * PACKET);
    SP_DMEM[CONFIG / 4 + 1] = 173 + shift;
    SP_DMEM[CONFIG / 4 + 2] = PhysicalAddr(input);
    SP_DMEM[CONFIG / 4 + 3] = PhysicalAddr(result);
    SP_DMEM[CONFIG / 4 + 4] = keep_steps;
    t64_q8_rsp_start();
    if (!t64_q8_rsp_wait()) return false;
    memcpy(scores, result, TB260_ROUTER_EXPERTS * sizeof scores[0]);
    return true;
}
