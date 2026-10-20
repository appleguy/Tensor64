#include "t64s.h"
#include <string.h>

bool t64s_open(t64s_view_t *out, const uint8_t *data, size_t length)
{
    if (!out) return false;
    out->rows = NULL;
    out->nsteps = 0;
    if (!data || length < T64S_HEADER_BYTES ||
        memcmp(data, "T64S\x01", 5) != 0)
        return false;
    const uint32_t n = ((uint32_t)data[5]) |
          ((uint32_t)data[6] << 8) | ((uint32_t)data[7] << 16) |
          ((uint32_t)data[8] << 24);
    if (!n || n > T64S_MAX_STEPS || length != T64S_HEADER_BYTES + 4u*(size_t)n)
        return false;
    /* 7-bit note codes: no network, packet or filesystem assumptions. */
    for (size_t i = T64S_HEADER_BYTES; i < length; i++)
        if (data[i] >= 128) return false;
    out->rows = data + T64S_HEADER_BYTES;
    out->nsteps = n;
    return true;
}

uint32_t t64s_step_at(const t64s_view_t *score, uint64_t frame,
                      uint32_t sample_rate)
{
    if (!score || !score->nsteps || !sample_rate) return 0;
    /* Limit caller-supplied frame before multiply, avoid uint64 overflow. */
    const uint64_t ceiling = (uint64_t)score->nsteps * sample_rate;
    if (frame >= (ceiling + T64S_RATE-1) / T64S_RATE)
        return score->nsteps-1;
    const uint64_t index = frame * T64S_RATE / sample_rate;
    return index >= score->nsteps ? score->nsteps-1 : (uint32_t)index;
}

const uint8_t *t64s_row(const t64s_view_t *score, uint32_t step)
{
    if (!score || !score->rows || step >= score->nsteps) return NULL;
    return score->rows + step * T64S_VOICES;
}
