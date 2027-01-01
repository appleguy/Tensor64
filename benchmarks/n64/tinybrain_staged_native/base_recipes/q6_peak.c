/* Claim3speed's FP32 activation and Q6 input scale, with a peak per band. */
#include <stdbool.h>
#include <stdint.h>

struct band_peak {
    uint32_t word;
    uint32_t subnormal;
};

typedef union {
    float value;
    uint32_t word;
} float_word;

#ifdef Q6_PEAK3
extern void q6_record_band(const float *gate, float *up, const float (*chords)[2],
                           struct band_peak *record);
#else
void q6_record_band(const float *gate, float *up, const float (*chords)[2],
                    struct band_peak *record)
{
    uint32_t top = 0;
    uint32_t word = 0;
    uint32_t subnormal = 0;
    for (unsigned i = 0; i < 64; ++i) {
        const float value = gate[i];
        const float size = __builtin_fabsf(value);
        const float at = size * 16.0f;
        float half = 0.5f;
        if (at < 160.0f) {
            const float *chord = chords[(int)at];
            half = chord[0] + chord[1] * at;
        }
        const float_word next = {.value = up[i] * (0.5f * value + size * half)};
        up[i] = next.value;
        const uint32_t magnitude = next.word << 1;
        subnormal |= magnitude - 1u < 0xffffffu;
        if (magnitude > top) {
            top = magnitude;
            word = next.word;
        }
    }
    *record = (struct band_peak){word, subnormal};
}
#endif

bool q6_recorded_scale(float *alpha, float *inverse, const struct band_peak *records)
{
    uint32_t top = 0;
    uint32_t word = 0;
    uint32_t subnormal = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t magnitude = records[i].word << 1;
        subnormal |= records[i].subnormal;
        if (magnitude > top) {
            top = magnitude;
            word = records[i].word;
        }
    }
    if (subnormal || top >= 0xff000000u)
        return false;
    const float peak = ((float_word){.word = word}).value;
    if (peak != 0.0f && peak < 0x1p-119f && peak > -0x1p-119f)
        return false;
    *inverse = peak != 0.0f ? -127.0f / peak : 0.0f;
    *alpha = peak != 0.0f ? 1.0f / *inverse : 0.0f;
    return true;
}

/* Fixed Claim3speed layout. The recipe checks the linked inputs and places each
 * slot's records away from that slot's activation and chord cache sets. */
extern const uint8_t q6_slot_color[32];
extern unsigned q6_phase;
extern float q6_first_up[];
extern struct band_peak q6_peak_pool[];
extern uint8_t q6_peak_ready[32];
extern bool q6_original_scale(float *alpha, float *inverse, const float *x);

void q6_capture_band(const float *gate, float *up, const float (*chords)[2],
                     unsigned key)
{
    const unsigned slot = key >> 8;
    const unsigned band = key & 255;
    q6_record_band(gate, up, chords, q6_peak_pool + 8 * q6_slot_color[slot] + band);
    q6_peak_ready[slot] |= 1u << band;
}

bool q6_scale_hook(float *alpha, float *inverse, const float *x)
{
    const uintptr_t offset = (uintptr_t)x - (uintptr_t)q6_first_up;
    if (q6_phase == 1 && offset < 32u * 0x5820u) {
        const unsigned slot = offset / 0x5820u;
        const unsigned slab_offset = offset - slot * 0x5820u;
        if (slab_offset == 0 || slab_offset == 1024) {
            const unsigned band = slab_offset >> 8;
            const unsigned mask = 15u << band;
            if ((q6_peak_ready[slot] & mask) == mask) {
                q6_peak_ready[slot] &= ~mask;
                return q6_recorded_scale(alpha, inverse,
                                         q6_peak_pool + 8 * q6_slot_color[slot] + band);
            }
        }
    }
    return q6_original_scale(alpha, inverse, x);
}

/* — t64-build (gpt-6.2-sol, medium) */
