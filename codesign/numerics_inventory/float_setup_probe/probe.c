/* Isolated epilogue only: source contract and guards in README.md. */
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include "../../numerics_v1/epilogue_candidate.h"

/* Binary32 -> Q0.31, nearest-even. Double represents all binary32 values
   and the multiplication exactly. Reject rounding to the excluded 2^31. */
bool probe_scale(float s, uint32_t *out) {
    if (!out || !(s >= 0.0f && s < 1.0f)) return false;
    double v = (double)s * 2147483648.0;
    uint32_t q = (uint32_t)v;
    double rem = v - (double)q;
    if (rem > 0.5 || (rem == 0.5 && (q & 1))) ++q;
    if (q > INT32_MAX) return false;
    *out = q;
    return true;
}

/* Exact extraction of rank_head's scalar arithmetic, checked by drift guard.
   One call is one scale lifetime; no unpack, GEMV, ranking, cache or timing. */
bool probe_float(const int32_t *dots, unsigned n, float scale, float *out) {
    if (!dots || !out || !n || n > 16384) return false;
    float f = scale / 64.0f;
    for (unsigned i = 0; i < n; ++i) out[i] = (float)dots[i] * f;
    return true;
}

/* Experiment only, not admission: a failure can leave earlier outputs written.
   Callers must discard the entire result on false, never silently substitute 0. */
bool probe_fixed(const int32_t *dots, unsigned n, float scale, float *out) {
    uint32_t qscale;
    if (!dots || !out || !n || n > 16384 || !probe_scale(scale, &qscale)) return false;
    for (unsigned i = 0; i < n; ++i) {
        int32_t q;
        if (!t64_epilogue_q16(dots[i], qscale, &q)) return false;
        out[i] = (float)q * (1.0f / 65536.0f);
    }
    return true;
}
/* No production/model admission until actual domains and error policy exist. */
bool probe_admitted(void) { return false; }
