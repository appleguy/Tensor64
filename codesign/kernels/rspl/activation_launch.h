#ifndef T64_ACTIVATION_LAUNCH_H
#define T64_ACTIVATION_LAUNCH_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../../../benchmarks/n64/matrix_launch/matrix.h"

/* Synchronous IMEM/DMEM upload callbacks. start() launches asynchronously.
   Cache coherence and RDRAM physical addresses are the caller's responsibility. */
struct t64_rsp_launch {
    void (*code)(const void *, unsigned, unsigned);
    void (*data)(const void *, unsigned, unsigned);
    void (*start)(void);
};

struct t64_activation_command {
    uint32_t gate, up, output, groups;
    int32_t gate_exp, up_exp;
    uint32_t reserved[2];
};

/* Gate/up are disjoint aligned arrays of signed sums in column order, padded
   with zero to 128. Output is groups consecutive 272-byte matrix_input records.
   All addresses are physical, 16-byte aligned. This uploads IMEM and the
   unmodified 1040-byte LUT. DMEM: LUT 000–40f, ping-pong 410–c0f,
   output c10–d1f, scratch d20–d6f, command fe0–fff. */
static inline int t64_activation_start(const struct t64_rsp_launch *rsp,
        const void *imem, unsigned bytes, const void *table, uint32_t gate,
        uint32_t up, uint32_t out, unsigned width, int gate_exp, int up_exp) {
    if (!width || width > 65536 || ((gate | up | out | bytes) & 15) ||
            !bytes || bytes > 4096 || gate_exp < -46 || gate_exp > 16 ||
            up_exp < -46 || up_exp > 16)
        return 0;
    const struct t64_activation_command cmd = {
        gate, up, out, (width+127)/128, gate_exp, up_exp, {0,0}
    };
    rsp->code(imem, bytes, 0);
    rsp->data(table, 1040, 0);
    rsp->data(&cmd, sizeof(cmd), 0xfe0);
    rsp->start();
    return 1;
}

/* Call after halt and CPU cache invalidation. Replace receipts with alpha
   using the down matrix's offline cap. Returns the common matrix input
   exponent, or INT32_MIN. scales and alpha each have one element per group. */
static inline int t64_activation_finish(struct matrix_input *out, unsigned groups,
        unsigned limit, float *scales, uint16_t *alpha) {
    for (unsigned i = 0; i < groups; ++i) {
        int32_t receipt[2];
        memcpy(receipt, out[i].alpha, sizeof(receipt));
        scales[i] = receipt[1] ? ldexpf(1.0f / receipt[1], receipt[0]) : 0.0f;
    }
    int e = matrix_alpha(alpha, scales, groups, limit);
    if (e == INT32_MIN) return e;
    for (unsigned i = 0; i < groups; ++i)
        for (unsigned j = 0; j < 4; ++j) out[i].alpha[j] = alpha[i];
    return e;
}

#endif
