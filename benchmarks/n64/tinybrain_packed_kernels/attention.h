#ifndef TB_PK_ATTENTION_H
#define TB_PK_ATTENTION_H

#include "packed_kernels.h"

struct tb_att_result { uint16_t lo[8], hi[8]; };

/* Optional replacement for one layer's history. Begin at pos 0, append
 * in sequence. No reads or writes to any other layer. */
struct tb_pk_kv {
    _Alignas(16) int8_t key[4][16][64][8];
    int8_t value[4][8][128][8];
    float ks[4][128], vs[4][128];
    unsigned live;
};

/* Post-RoPE key, unrotated value (256 floats each). For Q/K/V use zero
 * or magnitudes in [2^-40,65504]. On failure discard the sequence. */
bool tb_pk_kv_append(struct tb_pk_kv *kv, unsigned pos, const float *key, const float *value);

/* Post-RoPE q[768] and disjoint out[768]. Softmax is the reader's existing
 * in-place FP32 operation on exactly live scores, once per query head.
 * As for tb_pk_project, retain cache and SP until return or successful
 * failure drain. The implementation owns one static non-reentrant workspace.
 * Compile attention.c in place of packed_kernels.c, using attention.S as
 * a separate, halted-reload IMEM image. Quantized, not FP16-equivalent. */
bool tb_pk_attend(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live,
                  const float *q, float *out, void (*softmax)(float *, int));

#endif
