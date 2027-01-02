#ifndef T64_ATTENTION_LAUNCH_H
#define T64_ATTENTION_LAUNCH_H
#include <math.h>
#include <stdint.h>
#include "../../../benchmarks/n64/matrix_launch/matrix.h"
#include "launch.h"

enum t64_attention_stage { T64_PREPARE, T64_APPEND, T64_SCORE, T64_WEIGHTS, T64_VALUES, T64_CODE };
struct t64_attention {
    unsigned dim, queries, count, capacity; /* capacity is the allocated history stride, rounded up to 8 */
    uint32_t raw_query, raw_key, raw_value, query_packet, keys, values, value_scale;
    uint32_t scores, weights, weight_receipt, weighted_values, coded, code_receipt;
    int32_t query_exp[4], key_exp, value_exp;
};

/* One KV plane. Wait between stages. RDRAM addresses are physical and 16B aligned.
   Keys: [8 positions][feature-major lanes], then 8 scale words in each tile.
   Values: [feature tile][capacity positions][8 features]; scales: [position].
   Score/value sums are [tile][query] with two halfword planes. Weight rows are
   padded to 8 positions. Coded output is query-major in 128-column matrix records.
   A/B are 16-bit rotations for this position; query_mem is CPU-visible packet
   memory for SCORE. Both are uploaded by this wrapper. See the DMEM maps in the
   assembly drivers. For cached IMEM, code() may skip a known resident upload. */
static inline int t64_attention_start(const struct t64_rsp_launch *rsp,
        enum t64_attention_stage stage, const void *imem, unsigned bytes,
        const struct t64_attention *io, const int16_t *a, const int16_t *b, const void *query_mem) {
    unsigned d=io->dim, q=io->queries, n=io->count, cap=io->capacity, p=(n+7)&~7u;
    if ((d!=32 && d!=64) || !q || q>4 || !n || p>cap || cap>128 || (cap&7) ||
            !bytes || bytes>4096 || (bytes&7) || (unsigned)stage>T64_CODE) return 0;
    if ((stage==T64_PREPARE || stage==T64_APPEND) && (!a || !b)) return 0;
    if (stage==T64_SCORE && !query_mem) return 0;
    _Alignas(8) uint32_t cmd[16]={0};
    unsigned offset=0xfe0;
    switch (stage) {
    case T64_PREPARE:
        offset=0xfc0;
        cmd[0]=io->raw_query; cmd[1]=io->query_packet; cmd[2]=d; cmd[3]=q;
        for (unsigned i=0; i<q; ++i) cmd[4+i]=io->query_exp[i];
        break;
    case T64_APPEND:
        offset=0xfc0;
        cmd[0]=io->raw_key; cmd[1]=io->raw_value; cmd[2]=io->keys; cmd[3]=io->values;
        cmd[4]=io->value_scale; cmd[5]=n-1; cmd[6]=cap; cmd[7]=d;
        cmd[8]=io->key_exp; cmd[9]=io->value_exp;
        cmd[10]=(uint32_t)lrint(1.4426950408889634/sqrt((double)d)/127*16777216);
        break;
    case T64_SCORE:
        cmd[4]=io->keys; cmd[5]=io->scores; cmd[6]=p/8; cmd[7]=(n-1)%8+1;
        break;
    case T64_WEIGHTS:
        cmd[0]=io->scores; cmd[1]=io->weight_receipt; cmd[4]=io->value_scale;
        cmd[5]=io->weights; cmd[6]=n; cmd[7]=q;
        break;
    case T64_VALUES:
        cmd[0]=io->values; cmd[1]=io->weights; cmd[2]=io->weighted_values;
        cmd[3]=p; cmd[4]=q; cmd[5]=d/8; cmd[6]=cap;
        break;
    case T64_CODE:
        cmd[0]=io->weighted_values; cmd[1]=io->coded; cmd[2]=io->code_receipt; cmd[3]=d; cmd[4]=q;
        break;
    }
    rsp->code(imem, bytes, 0);
    if (stage==T64_PREPARE || stage==T64_APPEND) {
        rsp->data(a, 2*d, 0x200);
        rsp->data(b, 2*d, 0x280);
    }
    if (stage==T64_SCORE) rsp->data(query_mem, (q*(2*d+4)+15)&~15u, 0);
    rsp->data(cmd, 4096-offset, offset);
    rsp->start();
    return 1;
}

/* Convert each code receipt to a positive scale before calling matrix_alpha
   once over all planes. The caller copies the resulting four alphas per record. */
static inline float t64_attention_alpha(const uint32_t weight[2], const int32_t code[2]) {
    return weight[0] && code[1] ?
        ldexpf(1.0f / ((float)code[1]*weight[0]), 45-code[0]-(int)weight[1]) : 0.0f;
}
#endif
