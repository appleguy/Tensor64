#ifndef TB_PK_ATTENTION_STEP_H
#define TB_PK_ATTENTION_STEP_H

#include "attention.h"

enum tb_pk_step_result {
    TB_PK_STEP_RETAIN = -2, /* Abort. SP idle unconfirmed, keep all leases. */
    TB_PK_STEP_ERROR = -1,  /* Abort. No valid history or output for this sequence. */
    TB_PK_STEP_APPENDED = 1,
    TB_PK_STEP_ATTENDED = 2
};

/* Call after RoPE, with the reader's explicit query decision. At pos=0
 * start a new sequence. Use one exclusive projection SP owner, a separate
 * KV per layer, and the same disjoint operands as tb_pk_attend. On skipped
 * queries q, out and softmax may be NULL and are never read.
 *
 * Check the status explicitly in the caller. Both negative results must
 * propagate out of the reader before O, expert routing or position commit.
 * No FP16 history is maintained. Never use as the boolean TB_CACHE_ATTENTION
 * hook. Treat output as unpublished unless the result is ATTENDED.
 * On RETAIN, the owner must establish a successful drain before discarding
 * the sequence or reusing any buffer. A successful tb_pk_drain does not
 * clear sp->failed. Only the exclusive SP owner may zero the struct, after
 * confirmed drain and discarding the failed sequence, before a fresh pos=0.
 * Never reset here or retry a partially completed position. */
static inline enum tb_pk_step_result tb_pk_attention_step(
    struct tb_pk_sp *sp, struct tb_pk_kv *kv, unsigned pos, int query,
    const float *q, const float *key, const float *value, float *out,
    void (*softmax)(float *, int))
{
    if (!sp || sp->failed)
        return TB_PK_STEP_RETAIN;
    if (!kv)
        return TB_PK_STEP_ERROR;
    if ((query != 0 && query != 1) || (query && (!q || !out || !softmax)) ||
        !tb_pk_kv_append(kv, pos, key, value)) {
        kv->live = 0;
        return TB_PK_STEP_ERROR;
    }
    if (!query)
        return TB_PK_STEP_APPENDED;
    if (tb_pk_attend(sp, kv, pos + 1, q, out, softmax))
        return TB_PK_STEP_ATTENDED;

    /* A late failure may follow completed heads or an in-flight write.
     * Do not mutate even the cursor while a DMA lease is outstanding. */
    if (sp->failed && !tb_pk_drain(sp))
        return TB_PK_STEP_RETAIN;
    kv->live = 0;
    return TB_PK_STEP_ERROR;
}

#endif
