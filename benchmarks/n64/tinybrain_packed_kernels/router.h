#ifndef TB_PK_ROUTER_H
#define TB_PK_ROUTER_H

#include "packed_kernels.h"

/* 24 experts, 768 columns. Serialize all halfwords big endian for N64.
 * One exponent per expert. No bias, RMS folding, ranking or softmax. */
struct tb_pk_router {
    _Alignas(16) int16_t w[3][768][8];
    int16_t step[24];
};
enum tb_pk_rt_result {
    TB_PK_RT_OK,    /* 24 approximate FP32 logits, ascending expert ID */
    TB_PK_RT_CPU,   /* untouched output, use original F32 router */
    TB_PK_RT_ERROR  /* invalid call or SP failure, no publication */
};

/* From 73728 row-major little-endian bytes. One-time conversion, including
 * writeback on N64. False invalidates dst. Externally loaded packets must
 * already be coherent and exclusive through return / successful drain. */
bool tb_pk_router_pack(struct tb_pk_router *dst, const uint8_t *le);

/* Disjoint operands. x is the actual FFN-normalized input. Quantize each
 * weight row and x independently with the smallest power-of-two step
 * allowing round-to-nearest-even codes in [-32767,32767]. +/-0 or
 * 2^-36 <= |input| <= 65504. Zero vectors use step 1. Each SP lane computes
 * an exact integer dot, scaled by the product of steps with just one final
 * binary32 RNE. Scores and selected IDs can differ from CPU. No CPU fold.
 * Share the projection SP, non-reentrant. On SP error retain leases until
 * tb_pk_drain succeeds. A null matrix requests fallback. Compile router.c
 * in place of packed_kernels.c with router_embed.S; optional defines
 * TB_PK_RT_WITH_SWIGLU (+TB_PK_SW_WITH_ATTENTION) or TB_PK_RT_WITH_ATTENTION. */
enum tb_pk_rt_result tb_pk_router_scores(struct tb_pk_sp *sp,
    const struct tb_pk_router *matrix, const float *x, float *scores);

/* Optional CPU fallback for callers with the original GGUF bytes.
 * As in the reader, finite inputs, no contraction or reassociation. */
void tb_pk_router_cpu(const uint8_t *le, const float *x, float *scores);

#ifdef TB_PK_RT_CLOCK
struct tb_pk_rt_stamps {
    uint32_t start, prepared, loaded, staged, launched, halted, returned, end;
};
extern struct tb_pk_rt_stamps tb_pk_rt_times;
#endif
#ifdef TB_PK_RT_AUDIT
/* Immediately after success, before the next SP call. */
int64_t tb_pk_router_dot(unsigned expert);
#endif

#endif
