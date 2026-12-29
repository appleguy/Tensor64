#ifndef TB_PK_SWIGLU_H
#define TB_PK_SWIGLU_H

#include "packed_kernels.h"

enum tb_pk_sw_result {
    TB_PK_SW_OK,    /* up now holds 512 approximate FP32 outputs */
    TB_PK_SW_CPU,   /* untouched, retain reader's CPU path and input policy */
    TB_PK_SW_ERROR  /* invalid call or SP fault, abort and drain */
};

/* Two disjoint arrays of 512 floats, round-to-nearest-even. Magnitudes
 * in [2^-40,65504] or signed zero. Active magnitudes >=128 use CPU fallback.
 * Inactive here means either input is zero or gate < -80. Both the
 * 32-lane scales and integer SiLU change numerics. Use the projection SP.
 * On fault retain ownership until tb_pk_drain. Non-reentrant.
 * Compile swiglu.c in place of packed_kernels.c (or attention.c with
 * TB_PK_SW_WITH_ATTENTION), plus swiglu_embed.S and the prior embeds. */
enum tb_pk_sw_result tb_pk_swiglu(struct tb_pk_sp *sp, const float *gate, float *up);

#ifdef TB_PK_SW_CLOCK
/* Optional diagnostic Count brackets, valid only on successful N64 calls. */
struct tb_pk_sw_stamps {
    uint32_t start, prepared, loaded, staged, launched, halted, returned, end;
};
extern struct tb_pk_sw_stamps tb_pk_sw_times;
#endif

#endif
