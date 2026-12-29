#ifndef TB_PK_ACTIVATION_H
#define TB_PK_ACTIVATION_H

#include "packed_kernels.h"

enum tb_pk_ap_result {
    TB_PK_AP_ERROR, /* no usable result, cols=0 */
    TB_PK_AP_RSP,   /* SP path finished including any Q8 repairs */
    TB_PK_AP_CPU    /* original tb_pk_prepare already completed */
};

/* Same activation bytes and FP32 coefficients as tb_pk_prepare. For
 * Q4/Q6, 512 or 768 inputs, use aligned (16 B), disjoint, cached arrays.
 * Round to nearest even, no contraction or reassociation. Per slab the
 * CPU finds the first signed absolute maximum and computes -127/peak,
 * then 1/inverse. SP rounds each product to binary32 then integer, and
 * forms the complete Q4 or Q6 payload. All-zero slab -> +0 and zero codes.
 * Same normal/zero domain and minimum peak as packed_kernels.h. Preserve
 * Q4 y and 16*x-y pairs, signed sums of 32, Q6 -4*sum16 and the original
 * eligibility of the adjusted Q6 coefficient on each slab.
 *
 * With TB_PK_ENABLE_Q8, A8 and A12 at 768 columns retain the original
 * FP32 peak / limit per 32. SP multiplies by its rounded reciprocal.
 * CPU recomputes ambiguous eight-code cache lines with the exact reader
 * division and signed half-away rule and writes them back before return.
 *
 * NULL sp forces the CPU path. Naturally aligned FP32 inputs without
 * 16-byte alignment also use that path. On SP error keep all operands and SP
 * ownership until tb_pk_drain succeeds. Non-reentrant. Reader is
 * responsible for producer visibility before calling, as for tb_pk_prepare.
 *
 * Each SP call pays one halted IMEM upload to 0x800 plus one dispatch.
 * The low Q4/Q6/strip/Q8 projection images and their DMEM constants can
 * stay loaded. Other owners are invalidated, including SwiGLU's LUT.
 * Data DMA: cols*4 in, 96 B (Q8 288 B) command in, activation planes
 * out, and for Q8 only another 96 B out. These costs precede the regular
 * projection's own per-slab input DMAs. CPU fallback does not touch SP.
 *
 * Compile activation.c instead of packed_kernels.c plus activation_embed.S
 * with TB_PK_AP_BIN defined. TB_PK_AP_WITH_ROUTER includes router.c and
 * respects its existing extension flags. TB_PK_AP_WITH_SWIGLU or
 * TB_PK_AP_WITH_ATTENTION also work independently of the router. */
enum tb_pk_ap_result tb_pk_prepare_rsp(struct tb_pk_sp *sp, struct tb_pk_input *dst,
    enum tb_pk_format format, const float *x, unsigned cols);

#ifdef TB_PK_AP_AUDIT
extern unsigned tb_pk_ap_repairs; /* eight-code lines on last RSP success */
#endif
#ifdef TB_PK_AP_CLOCK
/* N64 diagnostic Count only. Valid on TB_PK_AP_RSP success. */
struct tb_pk_ap_stamps {
    uint32_t start, scales, loaded, staged, launched, halted, returned, end;
};
extern struct tb_pk_ap_stamps tb_pk_ap_times;
#endif

#endif
