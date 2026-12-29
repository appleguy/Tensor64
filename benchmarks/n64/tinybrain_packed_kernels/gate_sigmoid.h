#ifndef TB_PK_GATE_SIGMOID_H
#define TB_PK_GATE_SIGMOID_H
#include "swiglu.h"

/* TBRF exec_down replacement. Same reader ABI as tb_pk_swiglu. Two
 * disjoint native cached FP32 arrays of 512 values. No packing. SP
 * computes Q24 sigmoid factors directly from gate, rounding the table
 * correction half up. CPU validates while SP runs, then performs the
 * two reader multiplies with the original operands, in order.
 *
 * Use -fno-fast-math -ffp-contract=off. For zero or magnitudes in
 * [2^-40,128), tails |gate| >= 18 saturate. Approximate, not bitwise
 * expf. For finite out-of-domain inputs or an unaligned gate, SW_CPU
 * leaves up untouched for the reader loop. Inputs must be float-aligned.
 * Nonfinite data on the aligned path or invalid calls return SW_ERROR.
 * Exclusive owner. Never interleave with an open head or other overlay.
 * On SP fault discard results, retain both operands and SP through
 * successful tb_pk_drain. Fault remains sticky. Non-reentrant.
 *
 * Compile gate_sigmoid.c as the packed implementation. TB_PK_GS_HEAD
 * includes head.c in place of swiglu.c for the staged reader. Add
 * gate_sigmoid_embed.S to the current embeds, TB_PK_GS_BIN = flat text.
 * One upper IMEM + one table reload each time. Preserve low projection
 * code and constants when they fit. A prior tb_pk_drain cleared loaded,
 * so a subsequent projection still reloads. No reader, media or PI. */
enum tb_pk_sw_result tb_pk_gate_sigmoid(struct tb_pk_sp *sp,
                                        const float *gate, float *up);

#ifdef TB_PK_GS_CLOCK
/* Cumulative Count boundaries, valid after SW_OK. checked-start includes
 * overlap. Do not add the CPU check duration to time from launch to halt. */
struct tb_pk_gs_stamps {
    uint32_t start, loaded, staged, launched, checked, halted, returned, end;
};
extern struct tb_pk_gs_stamps tb_pk_gs_times;
#endif
#ifdef TB_PK_GS_AUDIT
/* Bits of copysign(sigmoid(abs(gate)),gate), rounded to Q24. */
const uint32_t *tb_pk_gs_encoded(void);
#ifdef TB_PK_HOST_TEST
extern bool tb_pk_gs_drop;
#endif
#endif
#endif
